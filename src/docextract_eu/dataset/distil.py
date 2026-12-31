"""Budget-capped distillation pipeline using OpenAI-compatible teacher APIs."""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from docextract_eu.dataset.verify import verify_extraction
from docextract_eu.prompts import PROMPT_VERSION, build_messages
from docextract_eu.schema import DocumentChunk, ExtractionResult

PROVIDER_CONFIGS: dict[str, dict[str, str]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
        "api_key_env": "DEEPSEEK_API_KEY",
        "api_style": "openai",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "deepseek/deepseek-chat",
        "api_key_env": "OPENROUTER_API_KEY",
        "api_style": "openai",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "api_key_env": "OPENAI_API_KEY",
        "api_style": "openai",
    },
    "anthropic": {
        "base_url": "https://api.anthropic.com/v1",
        "default_model": "claude-3-5-haiku-latest",
        "api_key_env": "ANTHROPIC_API_KEY",
        "api_style": "anthropic",
    },
}

DEFAULT_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "deepseek-chat": {"input": 0.27, "output": 1.10},
    "deepseek-reasoner": {"input": 0.55, "output": 2.19},
    "deepseek/deepseek-chat": {"input": 0.30, "output": 0.90},
    "deepseek/deepseek-r1": {"input": 0.55, "output": 2.19},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40},
    "gpt-5-nano": {"input": 0.05, "output": 0.40},
    "gpt-5-mini": {"input": 0.25, "output": 2.00},
    "claude-3-5-haiku-latest": {"input": 0.80, "output": 4.00},
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
    "anthropic/claude-haiku-5.5": {"input": 0.10, "output": 0.50},
    "mistralai/mistral-5-nano": {"input": 0.042, "output": 0.12},
    "mistralai/mistral-5-flash": {"input": 0.084, "output": 0.24},
}

DEFAULT_FALLBACK_PRICING_USD_PER_1M: dict[str, float] = {
    "input": 0.30,
    "output": 1.10,
}

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504, 529})

CacheKey = tuple[str, str, str]


class DistilStats(BaseModel):
    """Aggregate counters and cost accounting for a distillation run."""

    total: int = 0
    cached: int = 0
    passed_first_try: int = 0
    passed_after_retry: int = 0
    rejected: int = 0
    budget_stopped: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


def _resolve_provider(provider: str) -> dict[str, str]:
    key = provider.lower().strip()
    if key not in PROVIDER_CONFIGS:
        supported = ", ".join(sorted(PROVIDER_CONFIGS))
        raise ValueError(f"Unsupported provider {provider!r}. Expected one of: {supported}.")
    return PROVIDER_CONFIGS[key]


def _resolve_pricing(
    model: str,
    pricing: dict[str, dict[str, float]] | None = None,
) -> tuple[float, float]:
    table = pricing if pricing is not None else DEFAULT_PRICING_USD_PER_1M
    entry = table.get(model)
    if entry is None:
        if model.strip().lower().endswith(":free"):
            return 0.0, 0.0
        entry = DEFAULT_FALLBACK_PRICING_USD_PER_1M
    return float(entry["input"]), float(entry["output"])


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _estimate_messages_tokens(messages: list[dict[str, str]]) -> int:
    return sum(_estimate_tokens(msg.get("content", "")) + 4 for msg in messages)


def _calculate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_price_per_1m: float,
    output_price_per_1m: float,
) -> float:
    return (
        (input_tokens / 1_000_000.0) * input_price_per_1m
        + (output_tokens / 1_000_000.0) * output_price_per_1m
    )


def strip_code_fences(text: str) -> str:
    """Strip surrounding markdown code fences from a model response."""
    stripped = text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def estimate_distillation_cost(
    chunks: list[DocumentChunk],
    model: str,
    avg_output_tokens: int = 700,
    pricing: dict[str, dict[str, float]] | None = None,
) -> dict[str, float]:
    """Estimate token counts and USD cost for distilling the provided chunks."""
    input_price, output_price = _resolve_pricing(model, pricing)
    total_input_tokens = sum(_estimate_messages_tokens(build_messages(chunk)) for chunk in chunks)
    total_output_tokens = len(chunks) * avg_output_tokens
    input_cost = (total_input_tokens / 1_000_000.0) * input_price
    output_cost = (total_output_tokens / 1_000_000.0) * output_price
    return {
        "num_chunks": float(len(chunks)),
        "input_tokens": float(total_input_tokens),
        "output_tokens": float(total_output_tokens),
        "input_cost_usd": float(input_cost),
        "output_cost_usd": float(output_cost),
        "estimated_cost_usd": float(input_cost + output_cost),
        "input_price_per_1m": input_price,
        "output_price_per_1m": output_price,
    }


def _cache_key(model: str, prompt_version: str, chunk_sha256: str) -> CacheKey:
    return (model, prompt_version, chunk_sha256)


def _load_cache(cache_path: Path) -> dict[CacheKey, dict[str, Any]]:
    cache: dict[CacheKey, dict[str, Any]] = {}
    if not cache_path.exists():
        return cache
    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            record = json.loads(raw)
            key = _cache_key(
                str(record["model"]),
                str(record["prompt_version"]),
                str(record["chunk_sha256"]),
            )
            cache[key] = record
    return cache


def _append_cache(cache_path: Path, record: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def _format_validation_error(exc: ValidationError) -> list[str]:
    errors: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = err.get("msg", "validation error")
        errors.append(f"{loc}: {msg}" if loc else msg)
    return errors


def _validate_candidate(
    raw_content: str,
    chunk: DocumentChunk,
    min_quote_score: float,
) -> tuple[ExtractionResult | None, list[str]]:
    cleaned = strip_code_fences(raw_content)
    try:
        parsed = ExtractionResult.model_validate_json(cleaned)
    except ValidationError as exc:
        return None, _format_validation_error(exc)
    except ValueError as exc:
        return None, [str(exc)]

    report = verify_extraction(
        parsed,
        chunk.text,
        min_quote_score=min_quote_score,
        expected_language=chunk.language,
    )
    if not report.passed:
        return None, report.errors
    return parsed, []


def _retry_delay_seconds(
    response: httpx.Response | None,
    attempt_idx: int,
    base_retry_delay_s: float,
    *,
    jitter: bool = False,
) -> float:
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                delay = max(0.0, float(retry_after.strip()))
                return min(60.0, delay + (random.uniform(0.25, 1.5) if jitter else 0.0))
            except ValueError:
                pass
    delay = min(30.0, base_retry_delay_s * (2**attempt_idx))
    if jitter:
        delay += random.uniform(0.25, 1.5)
    return min(60.0, delay)


def _wait_for_retry(
    delay: float,
    stop_event: threading.Event | None,
    sleep_fn: Callable[[float], None],
) -> None:
    if stop_event is not None and sleep_fn is time.sleep:
        if stop_event.wait(delay):
            raise KeyboardInterrupt
        return
    sleep_fn(delay)


def _call_teacher_api(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    *,
    api_style: str = "openai",
    max_http_retries: int = 5,
    base_retry_delay_s: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    stop_event: threading.Event | None = None,
    on_retry: Callable[[str], None] | None = None,
    chunk_id: str = "",
) -> tuple[str, int, int]:
    if api_style == "anthropic":
        url = f"{base_url.rstrip('/')}/messages"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        chat_messages = [m for m in messages if m.get("role") != "system"]
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": 4096,
            "temperature": temperature,
            "messages": chat_messages,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
    else:
        url = f"{base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": 4096,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }

    label = chunk_id or model
    use_jitter = sleep_fn is time.sleep
    response: httpx.Response | None = None
    for retry_idx in range(max_http_retries + 1):
        if stop_event is not None and stop_event.is_set():
            raise KeyboardInterrupt
        try:
            response = client.post(url, headers=headers, json=payload)
        except (httpx.TimeoutException, httpx.RemoteProtocolError) as exc:
            if retry_idx >= max_http_retries:
                raise
            delay = _retry_delay_seconds(None, retry_idx, base_retry_delay_s, jitter=use_jitter)
            if on_retry is not None:
                on_retry(
                    f"[retry {retry_idx + 1}/{max_http_retries}] "
                    f"{type(exc).__name__} on {label}, waiting {delay:.1f}s"
                )
            _wait_for_retry(delay, stop_event, sleep_fn)
            continue

        if (
            response.status_code == 400
            and "temperature" in payload
            and "temperature" in response.text.lower()
        ):
            payload = {k: v for k, v in payload.items() if k != "temperature"}
            response = client.post(url, headers=headers, json=payload)
        if response.status_code not in _RETRYABLE_STATUS_CODES or retry_idx >= max_http_retries:
            break
        delay = _retry_delay_seconds(response, retry_idx, base_retry_delay_s, jitter=use_jitter)
        if on_retry is not None:
            on_retry(
                f"[retry {retry_idx + 1}/{max_http_retries}] "
                f"HTTP {response.status_code} on {label}, waiting {delay:.1f}s"
            )
        _wait_for_retry(delay, stop_event, sleep_fn)

    assert response is not None
    response.raise_for_status()
    data = response.json()

    usage = data.get("usage") or {}
    if api_style == "anthropic":
        blocks = data.get("content") or []
        text_parts = [
            str(block.get("text") or "")
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        if not text_parts:
            raise ValueError("Anthropic API response contained no text blocks.")
        content = "".join(text_parts)
        input_tokens = int(usage.get("input_tokens") or _estimate_messages_tokens(messages))
        output_tokens = int(usage.get("output_tokens") or _estimate_tokens(content))
        return content, input_tokens, output_tokens

    choices = data.get("choices") or []
    if not choices:
        raise ValueError("Teacher API response contained no choices.")
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    if not isinstance(content, str):
        raise ValueError("Teacher API message content must be a string.")

    input_tokens = int(usage.get("prompt_tokens") or _estimate_messages_tokens(messages))
    output_tokens = int(usage.get("completion_tokens") or _estimate_tokens(content))
    return content, input_tokens, output_tokens


def _build_retry_messages(
    base_messages: list[dict[str, str]],
    previous_content: str,
    errors: list[str],
) -> list[dict[str, str]]:
    error_lines = "\n".join(f"- {err}" for err in errors)
    feedback = (
        "Your previous JSON output failed validation with the following errors:\n"
        f"{error_lines}\n\n"
        "Please fix every error and return strictly valid JSON matching the schema. "
        "Copy every evidence.quote verbatim from the source text."
    )
    return [
        *base_messages,
        {"role": "assistant", "content": previous_content},
        {"role": "user", "content": feedback},
    ]


def _lookup_cache(
    cache: dict[CacheKey, dict[str, Any]],
    passed_by_chunk: dict[tuple[str, str], dict[str, Any]],
    model: str,
    prompt_version: str,
    chunk_sha256: str,
    *,
    cache_any_model: bool,
) -> dict[str, Any] | None:
    exact = cache.get(_cache_key(model, prompt_version, chunk_sha256))
    if exact is not None and (not cache_any_model or exact.get("passed")):
        return exact
    if cache_any_model:
        any_passed = passed_by_chunk.get((prompt_version, chunk_sha256))
        if any_passed is not None:
            return any_passed
    return exact


def distil_chunks(
    chunks: list[DocumentChunk],
    provider: str = "deepseek",
    model: str | None = None,
    cache_path: Path | str = "data/cache/distil_cache.jsonl",
    max_cost_usd: float = 2.0,
    dry_run: bool = False,
    client: httpx.Client | None = None,
    api_key: str | None = None,
    *,
    pricing: dict[str, dict[str, float]] | None = None,
    min_quote_score: float = 0.92,
    avg_output_tokens: int = 700,
    temperature: float = 0.0,
    timeout: float = 120.0,
    request_delay_s: float = 0.0,
    max_http_retries: int = 5,
    base_retry_delay_s: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    concurrency: int = 1,
    cache_any_model: bool = True,
    on_progress: Callable[[int, int, DistilStats], None] | None = None,
    on_retry: Callable[[str], None] | None = None,
) -> tuple[list[tuple[DocumentChunk, ExtractionResult]], DistilStats]:
    """Distil structured extractions from a teacher API with caching and a hard cost cap."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1.")

    provider_cfg = _resolve_provider(provider)
    resolved_model = model or provider_cfg["default_model"]
    resolved_cache_path = Path(cache_path)
    input_price, output_price = _resolve_pricing(resolved_model, pricing)
    cache = _load_cache(resolved_cache_path)
    passed_by_chunk: dict[tuple[str, str], dict[str, Any]] = {}
    for (_, pv, sha), record in cache.items():
        if record.get("passed") and record.get("result") is not None:
            passed_by_chunk[(pv, sha)] = record

    stats = DistilStats(total=len(chunks))

    if dry_run:
        uncached: list[DocumentChunk] = []
        for chunk in chunks:
            cached_record = _lookup_cache(
                cache,
                passed_by_chunk,
                resolved_model,
                PROMPT_VERSION,
                chunk.sha256,
                cache_any_model=cache_any_model,
            )
            if cached_record is not None:
                stats.cached += 1
            else:
                uncached.append(chunk)
        estimate = estimate_distillation_cost(
            uncached,
            resolved_model,
            avg_output_tokens=avg_output_tokens,
            pricing=pricing,
        )
        stats.input_tokens = int(estimate["input_tokens"])
        stats.output_tokens = int(estimate["output_tokens"])
        stats.estimated_cost_usd = estimate["estimated_cost_usd"]
        return [], stats

    resolved_api_key = api_key if api_key is not None else os.environ.get(
        provider_cfg["api_key_env"], ""
    )

    lock = threading.Lock()
    stop_event = threading.Event()
    reserved_cost = 0.0
    budget_exhausted = False
    completed_count = 0
    made_api_call = False
    indexed_results: list[tuple[int, DocumentChunk, ExtractionResult]] = []
    owns_client = client is None
    if client is not None:
        http_client = client
    else:
        limits = httpx.Limits(
            max_connections=concurrency + 4,
            max_keepalive_connections=concurrency + 2,
        )
        http_client = httpx.Client(timeout=timeout, limits=limits)

    def _notify_progress() -> None:
        if on_progress is not None:
            on_progress(completed_count, stats.total, stats.model_copy())

    def _process_one(idx: int, chunk: DocumentChunk) -> None:
        nonlocal reserved_cost, budget_exhausted, completed_count, made_api_call

        if stop_event.is_set():
            return

        key = _cache_key(resolved_model, PROMPT_VERSION, chunk.sha256)
        with lock:
            cached_record = _lookup_cache(
                cache,
                passed_by_chunk,
                resolved_model,
                PROMPT_VERSION,
                chunk.sha256,
                cache_any_model=cache_any_model,
            )
            if cached_record is not None:
                stats.cached += 1
                completed_count += 1
                if cached_record.get("passed") and cached_record.get("result") is not None:
                    result = ExtractionResult.model_validate(cached_record["result"])
                    indexed_results.append((idx, chunk, result))
                _notify_progress()
                return
            if budget_exhausted:
                return

        if not resolved_api_key:
            raise ValueError(
                f"Missing API key for provider {provider!r}. "
                f"Set {provider_cfg['api_key_env']} or pass api_key."
            )

        base_messages = build_messages(chunk)
        messages = base_messages
        chunk_input_tokens = 0
        chunk_output_tokens = 0
        chunk_cost = 0.0
        last_errors: list[str] = []
        accepted: ExtractionResult | None = None
        attempts_used = 0
        stopped_for_budget = False

        for attempt in range(1, 3):
            if stop_event.is_set():
                return
            projected_input = _estimate_messages_tokens(messages)
            projected_cost = _calculate_cost_usd(
                projected_input,
                avg_output_tokens,
                input_price,
                output_price,
            )
            with lock:
                if budget_exhausted or (
                    stats.estimated_cost_usd + reserved_cost + projected_cost > max_cost_usd
                ):
                    if not budget_exhausted:
                        budget_exhausted = True
                        stats.budget_stopped += 1
                        if on_retry is not None:
                            on_retry(
                                f"Budget cap (${max_cost_usd:.2f}) reached; stopping new requests."
                            )
                    stopped_for_budget = True
                    break
                reserved_cost += projected_cost
                should_delay = concurrency == 1 and made_api_call and request_delay_s > 0.0

            if should_delay:
                sleep_fn(request_delay_s)

            call_succeeded = False
            in_toks = 0
            out_toks = 0
            raw_content = ""
            try:
                raw_content, in_toks, out_toks = _call_teacher_api(
                    http_client,
                    provider_cfg["base_url"],
                    resolved_api_key,
                    resolved_model,
                    messages,
                    temperature,
                    api_style=provider_cfg.get("api_style", "openai"),
                    max_http_retries=max_http_retries,
                    base_retry_delay_s=base_retry_delay_s,
                    sleep_fn=sleep_fn,
                    stop_event=stop_event,
                    on_retry=on_retry,
                    chunk_id=chunk.chunk_id,
                )
                call_succeeded = True
            finally:
                with lock:
                    reserved_cost = max(0.0, reserved_cost - projected_cost)
                    if call_succeeded:
                        made_api_call = True
                        call_cost = _calculate_cost_usd(
                            in_toks, out_toks, input_price, output_price
                        )
                        stats.input_tokens += in_toks
                        stats.output_tokens += out_toks
                        stats.estimated_cost_usd += call_cost
                        chunk_input_tokens += in_toks
                        chunk_output_tokens += out_toks
                        chunk_cost += call_cost

            attempts_used = attempt
            candidate, errors = _validate_candidate(raw_content, chunk, min_quote_score)
            if candidate is not None:
                accepted = candidate
                break

            last_errors = errors
            if attempt == 1:
                messages = _build_retry_messages(base_messages, raw_content, errors)

        if stopped_for_budget or stop_event.is_set():
            return

        if accepted is not None:
            record: dict[str, Any] = {
                "model": resolved_model,
                "prompt_version": PROMPT_VERSION,
                "chunk_sha256": chunk.sha256,
                "chunk_id": chunk.chunk_id,
                "provider": provider.lower().strip(),
                "passed": True,
                "attempts": attempts_used,
                "errors": [],
                "input_tokens": chunk_input_tokens,
                "output_tokens": chunk_output_tokens,
                "cost_usd": chunk_cost,
                "result": accepted.model_dump(mode="json"),
            }
        else:
            record = {
                "model": resolved_model,
                "prompt_version": PROMPT_VERSION,
                "chunk_sha256": chunk.sha256,
                "chunk_id": chunk.chunk_id,
                "provider": provider.lower().strip(),
                "passed": False,
                "attempts": attempts_used,
                "errors": last_errors,
                "input_tokens": chunk_input_tokens,
                "output_tokens": chunk_output_tokens,
                "cost_usd": chunk_cost,
                "result": None,
            }

        with lock:
            if accepted is not None:
                if attempts_used == 1:
                    stats.passed_first_try += 1
                else:
                    stats.passed_after_retry += 1
                indexed_results.append((idx, chunk, accepted))
            else:
                stats.rejected += 1
            _append_cache(resolved_cache_path, record)
            cache[key] = record
            if accepted is not None:
                passed_by_chunk[(PROMPT_VERSION, chunk.sha256)] = record
            completed_count += 1
            _notify_progress()

    try:
        if concurrency == 1:
            for idx, chunk in enumerate(chunks):
                _process_one(idx, chunk)
                if budget_exhausted or stop_event.is_set():
                    break
        else:
            executor = ThreadPoolExecutor(max_workers=concurrency)
            futures = [
                executor.submit(_process_one, idx, chunk) for idx, chunk in enumerate(chunks)
            ]
            try:
                for future in as_completed(futures):
                    future.result()
            except KeyboardInterrupt:
                stop_event.set()
                executor.shutdown(wait=False, cancel_futures=True)
                raise
            else:
                executor.shutdown(wait=True)
    finally:
        if owns_client:
            http_client.close()

    indexed_results.sort(key=lambda item: item[0])
    results = [(chunk, result) for _, chunk, result in indexed_results]
    return results, stats
