"""Multi-provider evaluation runners with retries, concurrency, and disk caching."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import httpx
import yaml
from pydantic import BaseModel

from docextract_eu.prompts import (
    PROMPT_VERSION,
    build_messages,
    build_system_prompt,
    build_user_prompt,
)
from docextract_eu.schema import BenchmarkItem, ExtractionResult

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
ANTHROPIC_API_VERSION = "2023-06-01"
DEFAULT_TIMEOUT_S = 300.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_S = 1.0
_TRANSIENT_STATUS_CODES = frozenset({429, 502, 503, 504, 529})
_SLUG_RE = re.compile(r"[^a-z0-9]+")

Provider = Literal["openai_compat", "anthropic", "gemini", "local_hf"]

PROVIDER_PRESETS: dict[str, dict[str, str | None]] = {
    "openrouter": {
        "provider": "openai_compat",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "openai": {
        "provider": "openai_compat",
        "base_url": DEFAULT_OPENAI_BASE_URL,
        "api_key_env": "OPENAI_API_KEY",
    },
    "deepseek": {
        "provider": "openai_compat",
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "local_server": {
        "provider": "openai_compat",
        "base_url": "http://localhost:1234/v1",
        "api_key_env": None,
    },
    "anthropic": {
        "provider": "anthropic",
        "base_url": None,
        "api_key_env": "ANTHROPIC_API_KEY",
    },
    "gemini": {
        "provider": "gemini",
        "base_url": None,
        "api_key_env": "GEMINI_API_KEY",
    },
    "local_hf": {
        "provider": "local_hf",
        "base_url": None,
        "api_key_env": None,
    },
}


class PredictionRecord(BaseModel):
    """Single model prediction record captured during benchmark evaluation."""

    item_id: str
    model_name: str
    raw_output: str
    latency_s: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    error: str | None = None


class ModelSpec(BaseModel):
    """Configuration describing a model endpoint or local checkpoint."""

    name: str
    provider: Provider
    model_id: str
    label: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float = 0.1
    max_tokens: int = 1200
    guided_json: bool = False
    enable_thinking: bool | None = None
    openrouter_provider: str | None = None
    concurrency: int | None = None
    lora_path: str | None = None
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0

    @property
    def display_name(self) -> str:
        """Return the configured display label, falling back to the model name."""
        return self.label or self.name


def _slugify_name(model_id: str) -> str:
    cleaned = _SLUG_RE.sub("-", model_id.strip().lower()).strip("-")
    return cleaned or "model"


def load_model_specs(path: Path, default_max_tokens: int = 8192) -> list[ModelSpec]:
    """Load ModelSpec entries from YAML, expanding shorthand provider names."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = raw.get("models") if isinstance(raw, dict) else raw
    if not entries:
        return []
    if not isinstance(entries, list):
        raise ValueError(f"Expected 'models' to be a list in {path}.")

    specs: list[ModelSpec] = []
    for raw_entry in entries:
        if not isinstance(raw_entry, dict):
            raise ValueError(f"Each model entry in {path} must be a mapping.")
        entry = dict(raw_entry)
        provider_key = str(entry.get("provider", "")).strip()
        model_id = str(entry.get("model_id", "")).strip()
        if not model_id:
            raise ValueError(f"Model entry in {path} is missing 'model_id'.")

        preset = PROVIDER_PRESETS.get(provider_key)
        if preset is not None:
            entry["provider"] = preset["provider"]
            if "base_url" not in entry:
                entry["base_url"] = preset["base_url"]
            if "api_key_env" not in entry:
                entry["api_key_env"] = preset["api_key_env"]

        if not entry.get("name"):
            entry["name"] = _slugify_name(model_id)
        entry.setdefault("max_tokens", default_max_tokens)
        specs.append(ModelSpec.model_validate(entry))
    return specs


def cache_key(
    spec: ModelSpec,
    item: BenchmarkItem,
    prompt_version: str = PROMPT_VERSION,
) -> str:
    """Return a deterministic cache digest keyed by model, prompt, chunk, and schema mode."""
    key_parts: list[object] = [
        spec.name,
        spec.model_id,
        prompt_version,
        item.chunk.sha256,
        spec.guided_json,
    ]
    if spec.enable_thinking is not None:
        key_parts.append(spec.enable_thinking)
    if spec.openrouter_provider:
        key_parts.append(f"or:{spec.openrouter_provider}")
    encoded = json.dumps(key_parts, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_cache(cache_path: Path) -> dict[str, PredictionRecord]:
    """Load cached prediction records from a JSONL file."""
    records: dict[str, PredictionRecord] = {}
    if not cache_path.exists():
        return records
    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            entry = json.loads(stripped)
            records[entry["cache_key"]] = PredictionRecord.model_validate(entry["record"])
    return records


def append_cache(cache_path: Path, key: str, record: PredictionRecord) -> None:
    """Append a single prediction record to a JSONL cache file."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"cache_key": key, "record": record.model_dump()}
    with cache_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _resolve_api_key(spec: ModelSpec, api_key: str | None) -> str | None:
    if api_key is not None:
        return api_key
    if spec.api_key_env:
        return os.environ.get(spec.api_key_env)
    return None


def _compute_cost_usd(input_tokens: int, output_tokens: int, spec: ModelSpec) -> float:
    input_cost = (input_tokens / 1_000_000.0) * spec.input_cost_per_1m
    output_cost = (output_tokens / 1_000_000.0) * spec.output_cost_per_1m
    return input_cost + output_cost


def _error_record(
    item: BenchmarkItem,
    spec: ModelSpec,
    latency_s: float,
    error: Exception,
) -> PredictionRecord:
    return PredictionRecord(
        item_id=item.item_id,
        model_name=spec.name,
        raw_output="",
        latency_s=latency_s,
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
        error=f"{type(error).__name__}: {error}",
    )


def _is_local_url(base_url: str | None) -> bool:
    if not base_url:
        return False
    host = (urlparse(base_url).hostname or "").lower()
    return (
        host in {"localhost", "127.0.0.1", "::1"}
        or host.startswith(("192.168.", "10."))
        or host.endswith(".local")
    )


def _client_context(client: httpx.Client | None) -> nullcontext[httpx.Client] | httpx.Client:
    if client is not None:
        return nullcontext(client)
    return httpx.Client(timeout=DEFAULT_TIMEOUT_S)


def _post_with_retries(
    http_client: httpx.Client,
    url: str,
    headers: dict[str, str],
    payload: dict[str, object],
    params: dict[str, str] | None = None,
    allow_temperature_fallback: bool = False,
) -> httpx.Response:
    dropped_temperature = False
    current_payload = dict(payload)

    for attempt in range(DEFAULT_MAX_RETRIES + 1):
        response = http_client.post(url, headers=headers, params=params, json=current_payload)
        if (
            allow_temperature_fallback
            and not dropped_temperature
            and response.status_code == 400
            and "temperature" in current_payload
            and "temperature" in response.text.lower()
        ):
            dropped_temperature = True
            current_payload = {k: v for k, v in current_payload.items() if k != "temperature"}
            continue
        if response.status_code in _TRANSIENT_STATUS_CODES and attempt < DEFAULT_MAX_RETRIES:
            time.sleep(DEFAULT_RETRY_BACKOFF_S * (2**attempt))
            continue
        response.raise_for_status()
        return response

    response.raise_for_status()
    return response


def run_openai_compat(
    item: BenchmarkItem,
    spec: ModelSpec,
    client: httpx.Client | None = None,
    api_key: str | None = None,
) -> PredictionRecord:
    """Run extraction against an OpenAI-compatible chat completions endpoint."""
    base_url = (spec.base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
    url = f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    resolved_key = _resolve_api_key(spec, api_key)
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"

    payload: dict[str, object] = {
        "model": spec.model_id,
        "messages": build_messages(item.chunk),
        "temperature": spec.temperature,
        "max_tokens": spec.max_tokens,
    }
    if spec.guided_json:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "extraction_result",
                "strict": True,
                "schema": ExtractionResult.model_json_schema(),
            },
        }
    if spec.enable_thinking is not None:
        if "openrouter.ai" in base_url.lower():
            payload["reasoning"] = {"enabled": spec.enable_thinking}
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": spec.enable_thinking}
    if spec.openrouter_provider and "openrouter.ai" in base_url.lower():
        payload["provider"] = {
            "order": [spec.openrouter_provider],
            "allow_fallbacks": False,
        }

    start = time.perf_counter()
    try:
        with _client_context(client) as http_client:
            response = _post_with_retries(
                http_client,
                url,
                headers=headers,
                payload=payload,
                allow_temperature_fallback=True,
            )
            data = response.json()
        raw_output = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens", 0) or 0)
        output_tokens = int(usage.get("completion_tokens", 0) or 0)
        latency_s = time.perf_counter() - start
        return PredictionRecord(
            item_id=item.item_id,
            model_name=spec.name,
            raw_output=raw_output,
            latency_s=latency_s,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=_compute_cost_usd(input_tokens, output_tokens, spec),
        )
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        return _error_record(item, spec, time.perf_counter() - start, exc)


def run_anthropic(
    item: BenchmarkItem,
    spec: ModelSpec,
    client: httpx.Client | None = None,
    api_key: str | None = None,
) -> PredictionRecord:
    """Run extraction against the Anthropic Messages API over httpx."""
    base_url = (spec.base_url or DEFAULT_ANTHROPIC_BASE_URL).rstrip("/")
    url = f"{base_url}/v1/messages"
    headers = {
        "Content-Type": "application/json",
        "anthropic-version": ANTHROPIC_API_VERSION,
    }
    resolved_key = _resolve_api_key(spec, api_key)
    if resolved_key:
        headers["x-api-key"] = resolved_key

    payload: dict[str, object] = {
        "model": spec.model_id,
        "system": build_system_prompt(),
        "messages": [{"role": "user", "content": build_user_prompt(item.chunk)}],
        "temperature": spec.temperature,
        "max_tokens": spec.max_tokens,
    }

    start = time.perf_counter()
    try:
        with _client_context(client) as http_client:
            response = _post_with_retries(
                http_client,
                url,
                headers=headers,
                payload=payload,
                allow_temperature_fallback=True,
            )
            data = response.json()
        blocks = data.get("content") or []
        raw_output = "".join(
            block.get("text", "") for block in blocks if block.get("type") == "text"
        )
        usage = data.get("usage") or {}
        input_tokens = int(usage.get("input_tokens", 0) or 0)
        output_tokens = int(usage.get("output_tokens", 0) or 0)
        latency_s = time.perf_counter() - start
        return PredictionRecord(
            item_id=item.item_id,
            model_name=spec.name,
            raw_output=raw_output,
            latency_s=latency_s,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=_compute_cost_usd(input_tokens, output_tokens, spec),
        )
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        return _error_record(item, spec, time.perf_counter() - start, exc)


def run_gemini(
    item: BenchmarkItem,
    spec: ModelSpec,
    client: httpx.Client | None = None,
    api_key: str | None = None,
) -> PredictionRecord:
    """Run extraction against the Gemini REST generateContent endpoint over httpx."""
    base_url = (spec.base_url or DEFAULT_GEMINI_BASE_URL).rstrip("/")
    url = f"{base_url}/models/{spec.model_id}:generateContent"
    headers = {"Content-Type": "application/json"}
    params: dict[str, str] = {}
    resolved_key = _resolve_api_key(spec, api_key)
    if resolved_key:
        params["key"] = resolved_key

    generation_config: dict[str, object] = {
        "temperature": spec.temperature,
        "maxOutputTokens": spec.max_tokens,
    }
    if spec.guided_json:
        generation_config["responseMimeType"] = "application/json"
        generation_config["responseJsonSchema"] = ExtractionResult.model_json_schema()

    payload: dict[str, object] = {
        "systemInstruction": {"parts": [{"text": build_system_prompt()}]},
        "contents": [{"role": "user", "parts": [{"text": build_user_prompt(item.chunk)}]}],
        "generationConfig": generation_config,
    }

    start = time.perf_counter()
    try:
        with _client_context(client) as http_client:
            response = _post_with_retries(
                http_client,
                url,
                headers=headers,
                params=params,
                payload=payload,
                allow_temperature_fallback=False,
            )
            data = response.json()
        parts = data["candidates"][0]["content"].get("parts") or []
        raw_output = "".join(part.get("text", "") for part in parts if "text" in part)
        usage = data.get("usageMetadata") or {}
        input_tokens = int(usage.get("promptTokenCount", 0) or 0)
        output_tokens = int(usage.get("candidatesTokenCount", 0) or 0)
        latency_s = time.perf_counter() - start
        return PredictionRecord(
            item_id=item.item_id,
            model_name=spec.name,
            raw_output=raw_output,
            latency_s=latency_s,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=_compute_cost_usd(input_tokens, output_tokens, spec),
        )
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        return _error_record(item, spec, time.perf_counter() - start, exc)


def build_local_hf_kwargs(spec: ModelSpec) -> dict[str, object]:
    """Build generation and chat-template kwargs for local Hugging Face inference."""
    model_ref = f"{spec.name} {spec.model_id}".lower()
    is_ministral_3 = "ministral" in model_ref and "3" in model_ref
    is_qwen3 = "qwen3" in model_ref

    temperature = spec.temperature
    if is_ministral_3 and temperature > 0.1:
        temperature = 0.1

    generate_kwargs: dict[str, object] = {
        "max_new_tokens": spec.max_tokens,
        "temperature": temperature,
        "do_sample": temperature > 0.0,
    }

    chat_template_kwargs: dict[str, object] = {}
    if spec.enable_thinking is not None:
        chat_template_kwargs["enable_thinking"] = spec.enable_thinking
    elif is_qwen3:
        chat_template_kwargs["enable_thinking"] = False

    kwargs: dict[str, object] = {
        "model_id": spec.model_id,
        "generate_kwargs": generate_kwargs,
        "chat_template_kwargs": chat_template_kwargs,
    }
    if spec.lora_path is not None:
        kwargs["lora_path"] = spec.lora_path
    return kwargs


_HTTP_RUNNERS: dict[
    str,
    Callable[..., PredictionRecord],
] = {
    "openai_compat": run_openai_compat,
    "anthropic": run_anthropic,
    "gemini": run_gemini,
}


def run_benchmark(
    items: list[BenchmarkItem],
    spec: ModelSpec,
    cache_path: Path | str | None = None,
    client: httpx.Client | None = None,
    api_key: str | None = None,
    concurrency: int = 1,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[PredictionRecord]:
    """Run a benchmark across items with optional disk caching and bounded concurrency."""
    if spec.provider == "local_hf":
        raise NotImplementedError(
            "local_hf inference requires a local GPU runtime; use build_local_hf_kwargs."
        )

    runner = _HTTP_RUNNERS.get(spec.provider)
    if runner is None:
        raise ValueError(f"Unsupported provider: {spec.provider}")

    resolved_cache_path = Path(cache_path) if cache_path is not None else None
    cached = load_cache(resolved_cache_path) if resolved_cache_path is not None else {}
    total = len(items)
    results: list[PredictionRecord | None] = [None] * total
    pending: list[tuple[int, str, BenchmarkItem]] = []
    done = 0

    for idx, item in enumerate(items):
        key = cache_key(spec, item, PROMPT_VERSION)
        if key in cached:
            results[idx] = cached[key]
            done += 1
            if on_progress is not None:
                on_progress(done, total)
        else:
            pending.append((idx, key, item))

    if not pending:
        return [record for record in results if record is not None]

    if spec.concurrency is not None:
        effective_concurrency = max(1, spec.concurrency)
    else:
        effective_concurrency = concurrency
        if spec.provider == "openai_compat" and _is_local_url(spec.base_url):
            effective_concurrency = 1

    stop_event = threading.Event()
    if effective_concurrency <= 1:
        with _client_context(client) as http_client:
            for idx, key, item in pending:
                if stop_event.is_set():
                    break
                record = runner(item, spec, client=http_client, api_key=api_key)
                results[idx] = record
                if record.error is None:
                    cached[key] = record
                    if resolved_cache_path is not None:
                        append_cache(resolved_cache_path, key, record)
                done += 1
                if on_progress is not None:
                    on_progress(done, total)
        return [record for record in results if record is not None]

    executor = ThreadPoolExecutor(max_workers=effective_concurrency)
    pending_futures: dict[Future[PredictionRecord], tuple[int, str]] = {}
    try:
        with _client_context(client) as http_client:
            for idx, key, item in pending:
                future = executor.submit(
                    runner, item, spec, client=http_client, api_key=api_key
                )
                pending_futures[future] = (idx, key)

            remaining = set(pending_futures.keys())
            while remaining:
                completed, remaining = wait(remaining, timeout=0.5, return_when=FIRST_COMPLETED)
                for future in completed:
                    idx, key = pending_futures[future]
                    record = future.result()
                    results[idx] = record
                    if record.error is None:
                        cached[key] = record
                        if resolved_cache_path is not None:
                            append_cache(resolved_cache_path, key, record)
                    done += 1
                    if on_progress is not None:
                        on_progress(done, total)
    except KeyboardInterrupt:
        stop_event.set()
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    return [record for record in results if record is not None]
