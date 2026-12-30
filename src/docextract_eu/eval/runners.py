"""Multi-provider evaluation runners with disk caching for DocExtract-EU."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

import httpx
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
DEFAULT_TIMEOUT_S = 120.0

Provider = Literal["openai_compat", "anthropic", "gemini", "local_hf"]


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
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float = 0.1
    max_tokens: int = 1200
    guided_json: bool = False
    enable_thinking: bool | None = None
    lora_path: str | None = None
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0


def cache_key(
    spec: ModelSpec,
    item: BenchmarkItem,
    prompt_version: str = PROMPT_VERSION,
) -> str:
    """Return a deterministic cache digest keyed by model, prompt, chunk, and schema mode."""
    key_parts = [
        spec.name,
        spec.model_id,
        prompt_version,
        item.chunk.sha256,
        spec.guided_json,
    ]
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


def _client_context(client: httpx.Client | None) -> nullcontext[httpx.Client] | httpx.Client:
    if client is not None:
        return nullcontext(client)
    return httpx.Client(timeout=DEFAULT_TIMEOUT_S)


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

    start = time.perf_counter()
    try:
        with _client_context(client) as http_client:
            response = http_client.post(url, headers=headers, json=payload)
            response.raise_for_status()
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
            response = http_client.post(url, headers=headers, json=payload)
            response.raise_for_status()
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
            response = http_client.post(url, headers=headers, params=params, json=payload)
            response.raise_for_status()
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
) -> list[PredictionRecord]:
    """Run a benchmark across items, dispatching by provider with optional disk caching."""
    if spec.provider == "local_hf":
        raise NotImplementedError(
            "local_hf inference requires a local GPU runtime; use build_local_hf_kwargs."
        )

    runner = _HTTP_RUNNERS.get(spec.provider)
    if runner is None:
        raise ValueError(f"Unsupported provider: {spec.provider}")

    resolved_cache_path = Path(cache_path) if cache_path is not None else None
    cached = load_cache(resolved_cache_path) if resolved_cache_path is not None else {}

    results: list[PredictionRecord] = []
    with _client_context(client) as http_client:
        for item in items:
            key = cache_key(spec, item, PROMPT_VERSION)
            if key in cached:
                results.append(cached[key])
                continue
            record = runner(item, spec, client=http_client, api_key=api_key)
            results.append(record)
            if record.error is None:
                cached[key] = record
                if resolved_cache_path is not None:
                    append_cache(resolved_cache_path, key, record)
    return results
