"""Unit tests for multi-provider evaluation runners and caching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import pytest

from docextract_eu.eval.runners import (
    ModelSpec,
    build_local_hf_kwargs,
    cache_key,
    run_anthropic,
    run_benchmark,
    run_gemini,
    run_openai_compat,
)
from docextract_eu.schema import (
    BenchmarkItem,
    DocumentChunk,
    DocumentMetadata,
    ExtractionResult,
    Summary,
)


def _make_item(item_id: str = "item-1", text: str = "Article 1 Scope.") -> BenchmarkItem:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    chunk = DocumentChunk(
        chunk_id=f"chunk-{item_id}",
        doc_id="doc-1",
        doc_family_id="fam-1",
        title="Test Regulation",
        doc_type="regulation",
        language="en",
        section_heading="Article 1",
        text=text,
        char_count=len(text),
        approx_tokens=max(1, len(text) // 4),
        sha256=digest,
    )
    gold = ExtractionResult(
        document=DocumentMetadata(
            title="Test Regulation",
            doc_type="regulation",
            language="en",
            effective_date=None,
            applicability_status="in_force",
        ),
        fields=[],
        summary=Summary(executive_bullets=["Defines scope."]),
    )
    return BenchmarkItem(item_id=item_id, chunk=chunk, gold=gold)


def test_run_openai_compat_standard_and_guided_json() -> None:
    item = _make_item()
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        spec_plain = ModelSpec(
            name="vllm-plain",
            provider="openai_compat",
            model_id="org/model",
            base_url="http://localhost:8000/v1/",
            input_cost_per_1m=1.0,
            output_cost_per_1m=2.0,
        )
        record_plain = run_openai_compat(item, spec_plain, client=client, api_key="test-key")
        assert record_plain.error is None
        assert record_plain.raw_output == '{"ok": true}'
        assert record_plain.input_tokens == 1000
        assert record_plain.output_tokens == 200
        assert record_plain.cost_usd == pytest.approx(0.0014)

        plain_req = captured[0]
        assert str(plain_req.url) == "http://localhost:8000/v1/chat/completions"
        assert plain_req.headers["Authorization"] == "Bearer test-key"
        plain_body = json.loads(plain_req.content)
        assert "response_format" not in plain_body

        spec_guided = spec_plain.model_copy(update={"guided_json": True})
        record_guided = run_openai_compat(item, spec_guided, client=client, api_key="test-key")
        assert record_guided.error is None

        guided_body = json.loads(captured[1].content)
        assert guided_body["response_format"]["type"] == "json_schema"
        assert guided_body["response_format"]["json_schema"]["strict"] is True
        assert (
            guided_body["response_format"]["json_schema"]["schema"]
            == ExtractionResult.model_json_schema()
        )
    finally:
        client.close()


def test_run_anthropic() -> None:
    item = _make_item()
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "content": [
                    {"type": "text", "text": '{"document": '},
                    {"type": "text", "text": "{}}"},
                ],
                "usage": {"input_tokens": 500, "output_tokens": 100},
            },
        )

    spec = ModelSpec(
        name="claude-test",
        provider="anthropic",
        model_id="claude-sonnet-test",
        input_cost_per_1m=3.0,
        output_cost_per_1m=15.0,
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        record = run_anthropic(item, spec, client=client, api_key="anth-key")
    finally:
        client.close()

    assert record.error is None
    assert record.raw_output == '{"document": {}}'
    assert record.input_tokens == 500
    assert record.output_tokens == 100
    assert record.cost_usd == pytest.approx(0.003)

    req = captured[0]
    assert str(req.url) == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == "anth-key"
    assert req.headers["anthropic-version"] == "2023-06-01"
    body = json.loads(req.content)
    assert body["model"] == "claude-sonnet-test"
    assert "system" in body
    assert len(body["messages"]) == 1
    assert body["messages"][0]["role"] == "user"


def test_run_gemini() -> None:
    item = _make_item()
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}],
                "usageMetadata": {"promptTokenCount": 400, "candidatesTokenCount": 50},
            },
        )

    spec = ModelSpec(
        name="gemini-test",
        provider="gemini",
        model_id="gemini-2.5-flash",
        guided_json=True,
        input_cost_per_1m=0.5,
        output_cost_per_1m=2.0,
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        record = run_gemini(item, spec, client=client, api_key="gem-key")
    finally:
        client.close()

    assert record.error is None
    assert record.raw_output == '{"ok": true}'
    assert record.input_tokens == 400
    assert record.output_tokens == 50
    assert record.cost_usd == pytest.approx(0.0003)

    req = captured[0]
    assert (
        str(req.url)
        == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=gem-key"
    )
    body = json.loads(req.content)
    assert "systemInstruction" in body
    assert body["contents"][0]["role"] == "user"
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["responseJsonSchema"] == ExtractionResult.model_json_schema()


def test_run_benchmark_cache_hit_skips_http(tmp_path: Path) -> None:
    item = _make_item()
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"cached": true}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    spec = ModelSpec(
        name="cached-model",
        provider="openai_compat",
        model_id="model-a",
    )
    cache_file = tmp_path / "cache.jsonl"
    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        first = run_benchmark([item], spec, cache_path=cache_file, client=client, api_key="k")
        second = run_benchmark([item], spec, cache_path=cache_file, client=client, api_key="k")
    finally:
        client.close()

    assert calls == 1
    assert first[0].raw_output == '{"cached": true}'
    assert second[0].raw_output == '{"cached": true}'
    assert second[0].item_id == item.item_id


def test_cache_key_changes_with_dimensions() -> None:
    item = _make_item("a", "Source text A")
    item_other = _make_item("b", "Source text B")
    spec = ModelSpec(
        name="m1",
        provider="openai_compat",
        model_id="id1",
        guided_json=False,
    )
    base = cache_key(spec, item, prompt_version="v1")
    assert base != cache_key(spec.model_copy(update={"name": "m2"}), item, "v1")
    assert base != cache_key(spec.model_copy(update={"model_id": "id2"}), item, "v1")
    assert base != cache_key(spec, item, prompt_version="v2")
    assert base != cache_key(spec, item_other, prompt_version="v1")
    assert base != cache_key(spec.model_copy(update={"guided_json": True}), item, "v1")


def test_run_benchmark_does_not_cache_errors(tmp_path: Path) -> None:
    item = _make_item()
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(500, text="server error")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"recovered": true}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    spec = ModelSpec(name="retry-model", provider="openai_compat", model_id="model-r")
    cache_file = tmp_path / "cache.jsonl"
    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        first = run_benchmark([item], spec, cache_path=cache_file, client=client, api_key="k")
        second = run_benchmark([item], spec, cache_path=cache_file, client=client, api_key="k")
    finally:
        client.close()

    assert calls == 2
    assert first[0].error is not None
    assert second[0].error is None
    assert second[0].raw_output == '{"recovered": true}'


def test_build_local_hf_kwargs_qwen3_and_ministral3() -> None:
    qwen_spec = ModelSpec(
        name="qwen3-4b-ft",
        provider="local_hf",
        model_id="Qwen/Qwen3-4B",
        enable_thinking=False,
        lora_path="outputs/qwen3-lora",
    )
    qwen_kwargs = build_local_hf_kwargs(qwen_spec)
    assert qwen_kwargs["chat_template_kwargs"] == {"enable_thinking": False}
    assert qwen_kwargs["lora_path"] == "outputs/qwen3-lora"
    assert qwen_kwargs["generate_kwargs"]["max_new_tokens"] == 1200

    qwen_default = ModelSpec(
        name="qwen3-default",
        provider="local_hf",
        model_id="Qwen/Qwen3-1.7B",
    )
    assert build_local_hf_kwargs(qwen_default)["chat_template_kwargs"] == {
        "enable_thinking": False
    }

    ministral_spec = ModelSpec(
        name="ministral-3-3b",
        provider="local_hf",
        model_id="mistralai/Ministral-3-3B-Instruct-2512",
        temperature=0.7,
    )
    ministral_kwargs = build_local_hf_kwargs(ministral_spec)
    assert ministral_kwargs["generate_kwargs"]["temperature"] == pytest.approx(0.1)
    assert ministral_kwargs["generate_kwargs"]["do_sample"] is True


def test_run_benchmark_rejects_local_hf() -> None:
    spec = ModelSpec(name="local", provider="local_hf", model_id="Qwen/Qwen3-4B")
    with pytest.raises(NotImplementedError):
        run_benchmark([_make_item()], spec)
