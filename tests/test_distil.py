"""Unit tests for the budget-capped distillation pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import pytest

from docextract_eu.dataset.distil import (
    DEFAULT_PRICING_USD_PER_1M,
    DistilStats,
    distil_chunks,
    estimate_distillation_cost,
    strip_code_fences,
)
from docextract_eu.prompts import PROMPT_VERSION
from docextract_eu.schema import DocumentChunk


def _make_chunk(
    chunk_id: str = "gdpr_art35_01",
    text: str = (
        "Article 35. Where a type of processing is likely to result in a high risk "
        "to the rights and freedoms of natural persons, the controller shall carry out "
        "an assessment of the impact of the envisaged processing operations."
    ),
    language: str = "en",
) -> DocumentChunk:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_id="gdpr_2016",
        doc_family_id="fam_gdpr",
        title="General Data Protection Regulation",
        doc_type="regulation",
        language=language,
        section_heading="Article 35",
        text=text,
        char_count=len(text),
        approx_tokens=max(1, len(text) // 4),
        sha256=digest,
    )


def _valid_payload(quote: str, language: str = "en", article: str | None = "Article 35") -> dict:
    return {
        "document": {
            "title": "General Data Protection Regulation",
            "doc_type": "regulation",
            "language": language,
            "effective_date": None,
            "applicability_status": "in_force",
        },
        "fields": [
            {
                "field_name": "dpia_required_trigger",
                "value": "High risk processing requires a DPIA.",
                "obligation_type": "mandatory",
                "status": "extracted",
                "evidence": {
                    "article": article,
                    "recital": None,
                    "quote": quote,
                },
                "needs_human_review": False,
            }
        ],
        "summary": {
            "executive_bullets": ["Controllers must conduct a DPIA for high-risk processing."],
            "open_questions": [],
        },
    }


def _mock_response(content: str, prompt_tokens: int = 1000, completion_tokens: int = 200) -> dict:
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
    }


def test_strip_code_fences_handles_json_and_plain_blocks() -> None:
    assert strip_code_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fences('```\n{"a": 2}\n```') == '{"a": 2}'
    assert strip_code_fences('  {"a": 3}  ') == '{"a": 3}'


def test_estimate_distillation_cost_and_custom_pricing() -> None:
    chunks = [_make_chunk("c1"), _make_chunk("c2", text="Article 36. Prior consultation.")]
    est_default = estimate_distillation_cost(chunks, model="deepseek-chat", avg_output_tokens=500)
    assert est_default["num_chunks"] == 2.0
    assert est_default["input_tokens"] > 0
    assert est_default["output_tokens"] == 1000.0
    assert est_default["input_price_per_1m"] == DEFAULT_PRICING_USD_PER_1M["deepseek-chat"]["input"]
    assert est_default["estimated_cost_usd"] == pytest.approx(
        est_default["input_cost_usd"] + est_default["output_cost_usd"]
    )

    custom_pricing = {"deepseek-chat": {"input": 1.0, "output": 2.0}}
    est_custom = estimate_distillation_cost(
        chunks,
        model="deepseek-chat",
        avg_output_tokens=500,
        pricing=custom_pricing,
    )
    assert est_custom["input_price_per_1m"] == 1.0
    assert est_custom["output_price_per_1m"] == 2.0
    assert est_custom["estimated_cost_usd"] > est_default["estimated_cost_usd"]


def test_dry_run_sends_zero_requests_and_reports_cost(tmp_path: Path) -> None:
    chunks = [_make_chunk("c1"), _make_chunk("c2", text="Article 36. Prior consultation.")]
    cache_path = tmp_path / "cache.jsonl"
    requests_seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        return httpx.Response(500)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        results, stats = distil_chunks(
            chunks,
            provider="deepseek",
            model="deepseek-chat",
            cache_path=cache_path,
            max_cost_usd=2.0,
            dry_run=True,
            client=client,
            api_key="unused",
        )
    finally:
        client.close()

    expected = estimate_distillation_cost(chunks, model="deepseek-chat", avg_output_tokens=700)
    assert requests_seen == []
    assert results == []
    assert isinstance(stats, DistilStats)
    assert stats.total == 2
    assert stats.cached == 0
    assert stats.input_tokens == int(expected["input_tokens"])
    assert stats.output_tokens == int(expected["output_tokens"])
    assert stats.estimated_cost_usd == pytest.approx(expected["estimated_cost_usd"])
    assert not cache_path.exists()


def test_first_try_pass_with_code_fences_and_cache_hit(tmp_path: Path) -> None:
    chunk = _make_chunk()
    quote = "the controller shall carry out an assessment of the impact"
    payload = _valid_payload(quote)
    fenced_content = f"```json\n{json.dumps(payload)}\n```"
    cache_path = tmp_path / "nested" / "cache.jsonl"
    requests_seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        return httpx.Response(200, json=_mock_response(fenced_content, 1200, 300))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        results_1, stats_1 = distil_chunks(
            [chunk],
            provider="openrouter",
            model="deepseek/deepseek-chat",
            cache_path=cache_path,
            max_cost_usd=1.0,
            client=client,
            api_key="or-test-key",
        )
        results_2, stats_2 = distil_chunks(
            [chunk],
            provider="openrouter",
            model="deepseek/deepseek-chat",
            cache_path=cache_path,
            max_cost_usd=1.0,
            client=client,
            api_key=None,
        )
    finally:
        client.close()

    assert len(requests_seen) == 1
    assert str(requests_seen[0].url) == "https://openrouter.ai/api/v1/chat/completions"
    assert requests_seen[0].headers["Authorization"] == "Bearer or-test-key"

    assert len(results_1) == 1
    assert results_1[0][1].fields[0].evidence.quote == quote
    assert stats_1.total == 1
    assert stats_1.cached == 0
    assert stats_1.passed_first_try == 1
    assert stats_1.passed_after_retry == 0
    assert stats_1.rejected == 0
    assert stats_1.budget_stopped == 0
    assert stats_1.input_tokens == 1200
    assert stats_1.output_tokens == 300
    assert stats_1.estimated_cost_usd > 0

    lines = [line for line in cache_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 1
    cached_row = json.loads(lines[0])
    assert cached_row["model"] == "deepseek/deepseek-chat"
    assert cached_row["prompt_version"] == PROMPT_VERSION
    assert cached_row["chunk_sha256"] == chunk.sha256
    assert cached_row["passed"] is True

    assert len(results_2) == 1
    assert results_2[0][1] == results_1[0][1]
    assert stats_2.total == 1
    assert stats_2.cached == 1
    assert stats_2.passed_first_try == 0
    assert stats_2.estimated_cost_usd == 0.0


def test_corrective_retry_after_invalid_quote_passes_on_attempt_two(tmp_path: Path) -> None:
    chunk = _make_chunk()
    bad_payload = _valid_payload("completely fabricated sentence absent from source text")
    good_quote = "likely to result in a high risk to the rights and freedoms"
    good_payload = _valid_payload(good_quote)
    cache_path = tmp_path / "cache.jsonl"
    requests_seen: list[httpx.Request] = []
    responses = [
        _mock_response(json.dumps(bad_payload), 1000, 200),
        _mock_response(json.dumps(good_payload), 1300, 220),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        idx = len(requests_seen) - 1
        return httpx.Response(200, json=responses[idx])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        results, stats = distil_chunks(
            [chunk],
            provider="deepseek",
            model="deepseek-chat",
            cache_path=cache_path,
            max_cost_usd=1.0,
            client=client,
            api_key="ds-test-key",
        )
    finally:
        client.close()

    assert len(requests_seen) == 2
    assert str(requests_seen[0].url) == "https://api.deepseek.com/v1/chat/completions"

    retry_body = json.loads(requests_seen[1].content)
    assert len(retry_body["messages"]) == 4
    assert retry_body["messages"][2]["role"] == "assistant"
    assert "quote score" in retry_body["messages"][3]["content"]

    assert len(results) == 1
    assert results[0][1].fields[0].evidence.quote == good_quote
    assert stats.passed_first_try == 0
    assert stats.passed_after_retry == 1
    assert stats.rejected == 0
    assert stats.input_tokens == 2300
    assert stats.output_tokens == 420


def test_max_cost_cap_halts_cleanly(tmp_path: Path) -> None:
    chunk_1 = _make_chunk("c1")
    chunk_2 = _make_chunk(
        "c2",
        text=(
            "Article 35. The controller shall seek the advice of the data protection officer "
            "where designated when carrying out a data protection impact assessment."
        ),
    )
    quote_1 = "the controller shall carry out an assessment of the impact"
    cache_path = tmp_path / "cache.jsonl"
    requests_seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        return httpx.Response(
            200,
            json=_mock_response(json.dumps(_valid_payload(quote_1)), 1000, 500),
        )

    single_est = estimate_distillation_cost([chunk_1], model="deepseek-chat", avg_output_tokens=700)
    tight_cap = single_est["estimated_cost_usd"] * 1.15

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        results, stats = distil_chunks(
            [chunk_1, chunk_2],
            provider="deepseek",
            model="deepseek-chat",
            cache_path=cache_path,
            max_cost_usd=tight_cap,
            client=client,
            api_key="ds-test-key",
        )
    finally:
        client.close()

    assert len(requests_seen) == 1
    assert len(results) == 1
    assert stats.total == 2
    assert stats.passed_first_try == 1
    assert stats.budget_stopped == 1
    assert stats.estimated_cost_usd <= tight_cap

    zero_budget_requests: list[httpx.Request] = []

    def deny_handler(request: httpx.Request) -> httpx.Response:
        zero_budget_requests.append(request)
        return httpx.Response(500)

    client_zero = httpx.Client(transport=httpx.MockTransport(deny_handler))
    try:
        res_zero, stats_zero = distil_chunks(
            [chunk_2],
            provider="deepseek",
            model="deepseek-chat",
            cache_path=cache_path,
            max_cost_usd=0.0,
            client=client_zero,
            api_key="ds-test-key",
        )
    finally:
        client_zero.close()

    assert zero_budget_requests == []
    assert res_zero == []
    assert stats_zero.budget_stopped == 1
    assert stats_zero.estimated_cost_usd == 0.0


def test_rejected_after_retry_and_cached(tmp_path: Path) -> None:
    chunk = _make_chunk()
    bad_payload = _valid_payload("invented text not present anywhere in source")
    cache_path = tmp_path / "cache.jsonl"
    requests_seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        return httpx.Response(200, json=_mock_response(json.dumps(bad_payload), 900, 150))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        results_1, stats_1 = distil_chunks(
            [chunk],
            provider="deepseek",
            model="deepseek-chat",
            cache_path=cache_path,
            max_cost_usd=1.0,
            client=client,
            api_key="ds-test-key",
        )
        results_2, stats_2 = distil_chunks(
            [chunk],
            provider="deepseek",
            model="deepseek-chat",
            cache_path=cache_path,
            max_cost_usd=1.0,
            client=client,
            api_key="ds-test-key",
        )
    finally:
        client.close()

    assert len(requests_seen) == 2
    assert results_1 == []
    assert stats_1.rejected == 1
    assert stats_1.passed_first_try == 0
    assert stats_1.passed_after_retry == 0
    assert results_2 == []
    assert stats_2.cached == 1


def test_openrouter_free_model_zero_cost(tmp_path: Path) -> None:
    chunk = _make_chunk()
    model_id = "nvidia/nemotron-3-nano-30b-a3b:free"
    cache_path = tmp_path / "cache.jsonl"
    requests_seen: list[httpx.Request] = []

    estimate = estimate_distillation_cost([chunk], model=model_id)
    assert estimate["estimated_cost_usd"] == 0.0

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        return httpx.Response(
            200,
            json=_mock_response(
                json.dumps(
                    _valid_payload(
                        "likely to result in a high risk to the rights and freedoms"
                    )
                ),
                1200,
                400,
            ),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        results, stats = distil_chunks(
            [chunk],
            provider="openrouter",
            model=model_id,
            cache_path=cache_path,
            max_cost_usd=0.0,
            client=client,
            api_key="or-test-key",
        )
    finally:
        client.close()

    assert len(requests_seen) == 1
    assert len(results) == 1
    assert stats.passed_first_try == 1
    assert stats.budget_stopped == 0
    assert stats.estimated_cost_usd == 0.0


def test_http_429_retries_with_retry_after(tmp_path: Path) -> None:
    chunk = _make_chunk()
    cache_path = tmp_path / "cache.jsonl"
    sleeps: list[float] = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, json={"error": "rate limit"})
        return httpx.Response(
            200,
            json=_mock_response(
                json.dumps(
                    _valid_payload("likely to result in a high risk to the rights and freedoms")
                ),
                1000,
                300,
            ),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        results, stats = distil_chunks(
            [chunk],
            provider="openrouter",
            model="z-ai/glm-5.3:free",
            cache_path=cache_path,
            max_cost_usd=0.0,
            client=client,
            api_key="or-test-key",
            sleep_fn=sleeps.append,
        )
    finally:
        client.close()

    assert calls == 2
    assert sleeps == [1.5]
    assert len(results) == 1
    assert stats.passed_first_try == 1


def test_request_delay_between_api_calls(tmp_path: Path) -> None:
    quote_1 = "likely to result in a high risk"
    quote_2 = "shall carry out an assessment"
    chunk_1 = _make_chunk(
        chunk_id="c1",
        text=f"Article 35. Processing is {quote_1} to natural persons.",
    )
    chunk_2 = _make_chunk(
        chunk_id="c2",
        text=f"Article 35. The controller {quote_2} of the processing.",
    )
    cache_path = tmp_path / "cache.jsonl"
    sleeps: list[float] = []
    quotes = [quote_1, quote_2]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_mock_response(json.dumps(_valid_payload(quotes.pop(0))), 500, 200),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        results, stats = distil_chunks(
            [chunk_1, chunk_2],
            provider="openrouter",
            model="z-ai/glm-5.3:free",
            cache_path=cache_path,
            max_cost_usd=0.0,
            client=client,
            api_key="or-test-key",
            request_delay_s=2.5,
            sleep_fn=sleeps.append,
        )
    finally:
        client.close()

    assert len(results) == 2
    assert stats.passed_first_try == 2
    assert sleeps == [2.5]


def test_parallel_distil_preserves_order_and_cache(tmp_path: Path) -> None:
    quotes = [
        "alpha trigger condition",
        "beta trigger condition",
        "gamma trigger condition",
        "delta trigger condition",
    ]
    chunks = [
        _make_chunk(chunk_id=f"c{i}", text=f"Article 35. Rule {q} applies.")
        for i, q in enumerate(quotes)
    ]
    cache_path = tmp_path / "cache.jsonl"
    progress_seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_text = body["messages"][1]["content"]
        matched = next(q for q in quotes if q in user_text)
        return httpx.Response(
            200,
            json=_mock_response(json.dumps(_valid_payload(matched)), 500, 200),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        results, stats = distil_chunks(
            chunks,
            provider="deepseek",
            model="deepseek-chat",
            cache_path=cache_path,
            max_cost_usd=1.0,
            client=client,
            api_key="ds-test-key",
            concurrency=4,
            on_progress=lambda done, total, s: progress_seen.append(done),
        )
    finally:
        client.close()

    assert [chunk.chunk_id for chunk, _ in results] == ["c0", "c1", "c2", "c3"]
    assert stats.passed_first_try == 4
    assert stats.rejected == 0
    assert sorted(progress_seen) == [1, 2, 3, 4]
    cache_lines = cache_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(cache_lines) == 4
    for line in cache_lines:
        parsed = json.loads(line)
        assert parsed["passed"] is True


def test_parallel_distil_honours_budget_cap(tmp_path: Path) -> None:
    chunks = [
        _make_chunk(
            chunk_id=f"c{i}",
            text=f"Article 35. Condition {i} likely to result in a high risk.",
        )
        for i in range(4)
    ]
    cache_path = tmp_path / "cache.jsonl"
    single_est = estimate_distillation_cost([chunks[0]], model="deepseek-chat")
    tight_cap = single_est["estimated_cost_usd"] * 1.15
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json=_mock_response(
                json.dumps(_valid_payload("likely to result in a high risk")),
                500,
                200,
            ),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        results, stats = distil_chunks(
            chunks,
            provider="deepseek",
            model="deepseek-chat",
            cache_path=cache_path,
            max_cost_usd=tight_cap,
            client=client,
            api_key="ds-test-key",
            concurrency=4,
        )
    finally:
        client.close()

    assert calls == 1
    assert len(results) == 1
    assert stats.budget_stopped == 1
    assert stats.estimated_cost_usd <= tight_cap


def test_distil_invalid_concurrency_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="concurrency"):
        distil_chunks(
            [_make_chunk()],
            provider="deepseek",
            cache_path=tmp_path / "cache.jsonl",
            concurrency=0,
            dry_run=True,
        )


def test_cross_model_cache_reuse_and_strict_mode(tmp_path: Path) -> None:
    chunk_passed = _make_chunk(
        chunk_id="c_passed",
        text="Article 35. Processing likely to result in a high risk requires a DPIA.",
    )
    chunk_rejected = _make_chunk(
        chunk_id="c_rejected",
        text="Article 36. Prior consultation applies where high risk remains.",
    )
    cache_path = tmp_path / "cache.jsonl"
    passed_payload = _valid_payload("likely to result in a high risk")
    records = [
        {
            "model": "deepseek-chat",
            "prompt_version": PROMPT_VERSION,
            "chunk_sha256": chunk_passed.sha256,
            "chunk_id": chunk_passed.chunk_id,
            "provider": "deepseek",
            "passed": True,
            "attempts": 1,
            "errors": [],
            "input_tokens": 500,
            "output_tokens": 100,
            "cost_usd": 0.001,
            "result": passed_payload,
        },
        {
            "model": "broken/model:floor",
            "prompt_version": PROMPT_VERSION,
            "chunk_sha256": chunk_rejected.sha256,
            "chunk_id": chunk_rejected.chunk_id,
            "provider": "openrouter",
            "passed": False,
            "attempts": 2,
            "errors": ["invalid json"],
            "input_tokens": 500,
            "output_tokens": 100,
            "cost_usd": 0.001,
            "result": None,
        },
    ]
    cache_path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )

    _, dry_stats = distil_chunks(
        [chunk_passed, chunk_rejected],
        provider="openrouter",
        model="other/model",
        cache_path=cache_path,
        dry_run=True,
    )
    assert dry_stats.cached == 1

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        body = request.content.decode("utf-8")
        if "Article 36. Prior consultation" in body:
            quote, article = "Prior consultation applies", "Article 36"
        else:
            quote, article = "likely to result in a high risk", "Article 35"
        return httpx.Response(
            200,
            json=_mock_response(json.dumps(_valid_payload(quote, article=article)), 400, 100),
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        results, stats = distil_chunks(
            [chunk_passed, chunk_rejected],
            provider="openrouter",
            model="other/model",
            cache_path=cache_path,
            max_cost_usd=1.0,
            client=client,
            api_key="or-test-key",
        )
        assert stats.cached == 1
        assert stats.passed_first_try == 1
        assert len(calls) == 1
        assert len(results) == 2

        calls.clear()
        _, strict_stats = distil_chunks(
            [chunk_passed],
            provider="openrouter",
            model="brand-new/model",
            cache_path=cache_path,
            max_cost_usd=1.0,
            client=client,
            api_key="or-test-key",
            cache_any_model=False,
        )
        assert strict_stats.cached == 0
        assert len(calls) == 1
    finally:
        client.close()


def test_openai_and_anthropic_providers_mocked(tmp_path: Path) -> None:
    chunk = _make_chunk()
    quote = "likely to result in a high risk to the rights and freedoms"
    payload = _valid_payload(quote)

    openai_seen: list[httpx.Request] = []

    def openai_handler(request: httpx.Request) -> httpx.Response:
        openai_seen.append(request)
        return httpx.Response(200, json=_mock_response(json.dumps(payload), 800, 150))

    with httpx.Client(transport=httpx.MockTransport(openai_handler)) as client:
        results, stats = distil_chunks(
            [chunk],
            provider="openai",
            cache_path=tmp_path / "openai_cache.jsonl",
            client=client,
            api_key="sk-openai-test",
        )
    assert len(results) == 1
    assert stats.passed_first_try == 1
    assert str(openai_seen[0].url) == "https://api.openai.com/v1/chat/completions"
    assert openai_seen[0].headers["Authorization"] == "Bearer sk-openai-test"

    anth_seen: list[httpx.Request] = []

    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        anth_seen.append(request)
        body = json.loads(request.content.decode("utf-8"))
        assert "system" in body
        assert all(m["role"] != "system" for m in body["messages"])
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": json.dumps(payload)}],
                "usage": {"input_tokens": 900, "output_tokens": 200},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(anthropic_handler)) as client:
        results, stats = distil_chunks(
            [chunk],
            provider="anthropic",
            cache_path=tmp_path / "anth_cache.jsonl",
            client=client,
            api_key="sk-ant-test",
        )
    assert len(results) == 1
    assert stats.passed_first_try == 1
    assert stats.input_tokens == 900
    assert stats.output_tokens == 200
    assert str(anth_seen[0].url) == "https://api.anthropic.com/v1/messages"
    assert anth_seen[0].headers["x-api-key"] == "sk-ant-test"
    assert anth_seen[0].headers["anthropic-version"] == "2023-06-01"


def test_call_teacher_retries_without_deprecated_temperature(tmp_path: Path) -> None:
    chunk = _make_chunk()
    quote = "likely to result in a high risk to the rights and freedoms"
    payload = _valid_payload(quote)
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        bodies.append(body)
        if "temperature" in body:
            return httpx.Response(
                400,
                json={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "`temperature` is deprecated for this model.",
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": json.dumps(payload)}],
                "usage": {"input_tokens": 700, "output_tokens": 150},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results, stats = distil_chunks(
            [chunk],
            provider="anthropic",
            cache_path=tmp_path / "temp_retry_cache.jsonl",
            client=client,
            api_key="sk-ant-test",
        )
    assert len(results) == 1
    assert stats.passed_first_try == 1
    assert len(bodies) == 2
    assert "temperature" in bodies[0]
    assert "temperature" not in bodies[1]


def test_parallel_distil_exits_promptly_on_keyboard_interrupt(tmp_path: Path) -> None:
    chunks = [
        _make_chunk(
            chunk_id=f"c{i}",
            text=f"Article 35. Condition {i} likely to result in a high risk.",
        )
        for i in range(6)
    ]
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json=_mock_response(
                json.dumps(_valid_payload("likely to result in a high risk")),
                400,
                100,
            ),
        )

    def interrupt_on_first(done: int, total: int, stats: DistilStats) -> None:
        raise KeyboardInterrupt()

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(KeyboardInterrupt):
            distil_chunks(
                chunks,
                provider="deepseek",
                cache_path=tmp_path / "ki_cache.jsonl",
                client=client,
                api_key="ds-test-key",
                concurrency=4,
                on_progress=interrupt_on_first,
            )
    finally:
        client.close()


def test_distil_logs_retries_on_429_and_timeout(tmp_path: Path) -> None:
    chunk = _make_chunk(
        chunk_id="retry-vis-1",
        text="Article 35. Processing likely to result in a high risk.",
    )
    payload = _valid_payload("likely to result in a high risk")
    calls = 0
    retry_messages: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("timed out", request=request)
        if calls == 2:
            return httpx.Response(429, headers={"Retry-After": "1"}, text="rate limited")
        return httpx.Response(200, json=_mock_response(json.dumps(payload), 400, 100))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        results, stats = distil_chunks(
            [chunk],
            provider="openai",
            cache_path=tmp_path / "retry_vis.jsonl",
            client=client,
            api_key="sk-test",
            sleep_fn=lambda _s: None,
            on_retry=retry_messages.append,
        )
    finally:
        client.close()

    assert len(results) == 1
    assert stats.passed_first_try == 1
    assert calls == 3
    assert len(retry_messages) == 2
    assert "ReadTimeout" in retry_messages[0]
    assert "retry-vis-1" in retry_messages[0]
    assert "HTTP 429" in retry_messages[1]
    assert "retry-vis-1" in retry_messages[1]
