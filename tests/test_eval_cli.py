"""Unit tests for eval model config loading, retries, concurrency, and stratified metrics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import pytest

from docextract_eu.analysis.report import render_breakdown_markdown
from docextract_eu.eval.metrics import score_predictions
from docextract_eu.eval.runners import (
    ModelSpec,
    PredictionRecord,
    load_model_specs,
    run_anthropic,
    run_benchmark,
)
from docextract_eu.schema import (
    BenchmarkItem,
    DocumentChunk,
    DocumentMetadata,
    ExtractionResult,
    Summary,
)


def _item(
    item_id: str,
    difficulty: str = "easy",
    length_bucket: str = "short",
    is_negative_case: bool = False,
) -> BenchmarkItem:
    text = f"Sample clause for {item_id}."
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    chunk = DocumentChunk(
        chunk_id=f"c-{item_id}",
        doc_id="doc-1",
        doc_family_id="fam-1",
        title="Doc",
        doc_type="regulation",
        language="en",
        section_heading="Art. 1",
        text=text,
        char_count=len(text),
        approx_tokens=600,
        sha256=digest,
    )
    gold = ExtractionResult(
        document=DocumentMetadata(
            title="Doc",
            doc_type="regulation",
            language="en",
            effective_date=None,
            applicability_status="in_force",
        ),
        fields=[],
        summary=Summary(executive_bullets=["Summary."]),
    )
    return BenchmarkItem(
        item_id=item_id,
        chunk=chunk,
        gold=gold,
        difficulty=difficulty,  # type: ignore[arg-type]
        length_bucket=length_bucket,  # type: ignore[arg-type]
        is_negative_case=is_negative_case,
    )


def test_empty_models_yaml_loads_cleanly() -> None:
    specs = load_model_specs(Path("configs/eval/models.yaml"))
    assert specs == []


def test_load_model_specs_expands_shorthand_providers(tmp_path: Path) -> None:
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "models:\n"
        "  - provider: openrouter\n"
        "    model_id: anthropic/claude-sonnet-4\n"
        "  - provider: anthropic\n"
        "    model_id: claude-3-5-haiku-latest\n"
        "  - provider: local_server\n"
        "    model_id: DocExtract-EU-M_8B_Q4_K_M\n",
        encoding="utf-8",
    )
    specs = load_model_specs(cfg)
    assert len(specs) == 3
    assert specs[0].provider == "openai_compat"
    assert specs[0].base_url == "https://openrouter.ai/api/v1"
    assert specs[0].api_key_env == "OPENROUTER_API_KEY"
    assert specs[0].name == "anthropic-claude-sonnet-4"
    assert specs[0].max_tokens == 2048
    assert specs[1].provider == "anthropic"
    assert specs[1].api_key_env == "ANTHROPIC_API_KEY"
    assert specs[2].provider == "openai_compat"
    assert specs[2].base_url == "http://localhost:1234/v1"
    assert specs[2].api_key_env is None


def test_run_anthropic_retries_without_temperature_on_400() -> None:
    item = _item("t1")
    seen_bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_bodies.append(body)
        if len(seen_bodies) == 1:
            return httpx.Response(
                400,
                json={"error": {"message": "`temperature` is deprecated for this model."}},
            )
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "{}"}],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    spec = ModelSpec(name="anth", provider="anthropic", model_id="claude-next")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        record = run_anthropic(item, spec, client=client, api_key="k")

    assert record.error is None
    assert len(seen_bodies) == 2
    assert "temperature" in seen_bodies[0]
    assert "temperature" not in seen_bodies[1]


def test_run_benchmark_concurrent_preserves_order(tmp_path: Path) -> None:
    items = [_item(f"i-{idx}") for idx in range(4)]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        content = body["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content[:12]}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            },
        )

    spec = ModelSpec(name="par", provider="openai_compat", model_id="m")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        records = run_benchmark(
            items,
            spec,
            cache_path=tmp_path / "cache.jsonl",
            client=client,
            api_key="k",
            concurrency=3,
        )

    assert [r.item_id for r in records] == [f"i-{idx}" for idx in range(4)]


def test_metrics_stratify_by_difficulty_length_and_abstention() -> None:
    item_easy = _item("e1", difficulty="easy", length_bucket="short", is_negative_case=False)
    item_hard = _item("h1", difficulty="hard", length_bucket="long", is_negative_case=True)

    valid_empty = item_easy.gold.model_dump_json()
    preds = [
        PredictionRecord(
            item_id="e1",
            model_name="m",
            raw_output=valid_empty,
            latency_s=0.1,
            input_tokens=10,
            output_tokens=10,
            cost_usd=0.0,
        ),
        PredictionRecord(
            item_id="h1",
            model_name="m",
            raw_output=valid_empty,
            latency_s=0.2,
            input_tokens=10,
            output_tokens=10,
            cost_usd=0.0,
        ),
    ]

    metrics = score_predictions([item_easy, item_hard], preds, model_name="m")
    assert set(metrics.by_difficulty.keys()) == {"easy", "hard"}
    assert set(metrics.by_length_bucket.keys()) == {"long", "short"}
    assert metrics.abstention_accuracy == pytest.approx(1.0)

    md = render_breakdown_markdown([metrics], "difficulty")
    assert "| easy | hard |" in md
    assert "| m |" in md
