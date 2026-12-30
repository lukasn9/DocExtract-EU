"""Unit tests for the blind Gemini judge and human audit agreement helpers."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from docextract_eu.eval.gemini_judge import (
    JudgeScore,
    assign_blind_labels,
    build_judge_prompt,
    judge_prediction,
)
from docextract_eu.eval.human_audit import (
    AUDIT_FIELDNAMES,
    cohens_kappa,
    compute_judge_agreement,
    export_audit_csv,
    sample_audit_slice,
    spearman_rho,
)
from docextract_eu.eval.runners import PredictionRecord
from docextract_eu.schema import (
    BenchmarkItem,
    DocumentChunk,
    DocumentMetadata,
    ExtractionResult,
    Language,
    Summary,
)


def _make_item(item_id: str, language: Language = "en") -> BenchmarkItem:
    text = f"Article 1 ({language}) applies to regulated organisations {item_id}."
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    chunk = DocumentChunk(
        chunk_id=f"chunk-{item_id}",
        doc_id=f"doc-{item_id}",
        doc_family_id=f"fam-{item_id}",
        title="Test Regulation",
        doc_type="regulation",
        language=language,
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
            language=language,
            effective_date=None,
            applicability_status="in_force",
        ),
        fields=[],
        summary=Summary(executive_bullets=["Applies to regulated organisations."]),
    )
    return BenchmarkItem(item_id=item_id, chunk=chunk, gold=gold)


def _make_prediction(item_id: str, model_name: str = "model-x") -> PredictionRecord:
    return PredictionRecord(
        item_id=item_id,
        model_name=model_name,
        raw_output='{"document": {}, "fields": [], "summary": {}}',
        latency_s=0.5,
        input_tokens=100,
        output_tokens=50,
        cost_usd=0.0,
    )


def test_assign_blind_labels_is_deterministic_and_anonymised() -> None:
    names = ["gpt-4o", "claude-sonnet", "qwen3-8b", "ministral-3-8b"]
    mapping_first = assign_blind_labels(names, seed=42)
    mapping_reordered = assign_blind_labels(list(reversed(names)), seed=42)
    assert mapping_first == mapping_reordered
    assert set(mapping_first.keys()) == set(names)
    assert set(mapping_first.values()) == {"model_a", "model_b", "model_c", "model_d"}
    for real_name, anon_label in mapping_first.items():
        assert real_name not in anon_label


def test_assign_blind_labels_handles_more_than_26_models() -> None:
    names = [f"candidate-{i}" for i in range(28)]
    mapping = assign_blind_labels(names, seed=7)
    assert len(set(mapping.values())) == 28
    assert "model_aa" in mapping.values()
    assert "model_ab" in mapping.values()


def test_build_judge_prompt_contains_rubric_and_payloads() -> None:
    item = _make_item("item-1", language="nl")
    pred_json = '{"summary": {"executive_bullets": ["Test."]}}'
    prompt = build_judge_prompt(item, pred_json)
    for dimension in (
        "value_equivalence",
        "summary_faithfulness",
        "summary_completeness",
        "open_questions_usefulness",
    ):
        assert dimension in prompt
    assert item.chunk.text in prompt
    assert pred_json in prompt
    assert "\u2014" not in prompt


def test_judge_score_bounds_validation() -> None:
    with pytest.raises(ValidationError):
        JudgeScore(
            item_id="item-1",
            anon_label="model_a",
            value_equivalence=6,
            summary_faithfulness=4,
            summary_completeness=4,
            open_questions_usefulness=4,
            rationale="Out of bounds.",
        )


def test_judge_prediction_with_mock_transport() -> None:
    item = _make_item("item-42")
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        score_payload = {
            "value_equivalence": 4,
            "summary_faithfulness": 5,
            "summary_completeness": 4,
            "open_questions_usefulness": 5,
            "rationale": "Accurate extraction with minor wording differences.",
        }
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": json.dumps(score_payload)}],
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        result = judge_prediction(
            item=item,
            pred_json='{"ok": true}',
            anon_label="model_b",
            model_id="gemini-2.5-flash",
            api_key="test-key",
            client=client,
        )
    finally:
        client.close()

    assert result == JudgeScore(
        item_id="item-42",
        anon_label="model_b",
        value_equivalence=4,
        summary_faithfulness=5,
        summary_completeness=4,
        open_questions_usefulness=5,
        rationale="Accurate extraction with minor wording differences.",
    )
    assert len(captured) == 1
    request = captured[0]
    assert "models/gemini-2.5-flash:generateContent" in str(request.url)
    assert request.url.params["key"] == "test-key"
    body = json.loads(request.content)
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["temperature"] == 0.0


def test_sample_audit_slice_stratified_and_export_csv(tmp_path: Path) -> None:
    items = [
        *[_make_item(f"en-{i}", language="en") for i in range(12)],
        *[_make_item(f"nl-{i}", language="nl") for i in range(8)],
    ]
    predictions = [_make_prediction(item.item_id, model_name="qwen3") for item in items]

    slice_first = sample_audit_slice(items, predictions, fraction=0.25, seed=42)
    slice_second = sample_audit_slice(items, predictions, fraction=0.25, seed=42)
    assert slice_first == slice_second
    assert len(slice_first) == 5
    assert sum(1 for row in slice_first if row["language"] == "en") == 3
    assert sum(1 for row in slice_first if row["language"] == "nl") == 2

    out_path = tmp_path / "nested" / "audit.csv"
    export_audit_csv(slice_first, out_path)
    assert out_path.exists()

    with out_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == list(AUDIT_FIELDNAMES)
        loaded_rows = list(reader)
    assert len(loaded_rows) == 5
    assert {row["item_id"] for row in loaded_rows} == {str(row["item_id"]) for row in slice_first}


def test_sample_audit_slice_invalid_fraction() -> None:
    with pytest.raises(ValueError):
        sample_audit_slice([], [], fraction=1.5)


def test_cohens_kappa_perfect_and_known_disagreement() -> None:
    assert cohens_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert cohens_kappa([3, 3, 3], [3, 3, 3]) == pytest.approx(1.0)

    y_true = [1, 1, 1, 0, 0, 0]
    y_pred = [1, 1, 0, 0, 0, 1]
    assert cohens_kappa(y_true, y_pred) == pytest.approx(1.0 / 3.0)

    assert cohens_kappa([1, 0], [0, 1]) == pytest.approx(-1.0)


def test_spearman_rho_perfect_negative_and_tied_ranks() -> None:
    assert spearman_rho([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) == pytest.approx(1.0)
    assert spearman_rho([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]) == pytest.approx(-1.0)

    expected_tied = 3.75 / 4.5
    assert spearman_rho([1.0, 1.0, 2.0, 3.0], [1.0, 2.0, 2.0, 3.0]) == pytest.approx(expected_tied)
    assert spearman_rho([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0)


def test_compute_judge_agreement_metrics() -> None:
    human = [1, 2, 3, 4, 5]
    judge = [1, 2, 4, 4, 5]
    metrics = compute_judge_agreement(human, judge)
    assert set(metrics.keys()) == {
        "cohens_kappa",
        "spearman_rho",
        "exact_match_rate",
        "within_one_rate",
    }
    assert metrics["exact_match_rate"] == pytest.approx(0.8)
    assert metrics["within_one_rate"] == pytest.approx(1.0)
    assert metrics["cohens_kappa"] == pytest.approx(0.75)
    assert metrics["spearman_rho"] == pytest.approx(0.9746794344808963)
