"""Unit tests for deterministic evaluation metrics."""

from __future__ import annotations

import hashlib
import json

import pytest

from docextract_eu.eval.metrics import (
    PredictionRecord,
    score_predictions,
    strip_markdown_fences,
)
from docextract_eu.eval.runners import PredictionRecord as RunnersPredictionRecord
from docextract_eu.schema import (
    BenchmarkItem,
    DocType,
    DocumentChunk,
    DocumentMetadata,
    Evidence,
    ExtractedField,
    ExtractionResult,
    Language,
    Summary,
)


def _make_item(
    item_id: str,
    text: str,
    fields: list[ExtractedField],
    *,
    language: Language = "en",
    doc_type: DocType = "regulation",
    effective_date: str | None = "2026-08-02",
) -> BenchmarkItem:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    chunk = DocumentChunk(
        chunk_id=f"chunk-{item_id}",
        doc_id=f"doc-{item_id}",
        doc_family_id=f"fam-{item_id}",
        title="Test Regulation",
        doc_type=doc_type,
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
            doc_type=doc_type,
            language=language,
            effective_date=effective_date,
            applicability_status="in_force",
        ),
        fields=fields,
        summary=Summary(executive_bullets=["Summarises the obligation."]),
    )
    return BenchmarkItem(item_id=item_id, chunk=chunk, gold=gold)


def _make_prediction(
    item_id: str,
    raw_output: str,
    *,
    model_name: str = "test-model",
    latency_s: float = 1.0,
    input_tokens: int = 100,
    output_tokens: int = 200,
    cost_usd: float = 0.002,
    error: str | None = None,
) -> PredictionRecord:
    return PredictionRecord(
        item_id=item_id,
        model_name=model_name,
        raw_output=raw_output,
        latency_s=latency_s,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost_usd,
        error=error,
    )


def test_prediction_record_is_reused_from_runners() -> None:
    assert PredictionRecord is RunnersPredictionRecord


def test_strip_markdown_fences() -> None:
    payload = '{"ok": true}'
    assert strip_markdown_fences(f"```json\n{payload}\n```") == payload
    assert strip_markdown_fences(f"  ```\n{payload}\n```  ") == payload
    assert strip_markdown_fences(f"```JSON\r\n{payload}\r\n```") == payload
    assert strip_markdown_fences(f"  {payload}  ") == payload


def test_perfect_predictions_score_one() -> None:
    source_text = (
        "Recital 12. Providers must ensure transparency. "
        "Article 5. Prohibited practices shall not be placed on the market."
    )
    fields = [
        ExtractedField(
            field_name="transparency_obligation",
            value="Providers must ensure transparency",
            obligation_type="mandatory",
            status="extracted",
            evidence=Evidence(
                article="Article 5",
                recital="Recital 12",
                quote="Providers must ensure transparency.",
            ),
            needs_human_review=False,
        ),
        ExtractedField(
            field_name="prohibited_practice",
            value="Banned on the market",
            obligation_type="prohibited",
            status="ambiguous",
            evidence=Evidence(
                article="Article 5",
                recital=None,
                quote="Prohibited practices shall not be placed on the market.",
            ),
            needs_human_review=True,
        ),
    ]
    item = _make_item("item-1", source_text, fields)
    fenced_output = f"```json\n{json.dumps(item.gold.model_dump())}\n```"
    pred = _make_prediction(
        "item-1",
        fenced_output,
        latency_s=1.5,
        output_tokens=250,
        cost_usd=0.005,
    )

    metrics = score_predictions([item], [pred], model_name="test-model")
    assert metrics.model_name == "test-model"
    assert metrics.n_items == 1
    assert metrics.json_parse_rate == pytest.approx(1.0)
    assert metrics.schema_valid_rate == pytest.approx(1.0)
    assert metrics.metadata_accuracy == {
        "doc_type": 1.0,
        "language": 1.0,
        "effective_date": 1.0,
        "applicability_status": 1.0,
    }
    assert metrics.field_precision == pytest.approx(1.0)
    assert metrics.field_recall == pytest.approx(1.0)
    assert metrics.field_f1 == pytest.approx(1.0)
    assert metrics.obligation_type_accuracy == pytest.approx(1.0)
    assert metrics.status_accuracy == pytest.approx(1.0)
    assert metrics.human_review_f1 == pytest.approx(1.0)
    assert metrics.quote_grounding_rate == pytest.approx(1.0)
    assert metrics.article_f1 == pytest.approx(1.0)
    assert metrics.recital_f1 == pytest.approx(1.0)
    assert metrics.mean_latency_s == pytest.approx(1.5)
    assert metrics.mean_output_tokens == pytest.approx(250.0)
    assert metrics.cost_per_1k_usd == pytest.approx(5.0)


def test_broken_and_schema_invalid_json_handled_gracefully() -> None:
    source_text = "Article 10. Controllers shall maintain records."
    gold_fields = [
        ExtractedField(
            field_name="record_keeping",
            value="Maintain records",
            obligation_type="mandatory",
            status="extracted",
            evidence=Evidence(article="Article 10", quote="Controllers shall maintain records."),
        )
    ]
    items = [
        _make_item("ok", source_text, gold_fields),
        _make_item("broken", source_text, gold_fields),
        _make_item("bad-schema", source_text, gold_fields),
        _make_item("errored", source_text, gold_fields),
    ]
    preds = [
        _make_prediction("ok", items[0].gold.model_dump_json(), cost_usd=0.001),
        _make_prediction("broken", "{not valid json", cost_usd=0.001),
        _make_prediction("bad-schema", '{"document": {}}', cost_usd=0.001),
        _make_prediction(
            "errored",
            items[3].gold.model_dump_json(),
            cost_usd=0.0,
            error="TimeoutError: timed out",
        ),
    ]

    metrics = score_predictions(items, preds, model_name="test-model")
    assert metrics.n_items == 4
    assert metrics.json_parse_rate == pytest.approx(0.5)
    assert metrics.schema_valid_rate == pytest.approx(0.25)
    assert metrics.metadata_accuracy["doc_type"] == pytest.approx(0.25)
    assert metrics.field_precision == pytest.approx(1.0)
    assert metrics.field_recall == pytest.approx(0.25)
    assert metrics.field_f1 == pytest.approx(0.4)
    assert metrics.quote_grounding_rate == pytest.approx(1.0)
    assert metrics.article_f1 == pytest.approx(0.4)
    assert metrics.cost_per_1k_usd == pytest.approx(0.75)


def test_partial_field_overlap_and_multiset_metrics() -> None:
    source_text = (
        "Article 6. Processing shall be lawful. "
        "Recital 40. Consent should be freely given."
    )
    gold_fields = [
        ExtractedField(
            field_name="lawful_basis",
            value="Processing lawful",
            obligation_type="mandatory",
            status="extracted",
            evidence=Evidence(
                article="Article 6",
                recital="Recital 40",
                quote="Processing shall be lawful.",
            ),
            needs_human_review=True,
        ),
        ExtractedField(
            field_name="lawful_basis",
            value="Consent freely given",
            obligation_type="recommendation",
            status="extracted",
            evidence=Evidence(article="Article 6", quote="Consent should be freely given."),
            needs_human_review=False,
        ),
        ExtractedField(
            field_name="retention_period",
            value="5 years",
            obligation_type="mandatory",
            status="not_specified",
            evidence=Evidence(article="Article 7", quote="Processing shall be lawful."),
            needs_human_review=False,
        ),
    ]
    item = _make_item("item-p", source_text, gold_fields)

    pred_result = item.gold.model_copy(
        update={
            "fields": [
                ExtractedField(
                    field_name="lawful_basis",
                    value="Processing lawful",
                    obligation_type="mandatory",
                    status="extracted",
                    evidence=Evidence(
                        article="Art. 6",
                        recital="Overweging 40",
                        quote="Processing shall be lawful.",
                    ),
                    needs_human_review=True,
                ),
                ExtractedField(
                    field_name="extra_field",
                    value="Invented",
                    obligation_type="unknown",
                    status="ambiguous",
                    evidence=Evidence(
                        article="Article 99",
                        quote="This quote does not appear in the source text at all.",
                    ),
                    needs_human_review=False,
                ),
            ]
        }
    )
    pred = _make_prediction("item-p", pred_result.model_dump_json())

    metrics = score_predictions([item], [pred], model_name="test-model")
    assert metrics.field_precision == pytest.approx(0.5)
    assert metrics.field_recall == pytest.approx(1.0 / 3.0)
    assert metrics.field_f1 == pytest.approx(0.4)
    assert metrics.obligation_type_accuracy == pytest.approx(1.0)
    assert metrics.status_accuracy == pytest.approx(1.0)
    assert metrics.human_review_f1 == pytest.approx(1.0)
    assert metrics.quote_grounding_rate == pytest.approx(0.5)
    assert metrics.article_f1 == pytest.approx(0.5)
    assert metrics.recital_f1 == pytest.approx(1.0)


def test_language_and_doc_type_stratification() -> None:
    en_text = "Article 5. Providers must keep technical documentation."
    nl_text = "Artikel 5. Aanbieders moeten technische documentatie bewaren."
    en_item = _make_item(
        "en-1",
        en_text,
        [
            ExtractedField(
                field_name="technical_documentation",
                value="Keep docs",
                obligation_type="mandatory",
                status="extracted",
                evidence=Evidence(
                    article="Article 5",
                    quote="Providers must keep technical documentation.",
                ),
            )
        ],
        language="en",
        doc_type="regulation",
    )
    nl_item = _make_item(
        "nl-1",
        nl_text,
        [
            ExtractedField(
                field_name="technical_documentation",
                value="Bewaar documentatie",
                obligation_type="mandatory",
                status="extracted",
                evidence=Evidence(
                    article="Artikel 5",
                    quote="Aanbieders moeten technische documentatie bewaren.",
                ),
            )
        ],
        language="nl",
        doc_type="national_statute",
    )
    preds = [
        _make_prediction("en-1", en_item.gold.model_dump_json(), latency_s=1.0),
        _make_prediction("nl-1", "broken json", latency_s=3.0),
    ]

    metrics = score_predictions([en_item, nl_item], preds, model_name="test-model")
    assert set(metrics.by_language.keys()) == {"en", "nl"}
    assert metrics.by_language["en"]["n_items"] == pytest.approx(1.0)
    assert metrics.by_language["en"]["json_parse_rate"] == pytest.approx(1.0)
    assert metrics.by_language["en"]["field_f1"] == pytest.approx(1.0)
    assert metrics.by_language["en"]["quote_grounding_rate"] == pytest.approx(1.0)
    assert metrics.by_language["nl"]["n_items"] == pytest.approx(1.0)
    assert metrics.by_language["nl"]["json_parse_rate"] == pytest.approx(0.0)
    assert metrics.by_language["nl"]["field_f1"] == pytest.approx(0.0)
    assert metrics.by_language["nl"]["quote_grounding_rate"] == pytest.approx(0.0)

    assert set(metrics.by_doc_type.keys()) == {"regulation", "national_statute"}
    assert metrics.by_doc_type["regulation"]["field_f1"] == pytest.approx(1.0)
    assert metrics.by_doc_type["national_statute"]["field_f1"] == pytest.approx(0.0)


def test_empty_items_returns_zeroed_metrics() -> None:
    metrics = score_predictions([], [], model_name="empty-model")
    assert metrics.model_name == "empty-model"
    assert metrics.n_items == 0
    assert metrics.json_parse_rate == 0.0
    assert metrics.schema_valid_rate == 0.0
    assert metrics.field_f1 == 0.0
    assert metrics.by_language == {}
    assert metrics.by_doc_type == {}
    assert metrics.metadata_accuracy == {
        "doc_type": 0.0,
        "language": 0.0,
        "effective_date": 0.0,
        "applicability_status": 0.0,
    }
