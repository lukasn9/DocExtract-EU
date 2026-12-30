"""Tests for benchmark manifest management and manual review sign-off."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from docextract_eu.benchmark.manifest import (
    build_manifest,
    load_benchmark_items,
    load_manifest,
    save_benchmark_items,
    save_manifest,
)
from docextract_eu.benchmark.review_cli import review_app, sign_off_item
from docextract_eu.ingest.base import sha256_text
from docextract_eu.schema import (
    BenchmarkItem,
    DocumentChunk,
    DocumentMetadata,
    Evidence,
    ExtractedField,
    ExtractionResult,
    Summary,
)

_EN_TEXT = (
    "Article 35 Data protection impact assessment. Where a type of processing is likely to "
    "result in a high risk to the rights and freedoms of natural persons, the controller shall "
    "carry out an assessment of the impact of the envisaged processing operations."
)
_NL_TEXT = (
    "Artikel 35 Gegevensbeschermingseffectbeoordeling. Wanneer een soort verwerking "
    "waarschijnlijk een hoog risico inhoudt voor de rechten en vrijheden van natuurlijke "
    "personen, voert de verwerkingsverantwoordelijke een beoordeling uit."
)
_NEGATIVE_TEXT = "This annex contains only administrative mailing addresses and table of contents."


def _make_item(
    item_id: str,
    doc_id: str,
    doc_family_id: str,
    doc_type: str,
    language: str,
    text: str,
    quote: str,
    article: str | None = "Article 35",
    is_negative_case: bool = False,
) -> BenchmarkItem:
    chunk = DocumentChunk(
        chunk_id=f"{doc_id}-c01",
        doc_id=doc_id,
        doc_family_id=doc_family_id,
        title=f"Title for {doc_id}",
        doc_type=doc_type,
        language=language,
        section_heading="Section 1",
        text=text,
        char_count=len(text),
        approx_tokens=max(1, len(text) // 4),
        sha256=sha256_text(text),
    )
    fields = (
        []
        if is_negative_case
        else [
            ExtractedField(
                field_name="dpia_required_trigger",
                value="high risk processing",
                obligation_type="mandatory",
                status="extracted",
                evidence=Evidence(article=article, quote=quote),
            )
        ]
    )
    gold = ExtractionResult(
        document=DocumentMetadata(
            title=chunk.title,
            doc_type=doc_type,
            language=language,
            applicability_status="in_force",
        ),
        fields=fields,
        summary=Summary(executive_bullets=["Summary bullet."]),
    )
    return BenchmarkItem(
        item_id=item_id,
        chunk=chunk,
        gold=gold,
        is_negative_case=is_negative_case,
    )


def _sample_items() -> list[BenchmarkItem]:
    return [
        _make_item(
            item_id="bm-001",
            doc_id="gdpr-en",
            doc_family_id="fam-gdpr",
            doc_type="regulation",
            language="en",
            text=_EN_TEXT,
            quote="the controller shall carry out an assessment of the impact",
            article="Article 35",
        ),
        _make_item(
            item_id="bm-002",
            doc_id="gdpr-nl",
            doc_family_id="fam-gdpr",
            doc_type="regulation",
            language="nl",
            text=_NL_TEXT,
            quote="voert de verwerkingsverantwoordelijke een beoordeling uit",
            article="Artikel 35",
        ),
        _make_item(
            item_id="bm-003",
            doc_id="ap-guidance-nl",
            doc_family_id="fam-ap",
            doc_type="dpa_guidance",
            language="nl",
            text=_NEGATIVE_TEXT,
            quote="",
            article=None,
            is_negative_case=True,
        ),
    ]


def test_build_manifest_counts_and_stratification() -> None:
    items = _sample_items()
    items[0] = sign_off_item(items[0], reviewer="alice", notes="Checked verbatim.")

    manifest = build_manifest(items, version="v2")

    assert manifest.version == "v2"
    assert datetime.fromisoformat(manifest.created_at).tzinfo is not None
    assert manifest.item_count == 3
    assert manifest.by_language == {"en": 1, "nl": 2}
    assert manifest.by_doc_type == {"dpa_guidance": 1, "regulation": 2}
    assert manifest.negative_case_count == 1
    assert len(manifest.entries) == 3

    first = manifest.entries[0]
    assert first.item_id == "bm-001"
    assert first.doc_id == "gdpr-en"
    assert first.doc_family_id == "fam-gdpr"
    assert first.doc_type == "regulation"
    assert first.language == "en"
    assert first.sha256 == items[0].chunk.sha256
    assert first.is_negative_case is False
    assert first.verified_by == "alice"
    assert first.verified_at == items[0].verified_at

    assert manifest.entries[2].is_negative_case is True
    assert manifest.entries[2].verified_by is None


def test_benchmark_items_and_manifest_round_trip(tmp_path: Path) -> None:
    items = _sample_items()
    items_path = tmp_path / "nested" / "items.jsonl"
    manifest_path = tmp_path / "nested" / "manifest.json"

    save_benchmark_items(items, items_path)
    loaded_items = load_benchmark_items(items_path)
    assert loaded_items == items

    manifest = build_manifest(items, version="v1")
    save_manifest(manifest, manifest_path)
    loaded_manifest = load_manifest(manifest_path)
    assert loaded_manifest == manifest


def test_build_manifest_empty() -> None:
    manifest = build_manifest([])
    assert manifest.version == "v1"
    assert manifest.item_count == 0
    assert manifest.by_language == {}
    assert manifest.by_doc_type == {}
    assert manifest.negative_case_count == 0
    assert manifest.entries == []


def test_sign_off_item_approves_valid_item() -> None:
    item = _sample_items()[0]
    signed = sign_off_item(item, reviewer="  bob  ", notes="Verified quote.")

    assert signed.verified_by == "bob"
    assert signed.verified_at is not None
    assert datetime.fromisoformat(signed.verified_at).tzinfo is not None
    assert signed.notes == "Verified quote."
    assert item.verified_by is None
    assert item.verified_at is None


def test_sign_off_item_rejects_fabricated_quote() -> None:
    item = _make_item(
        item_id="bm-bad",
        doc_id="gdpr-en",
        doc_family_id="fam-gdpr",
        doc_type="regulation",
        language="en",
        text=_EN_TEXT,
        quote="This sentence does not appear anywhere in the regulatory source text.",
        article="Article 35",
    )

    with pytest.raises(ValueError, match="Verification failed for bm-bad"):
        sign_off_item(item, reviewer="alice")


def test_sign_off_item_rejects_empty_reviewer_and_language_mismatch() -> None:
    item = _sample_items()[0]
    with pytest.raises(ValueError, match="Reviewer name must not be empty"):
        sign_off_item(item, reviewer="   ")

    mismatched_gold = item.gold.model_copy(
        update={"document": item.gold.document.model_copy(update={"language": "nl"})}
    )
    mismatched_item = item.model_copy(update={"gold": mismatched_gold})
    with pytest.raises(ValueError, match="language mismatch"):
        sign_off_item(mismatched_item, reviewer="alice")


def test_review_cli_summary_and_interactive_review(tmp_path: Path) -> None:
    items = _sample_items()
    items_path = tmp_path / "items.jsonl"
    output_path = tmp_path / "reviewed.jsonl"
    save_benchmark_items(items, items_path)

    runner = CliRunner()
    summary_result = runner.invoke(review_app, ["summary", str(items_path)])
    assert summary_result.exit_code == 0
    assert "Verification Status" in summary_result.output
    assert "dpa_guidance" in summary_result.output
    assert "regulation" in summary_result.output

    review_result = runner.invoke(
        review_app,
        ["review", str(items_path), "--reviewer", "carol", "--output", str(output_path)],
        input="a\nLooks accurate.\ns\nq\n",
    )
    assert review_result.exit_code == 0
    assert "Approved bm-001" in review_result.output

    reviewed = load_benchmark_items(output_path)
    assert reviewed[0].verified_by == "carol"
    assert reviewed[0].notes == "Looks accurate."
    assert reviewed[1].verified_by is None
    assert reviewed[2].verified_by is None
