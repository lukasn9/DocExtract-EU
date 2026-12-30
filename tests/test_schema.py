import pytest
from pydantic import ValidationError

from docextract_eu.prompts import PROMPT_VERSION, build_messages, build_system_prompt
from docextract_eu.schema import (
    DocumentChunk,
    DocumentMetadata,
    ExtractionResult,
)
from docextract_eu.taxonomy import FIELD_TAXONOMY, is_valid_field_name, render_taxonomy_prompt

EXAMPLE_PAYLOAD = {
    "document": {
        "title": "EDPB Guidelines ... (example)",
        "doc_type": "edpb_guideline",
        "language": "en",
        "effective_date": None,
        "applicability_status": "draft_or_consultation",
    },
    "fields": [
        {
            "field_name": "dpia_required_trigger",
            "value": "Large-scale systematic monitoring of public areas",
            "obligation_type": "conditional",
            "status": "extracted",
            "evidence": {
                "article": "Art. 35(3)(c)",
                "recital": "Recital 91",
                "quote": (
                    "...systematic monitoring of a publicly accessible area on a large scale..."
                ),
            },
            "needs_human_review": False,
        }
    ],
    "summary": {
        "executive_bullets": [
            "Clarifies DPIA thresholds for public-area monitoring; "
            "no standalone effective date is set in this text."
        ],
        "open_questions": [
            "Confirm Member State list of Art. 35(4) operations before updating internal SOPs."
        ],
    },
}


def test_example_payload_validates() -> None:
    result = ExtractionResult.model_validate(EXAMPLE_PAYLOAD)
    assert result.document.doc_type == "edpb_guideline"
    assert result.document.effective_date is None
    assert result.fields[0].field_name == "dpia_required_trigger"
    assert result.fields[0].evidence.article == "Art. 35(3)(c)"
    assert is_valid_field_name(result.fields[0].field_name)


def test_invalid_enum_rejected() -> None:
    payload = {
        "title": "Test",
        "doc_type": "unknown_type",
        "language": "en",
        "effective_date": None,
        "applicability_status": "in_force",
    }
    with pytest.raises(ValidationError):
        DocumentMetadata.model_validate(payload)


def test_effective_date_validation() -> None:
    meta = DocumentMetadata(
        title="AI Act",
        doc_type="regulation",
        language="en",
        effective_date="2024-08-01",
        applicability_status="in_force",
    )
    assert meta.effective_date == "2024-08-01"

    with pytest.raises(ValidationError):
        DocumentMetadata(
            title="AI Act",
            doc_type="regulation",
            language="en",
            effective_date="01/08/2024",
            applicability_status="in_force",
        )


def test_taxonomy_and_prompts() -> None:
    assert len(FIELD_TAXONOMY) >= 25
    assert "dpia_required_trigger" in render_taxonomy_prompt()
    assert PROMPT_VERSION == "v1"
    system_prompt = build_system_prompt()
    assert "Match the source language" in system_prompt
    chunk = DocumentChunk(
        chunk_id="c1",
        doc_id="d1",
        doc_family_id="fam1",
        title="UAVG",
        doc_type="national_statute",
        language="nl",
        section_heading="Artikel 1",
        text="Artikel 1. Begripsbepalingen.",
        char_count=30,
        approx_tokens=8,
        sha256="a" * 64,
    )
    messages = build_messages(chunk)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "Language: nl" in messages[1]["content"]
