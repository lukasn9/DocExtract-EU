"""Pydantic v2 contracts for DocExtract-EU extraction and pipeline records."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DocType = Literal[
    "regulation",
    "directive",
    "edpb_guideline",
    "edpb_opinion",
    "edpb_binding_decision",
    "dpa_guidance",
    "dpa_enforcement_decision",
    "national_statute",
    "ai_office_guidance",
    "other",
]

Language = Literal["en", "nl"]

Difficulty = Literal["easy", "medium", "hard"]

LengthBucket = Literal["short", "medium", "long"]

BenchmarkSplit = Literal["public", "private"]

ApplicabilityStatus = Literal[
    "in_force",
    "adopted_not_yet_applicable",
    "draft_or_consultation",
    "superseded",
    "guidance_non_binding",
    "unknown",
]

ObligationType = Literal[
    "mandatory",
    "prohibited",
    "conditional",
    "exemption",
    "recommendation",
    "definition",
    "procedural",
    "unknown",
]

ExtractionStatus = Literal[
    "extracted",
    "not_specified",
    "ambiguous",
    "not_applicable",
]


class DocumentMetadata(BaseModel):
    """Metadata describing the source regulatory document."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    doc_type: DocType
    language: Language
    effective_date: str | None = Field(
        default=None,
        description="ISO date (YYYY-MM-DD) when stated, otherwise null.",
    )
    applicability_status: ApplicabilityStatus

    @field_validator("effective_date")
    @classmethod
    def validate_effective_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        parts = cleaned.split("-")
        if len(parts) != 3 or not all(p.isdigit() for p in parts):
            raise ValueError("effective_date must be YYYY-MM-DD or null")
        year, month, day = (int(p) for p in parts)
        if not (1950 <= year <= 2100 and 1 <= month <= 12 and 1 <= day <= 31):
            raise ValueError("effective_date is out of valid calendar range")
        return f"{year:04d}-{month:02d}-{day:02d}"


class Evidence(BaseModel):
    """Verbatim source grounding for an extracted regulatory field."""

    model_config = ConfigDict(extra="forbid")

    article: str | None = None
    recital: str | None = None
    quote: str = Field(min_length=1)


class ExtractedField(BaseModel):
    """Single structured compliance requirement or rule extracted from a document."""

    model_config = ConfigDict(extra="forbid")

    field_name: str = Field(min_length=1)
    value: str | None = None
    obligation_type: ObligationType
    status: ExtractionStatus
    evidence: Evidence
    needs_human_review: bool = False


class Summary(BaseModel):
    """Concise executive summary and compliance follow-ups."""

    model_config = ConfigDict(extra="forbid")

    executive_bullets: list[str] = Field(min_length=1, max_length=5)
    open_questions: list[str] = Field(default_factory=list, max_length=5)


class ExtractionResult(BaseModel):
    """Top-level structured output produced by DocExtract-EU models."""

    model_config = ConfigDict(extra="forbid")

    document: DocumentMetadata
    fields: list[ExtractedField] = Field(default_factory=list)
    summary: Summary


class SourceDocument(BaseModel):
    """Ingested full regulatory document before section chunking."""

    doc_id: str = Field(min_length=1)
    doc_family_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    source_name: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    doc_type: DocType
    language: Language
    published_date: str | None = None
    raw_text: str = Field(min_length=1)
    sha256: str = Field(min_length=64, max_length=64)
    retrieved_at: str = Field(min_length=1)


class DocumentChunk(BaseModel):
    """Self-contained section or article group ready for extraction."""

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    doc_family_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    doc_type: DocType
    language: Language
    section_heading: str = Field(default="")
    text: str = Field(min_length=1)
    char_count: int = Field(ge=0)
    approx_tokens: int = Field(ge=0)
    sha256: str = Field(min_length=64, max_length=64)


class BenchmarkItem(BaseModel):
    """Manually verified held-out benchmark entry."""

    item_id: str = Field(min_length=1)
    chunk: DocumentChunk
    gold: ExtractionResult
    verified_by: str | None = None
    verified_at: str | None = None
    notes: str = ""
    is_negative_case: bool = False
    split: BenchmarkSplit = "public"
    difficulty: Difficulty = "medium"
    length_bucket: LengthBucket = "medium"
    tags: list[str] = Field(default_factory=list)
