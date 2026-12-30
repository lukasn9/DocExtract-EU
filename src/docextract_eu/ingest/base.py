"""Shared helpers for document ingestion, normalisation, and JSONL persistence."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from docextract_eu.schema import DocType, Language, SourceDocument

_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")
_MODEL_T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class SourceDescriptor:
    """Metadata describing an upstream regulatory document prior to ingestion."""

    doc_id: str
    doc_family_id: str
    title: str
    source_name: str
    source_url: str
    doc_type: DocType
    language: Language
    published_date: str | None = None


def normalize_whitespace(text: str) -> str:
    """Collapse excessive blank lines and trailing spaces while keeping paragraph breaks."""
    normalised = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines = [line.rstrip(" \t") for line in normalised.split("\n")]
    collapsed = _EXCESS_BLANK_LINES_RE.sub("\n\n", "\n".join(lines))
    return collapsed.strip()


def sha256_text(text: str) -> str:
    """Return the lowercase UTF-8 SHA-256 hex digest for text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def estimate_tokens(text: str) -> int:
    """Estimate token count using a fast character heuristic (roughly four chars per token)."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, round(len(stripped) / 4))


def build_source_document(
    desc: SourceDescriptor,
    raw_text: str,
    retrieved_at: str | None = None,
) -> SourceDocument:
    """Construct a validated SourceDocument with normalised text and content hash."""
    cleaned_text = normalize_whitespace(raw_text)
    timestamp = retrieved_at or datetime.now(UTC).isoformat()
    return SourceDocument(
        doc_id=desc.doc_id,
        doc_family_id=desc.doc_family_id,
        title=desc.title,
        source_name=desc.source_name,
        source_url=desc.source_url,
        doc_type=desc.doc_type,
        language=desc.language,
        published_date=desc.published_date,
        raw_text=cleaned_text,
        sha256=sha256_text(cleaned_text),
        retrieved_at=timestamp,
    )


def save_jsonl(records: Sequence[BaseModel], path: Path) -> None:
    """Write Pydantic model records as UTF-8 JSON Lines, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(f"{record.model_dump_json()}\n")


def load_jsonl(model_cls: type[_MODEL_T], path: Path) -> list[_MODEL_T]:
    """Load and validate Pydantic model records from a UTF-8 JSON Lines file."""
    records: list[_MODEL_T] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            records.append(model_cls.model_validate_json(line))
    return records
