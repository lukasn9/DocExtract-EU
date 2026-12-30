"""Benchmark manifest generation and JSON/JSONL persistence helpers."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from docextract_eu.ingest.base import load_jsonl, save_jsonl
from docextract_eu.schema import BenchmarkItem, DocType, Language


class ManifestEntry(BaseModel):
    """Compact provenance and verification record for a single benchmark item."""

    item_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    doc_family_id: str = Field(min_length=1)
    doc_type: DocType
    language: Language
    sha256: str = Field(min_length=64, max_length=64)
    is_negative_case: bool = False
    verified_by: str | None = None
    verified_at: str | None = None


class BenchmarkManifest(BaseModel):
    """Versioned manifest summarising the composition of a held-out benchmark."""

    version: str = Field(min_length=1)
    created_at: str = Field(min_length=1)
    item_count: int = Field(ge=0)
    by_language: dict[str, int] = Field(default_factory=dict)
    by_doc_type: dict[str, int] = Field(default_factory=dict)
    negative_case_count: int = Field(ge=0)
    entries: list[ManifestEntry] = Field(default_factory=list)


def build_manifest(items: list[BenchmarkItem], version: str = "v1") -> BenchmarkManifest:
    """Build a stratified BenchmarkManifest from a list of benchmark items."""
    by_language = dict(sorted(Counter(item.chunk.language for item in items).items()))
    by_doc_type = dict(sorted(Counter(item.chunk.doc_type for item in items).items()))
    negative_case_count = sum(1 for item in items if item.is_negative_case)

    entries = [
        ManifestEntry(
            item_id=item.item_id,
            doc_id=item.chunk.doc_id,
            doc_family_id=item.chunk.doc_family_id,
            doc_type=item.chunk.doc_type,
            language=item.chunk.language,
            sha256=item.chunk.sha256,
            is_negative_case=item.is_negative_case,
            verified_by=item.verified_by,
            verified_at=item.verified_at,
        )
        for item in items
    ]

    return BenchmarkManifest(
        version=version,
        created_at=datetime.now(UTC).isoformat(),
        item_count=len(entries),
        by_language=by_language,
        by_doc_type=by_doc_type,
        negative_case_count=negative_case_count,
        entries=entries,
    )


def save_benchmark_items(items: list[BenchmarkItem], path: Path) -> None:
    """Write benchmark items as UTF-8 JSON Lines."""
    save_jsonl(items, path)


def load_benchmark_items(path: Path) -> list[BenchmarkItem]:
    """Load and validate benchmark items from a UTF-8 JSON Lines file."""
    return load_jsonl(BenchmarkItem, path)


def save_manifest(manifest: BenchmarkManifest, path: Path) -> None:
    """Write a BenchmarkManifest as formatted UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{manifest.model_dump_json(indent=2)}\n", encoding="utf-8")


def load_manifest(path: Path) -> BenchmarkManifest:
    """Load and validate a BenchmarkManifest from a UTF-8 JSON file."""
    return BenchmarkManifest.model_validate_json(path.read_text(encoding="utf-8"))
