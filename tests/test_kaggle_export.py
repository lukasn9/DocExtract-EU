"""Unit tests for Kaggle benchmark and model bundle export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from docextract_eu.benchmark.kaggle_export import export_kaggle_bundles
from docextract_eu.benchmark.manifest import save_benchmark_items
from docextract_eu.schema import (
    BenchmarkItem,
    DocumentChunk,
    DocumentMetadata,
    ExtractionResult,
    Summary,
)


def _item(item_id: str, family_id: str, split: str, text: str) -> BenchmarkItem:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    chunk = DocumentChunk(
        chunk_id=f"c-{item_id}",
        doc_id=f"d-{family_id}",
        doc_family_id=family_id,
        title=f"Title {family_id}",
        doc_type="regulation",
        language="en",
        section_heading="Art. 1",
        text=text,
        char_count=len(text),
        approx_tokens=500,
        sha256=digest,
    )
    gold = ExtractionResult(
        document=DocumentMetadata(
            title=f"Title {family_id}",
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
        split=split,  # type: ignore[arg-type]
        verified_by="lukasn",
        verified_at="2026-12-31T00:00:00+00:00",
    )


def test_export_kaggle_bundles_public_and_private_metadata(tmp_path: Path) -> None:
    pub_path = tmp_path / "public.jsonl"
    priv_path = tmp_path / "private.jsonl"
    save_benchmark_items([_item("pub-001", "fam_pub", "public", "Public text.")], pub_path)
    save_benchmark_items(
        [_item("priv-001", "fam_priv", "private", "Private secret text.")], priv_path
    )

    out = export_kaggle_bundles(
        public_items_path=pub_path,
        private_items_path=priv_path,
        output_root=tmp_path / "kaggle",
        kaggle_username="lukasuser",
        version="v1",
    )

    pub_meta = json.loads(out["public_metadata"].read_text(encoding="utf-8"))
    priv_meta = json.loads(out["private_metadata"].read_text(encoding="utf-8"))
    model_meta = json.loads(out["model_metadata"].read_text(encoding="utf-8"))

    assert pub_meta["isPrivate"] is False
    assert pub_meta["id"] == "lukasuser/docextract-eu-benchmark"
    assert priv_meta["isPrivate"] is True
    assert priv_meta["id"] == "lukasuser/docextract-eu-benchmark-private"
    assert model_meta["ownerSlug"] == "lukasuser"
    assert "Private secret text." not in out["private_hashes"].read_text(encoding="utf-8")
