"""Unit tests for benchmark curation, disjointness, difficulty inference, and freezing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from docextract_eu.benchmark.curate import (
    build_benchmark_items,
    classify_length_bucket,
    curate_benchmark_chunks,
    freeze_benchmark,
    infer_initial_difficulty,
)
from docextract_eu.schema import (
    DocumentChunk,
    DocumentMetadata,
    Evidence,
    ExtractedField,
    ExtractionResult,
    Summary,
)


def _chunk(
    chunk_id: str,
    family_id: str,
    lang: str = "en",
    doc_type: str = "regulation",
    approx_tokens: int = 1200,
    text: str | None = None,
) -> DocumentChunk:
    body = (
        text
        or f"Unique content for {chunk_id} in family {family_id} ({lang}) Article {chunk_id}."
    )
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_id=f"doc_{family_id}_{lang}",
        doc_family_id=family_id,
        title=f"Title {family_id}",
        doc_type=doc_type,  # type: ignore[arg-type]
        language=lang,  # type: ignore[arg-type]
        section_heading="Article 1",
        text=body,
        char_count=len(body),
        approx_tokens=approx_tokens,
        sha256=digest,
    )


def _result(
    status: str = "in_force",
    n_fields: int = 1,
    obligation_type: str = "mandatory",
    field_status: str = "extracted",
) -> ExtractionResult:
    fields = [
        ExtractedField(
            field_name=f"field_{idx}",
            value="Required action",
            obligation_type=obligation_type,  # type: ignore[arg-type]
            status=field_status,  # type: ignore[arg-type]
            evidence=Evidence(article="Art. 1", quote="Article 1"),
            needs_human_review=(status == "draft_or_consultation"),
        )
        for idx in range(n_fields)
    ]
    return ExtractionResult(
        document=DocumentMetadata(
            title="Test Doc",
            doc_type="regulation",
            language="en",
            effective_date=None,
            applicability_status=status,  # type: ignore[arg-type]
        ),
        fields=fields,
        summary=Summary(executive_bullets=["Summary bullet."]),
    )


def test_classify_length_bucket() -> None:
    assert classify_length_bucket(400) == "short"
    assert classify_length_bucket(1499) == "short"
    assert classify_length_bucket(1500) == "medium"
    assert classify_length_bucket(4499) == "medium"
    assert classify_length_bucket(4500) == "long"
    assert classify_length_bucket(10000) == "long"


def test_infer_initial_difficulty() -> None:
    short_chunk = _chunk("c1", "f1", approx_tokens=1000)
    long_chunk = _chunk("c2", "f2", approx_tokens=5000)

    assert infer_initial_difficulty(short_chunk, _result(status="draft_or_consultation")) == "hard"
    assert infer_initial_difficulty(short_chunk, _result(n_fields=0)) == "hard"
    assert infer_initial_difficulty(long_chunk, _result(n_fields=2)) == "hard"
    assert infer_initial_difficulty(short_chunk, _result(field_status="ambiguous")) == "hard"
    assert (
        infer_initial_difficulty(short_chunk, _result(n_fields=2, obligation_type="mandatory"))
        == "easy"
    )
    assert (
        infer_initial_difficulty(short_chunk, _result(n_fields=2, obligation_type="conditional"))
        == "medium"
    )


def test_curate_benchmark_chunks_disjoint_and_filters_leaks() -> None:
    train = [_chunk("t1", "train_fam", text="alpha beta gamma delta epsilon zeta eta theta iota")]
    val = [_chunk("v1", "val_fam", text="kappa lambda mu nu xi omicron pi rho sigma")]

    pool = [
        _chunk("too_short", "f_short", approx_tokens=200),
        _chunk("too_long", "f_long", approx_tokens=12000),
        _chunk("fam_leak", "train_fam", approx_tokens=1200),
        _chunk(
            "ngram_leak",
            "f_other",
            approx_tokens=1200,
            text="alpha beta gamma delta epsilon zeta eta theta iota extra",
        ),
        _chunk("p1", "fam_a", lang="en", approx_tokens=1000),
        _chunk("p2", "fam_a", lang="nl", approx_tokens=2000),
        _chunk("p3", "fam_b", lang="en", approx_tokens=5000),
        _chunk("p4", "fam_b", lang="nl", approx_tokens=1200),
        _chunk("p5", "fam_c", lang="en", approx_tokens=3000),
        _chunk("p6", "fam_d", lang="nl", approx_tokens=6000),
    ]

    pub, priv, summary = curate_benchmark_chunks(
        pool_chunks=pool,
        train_chunks=train,
        val_chunks=val,
        public_size=2,
        private_size=2,
        seed=42,
    )

    assert len(pub) == 2
    assert len(priv) == 2
    assert summary["dropped_length"] == 2
    assert summary["dropped_identity_leak"] == 1
    assert summary["dropped_ngram_leak"] == 1

    pub_fams = {c.doc_family_id for c in pub}
    priv_fams = {c.doc_family_id for c in priv}
    assert pub_fams.isdisjoint(priv_fams)
    assert pub_fams.isdisjoint({"train_fam", "val_fam"})
    assert priv_fams.isdisjoint({"train_fam", "val_fam"})


def test_freeze_benchmark_and_private_hash_commitment(tmp_path: Path) -> None:
    pub_pairs = [(_chunk("p1", "fam_pub", lang="en", approx_tokens=1000), _result())]
    priv_pairs = [
        (
            _chunk(
                "r1",
                "fam_priv",
                lang="nl",
                approx_tokens=5200,
                text="SECRET PRIVATE LEGAL TEXT",
            ),
            _result(n_fields=0),
        )
    ]
    pub_items = [
        item.model_copy(
            update={"verified_by": "lukasn", "verified_at": "2026-12-31T00:00:00+00:00"}
        )
        for item in build_benchmark_items(pub_pairs, split="public", id_prefix="pub")
    ]
    priv_items = [
        item.model_copy(
            update={"verified_by": "lukasn", "verified_at": "2026-12-31T00:00:00+00:00"}
        )
        for item in build_benchmark_items(priv_pairs, split="private", id_prefix="priv")
    ]

    public_dir = tmp_path / "public"
    private_dir = tmp_path / "private"
    written = freeze_benchmark(
        public_items=pub_items,
        private_items=priv_items,
        public_dir=public_dir,
        private_dir=private_dir,
        version="v1",
        require_verified=True,
    )

    assert written["public_jsonl"].is_file()
    assert written["private_jsonl"].is_file()
    hashes_text = written["private_hashes"].read_text(encoding="utf-8")
    assert "SECRET PRIVATE LEGAL TEXT" not in hashes_text
    hashes_data = json.loads(hashes_text)
    assert hashes_data["item_count"] == 1
    assert hashes_data["entries"][0]["item_id"] == "priv-001"
    assert hashes_data["entries"][0]["sha256"] == priv_items[0].chunk.sha256


def test_freeze_benchmark_rejects_unverified(tmp_path: Path) -> None:
    pub_items = build_benchmark_items(
        [(_chunk("p1", "fam_pub"), _result())], split="public", id_prefix="pub"
    )
    priv_items = build_benchmark_items(
        [(_chunk("r1", "fam_priv"), _result())], split="private", id_prefix="priv"
    )
    with pytest.raises(ValueError, match="unverified"):
        freeze_benchmark(pub_items, priv_items, tmp_path / "pub", tmp_path / "priv")
