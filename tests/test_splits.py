"""Tests for document-family dataset splitting and leakage verification."""

from __future__ import annotations

import hashlib
from collections import Counter

import pytest

from docextract_eu.dataset.splits import (
    LeakageReport,
    SplitAssignment,
    assign_splits,
    cap_chunks_per_document,
    verify_no_leakage,
)
from docextract_eu.schema import DocType, DocumentChunk, Language


def _make_chunk(
    chunk_id: str,
    doc_id: str,
    doc_family_id: str,
    doc_type: DocType = "regulation",
    language: Language = "en",
    text: str | None = None,
) -> DocumentChunk:
    body = text or (
        f"Unique regulatory clause for {chunk_id} within document {doc_id} "
        f"and family {doc_family_id} under {doc_type} provisions in {language}."
    )
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_family_id=doc_family_id,
        title=f"Title for {doc_id}",
        doc_type=doc_type,
        language=language,
        section_heading="Article 1",
        text=body,
        char_count=len(body),
        approx_tokens=max(1, len(body.split())),
        sha256=digest,
    )


def _build_bilingual_corpus(
    families_per_type: int = 10,
    doc_types: tuple[DocType, ...] = ("regulation", "directive"),
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for doc_type in doc_types:
        for idx in range(families_per_type):
            family_id = f"{doc_type}_fam_{idx:02d}"
            chunks.append(
                _make_chunk(
                    chunk_id=f"{family_id}_en_c1",
                    doc_id=f"{family_id}_en",
                    doc_family_id=family_id,
                    doc_type=doc_type,
                    language="en",
                )
            )
            chunks.append(
                _make_chunk(
                    chunk_id=f"{family_id}_nl_c1",
                    doc_id=f"{family_id}_nl",
                    doc_family_id=family_id,
                    doc_type=doc_type,
                    language="nl",
                )
            )
    return chunks


def test_bilingual_variants_share_split() -> None:
    chunks = _build_bilingual_corpus(families_per_type=10)
    assignment = assign_splits(chunks, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)

    assert isinstance(assignment, SplitAssignment)
    assert len(assignment.train) + len(assignment.val) + len(assignment.benchmark) == len(chunks)
    assert len(assignment.family_to_split) == 20

    split_by_chunk = {
        chunk.chunk_id: split_name
        for split_name, items in (
            ("train", assignment.train),
            ("val", assignment.val),
            ("benchmark", assignment.benchmark),
        )
        for chunk in items
    }

    for family_id, expected_split in assignment.family_to_split.items():
        en_id = f"{family_id}_en_c1"
        nl_id = f"{family_id}_nl_c1"
        assert split_by_chunk[en_id] == expected_split
        assert split_by_chunk[nl_id] == expected_split


def test_assign_splits_is_deterministic_for_identical_seed() -> None:
    chunks = _build_bilingual_corpus(families_per_type=8)
    first = assign_splits(chunks, seed=123)
    second = assign_splits(chunks, seed=123)
    reversed_order = assign_splits(list(reversed(chunks)), seed=123)

    assert first.family_to_split == second.family_to_split
    assert first.family_to_split == reversed_order.family_to_split
    assert [c.chunk_id for c in first.train] == [c.chunk_id for c in second.train]
    assert [c.chunk_id for c in first.val] == [c.chunk_id for c in second.val]
    assert [c.chunk_id for c in first.benchmark] == [c.chunk_id for c in second.benchmark]


def test_assign_splits_stratifies_by_dominant_doc_type() -> None:
    chunks = _build_bilingual_corpus(
        families_per_type=10,
        doc_types=("regulation", "dpa_guidance"),
    )
    assignment = assign_splits(chunks, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=7)

    assert len({c.doc_family_id for c in assignment.train}) == 14
    assert len({c.doc_family_id for c in assignment.val}) == 3
    assert len({c.doc_family_id for c in assignment.benchmark}) == 3

    for split_items in (assignment.train, assignment.val, assignment.benchmark):
        family_types = Counter(
            chunk.doc_type
            for chunk in split_items
            if chunk.language == "en"
        )
        assert family_types["regulation"] >= 1
        assert family_types["dpa_guidance"] >= 1


def test_assign_splits_uses_dominant_doc_type_per_family() -> None:
    chunks = [
        _make_chunk("f1_c1", "f1_en", "fam_1", doc_type="regulation"),
        _make_chunk("f1_c2", "f1_en", "fam_1", doc_type="regulation"),
        _make_chunk("f1_c3", "f1_en", "fam_1", doc_type="other"),
        _make_chunk("f2_c1", "f2_en", "fam_2", doc_type="directive"),
        _make_chunk("f3_c1", "f3_en", "fam_3", doc_type="directive"),
    ]
    assignment = assign_splits(chunks, train_ratio=0.34, val_ratio=0.33, test_ratio=0.33, seed=1)

    fam1_splits = {
        name
        for name, items in (
            ("train", assignment.train),
            ("val", assignment.val),
            ("benchmark", assignment.benchmark),
        )
        for chunk in items
        if chunk.doc_family_id == "fam_1"
    }
    assert fam1_splits == {assignment.family_to_split["fam_1"]}
    assert len(assignment.train) + len(assignment.val) + len(assignment.benchmark) == 5


@pytest.mark.parametrize("family_count", [0, 1, 2, 3])
def test_assign_splits_handles_small_family_counts(family_count: int) -> None:
    chunks = [
        _make_chunk(f"c_{idx}", f"d_{idx}", f"fam_{idx}", doc_type="regulation")
        for idx in range(family_count)
    ]
    assignment = assign_splits(chunks, seed=42)

    assert len(assignment.train) + len(assignment.val) + len(assignment.benchmark) == family_count
    assert len(assignment.family_to_split) == family_count


def test_assign_splits_validates_ratios() -> None:
    chunks = [_make_chunk("c1", "d1", "fam_1")]

    with pytest.raises(ValueError, match="sum to 1.0"):
        assign_splits(chunks, train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)

    with pytest.raises(ValueError, match="non-negative"):
        assign_splits(chunks, train_ratio=1.1, val_ratio=-0.1, test_ratio=0.0)


def test_verify_no_leakage_passes_on_disjoint_splits() -> None:
    chunks = _build_bilingual_corpus(families_per_type=10)
    assignment = assign_splits(chunks, seed=42)

    report = verify_no_leakage(assignment.train, assignment.benchmark)

    assert isinstance(report, LeakageReport)
    assert report.passed is True
    assert report.shared_family_ids == []
    assert report.shared_doc_ids == []
    assert report.shared_sha256 == []
    assert report.flagged_pairs == []
    assert report.max_jaccard <= 0.15


def test_verify_no_leakage_catches_family_doc_and_hash_leakage() -> None:
    train = [
        _make_chunk(
            "tr_1",
            "doc_shared",
            "fam_shared",
            text=(
                "The controller shall implement appropriate technical and organisational "
                "measures to ensure a level of security appropriate to the risk."
            ),
        ),
    ]
    benchmark = [
        _make_chunk(
            "bm_1",
            "doc_shared",
            "fam_shared",
            text=(
                "The controller shall implement appropriate technical and organisational "
                "measures to ensure a level of security appropriate to the risk."
            ),
        ),
    ]

    report = verify_no_leakage(train, benchmark)

    assert report.passed is False
    assert report.shared_family_ids == ["fam_shared"]
    assert report.shared_doc_ids == ["doc_shared"]
    assert report.shared_sha256 == [train[0].sha256]
    assert report.max_jaccard == 1.0
    assert report.flagged_pairs == [("tr_1", "bm_1", 1.0)]


def test_verify_no_leakage_catches_near_duplicate_overlap() -> None:
    shared_clause = (
        "Controllers must notify the competent supervisory authority without undue delay "
        "and where feasible not later than seventy two hours after becoming aware "
        "of a personal data breach affecting data subjects."
    )
    train = [
        _make_chunk(
            "tr_near",
            "doc_train",
            "fam_train",
            text=f"{shared_clause} Documentation must be retained internally.",
        ),
    ]
    benchmark = [
        _make_chunk(
            "bm_near",
            "doc_bench",
            "fam_bench",
            text=f"{shared_clause} Records must remain available upon request.",
        ),
    ]

    report = verify_no_leakage(train, benchmark, ngram_size=8, max_jaccard=0.15)

    assert report.passed is False
    assert report.shared_family_ids == []
    assert report.shared_doc_ids == []
    assert report.shared_sha256 == []
    assert report.max_jaccard > 0.15
    assert len(report.flagged_pairs) == 1
    assert report.flagged_pairs[0][0] == "tr_near"
    assert report.flagged_pairs[0][1] == "bm_near"
    assert report.flagged_pairs[0][2] == report.max_jaccard


def test_verify_no_leakage_empty_and_validation() -> None:
    empty_report = verify_no_leakage([], [])
    assert empty_report.passed is True
    assert empty_report.max_jaccard == 0.0

    chunk = _make_chunk("c1", "d1", "fam_1")
    with pytest.raises(ValueError, match="ngram_size"):
        verify_no_leakage([chunk], [chunk], ngram_size=0)

    with pytest.raises(ValueError, match="max_jaccard"):
        verify_no_leakage([chunk], [chunk], max_jaccard=1.5)


def test_cap_chunks_per_document_samples_evenly_and_preserves_ends() -> None:
    chunks = [_make_chunk(f"c{i:02d}", "doc_big", "fam_big") for i in range(100)]
    small = [_make_chunk(f"s{i:02d}", "doc_small", "fam_small") for i in range(5)]

    capped = cap_chunks_per_document(chunks + small, max_per_doc=10)
    big_ids = [c.chunk_id for c in capped if c.doc_id == "doc_big"]
    small_ids = [c.chunk_id for c in capped if c.doc_id == "doc_small"]

    assert len(big_ids) == 10
    assert big_ids[0] == "c00"
    assert big_ids[-1] == "c99"
    assert small_ids == [f"s{i:02d}" for i in range(5)]

    assert len(cap_chunks_per_document(chunks, max_per_doc=0)) == 100
