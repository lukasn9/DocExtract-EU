"""Document-family dataset splitting and cross-split leakage verification."""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from typing import Literal

from pydantic import BaseModel, Field

from docextract_eu.schema import DocumentChunk

SplitName = Literal["train", "val", "benchmark"]
SPLIT_NAMES: tuple[SplitName, SplitName, SplitName] = ("train", "val", "benchmark")
_WORD_RE = re.compile(r"\w+")


class SplitAssignment(BaseModel):
    """Result of grouping and assigning document chunks into dataset splits."""

    train: list[DocumentChunk] = Field(default_factory=list)
    val: list[DocumentChunk] = Field(default_factory=list)
    benchmark: list[DocumentChunk] = Field(default_factory=list)
    family_to_split: dict[str, str] = Field(default_factory=dict)


class LeakageReport(BaseModel):
    """Findings from checking overlap between training and benchmark chunks."""

    passed: bool
    shared_family_ids: list[str]
    shared_doc_ids: list[str]
    shared_sha256: list[str]
    max_jaccard: float
    flagged_pairs: list[tuple[str, str, float]]


def _compute_split_targets(
    total: int,
    ratios: tuple[float, float, float],
) -> dict[SplitName, int]:
    """Allocate integer split counts summing to total using largest remainders."""
    exacts = [total * ratio for ratio in ratios]
    floors = [math.floor(value) for value in exacts]
    remaining = total - sum(floors)
    order = sorted(
        range(len(SPLIT_NAMES)),
        key=lambda idx: (-(exacts[idx] - floors[idx]), idx),
    )
    for idx in order[:remaining]:
        floors[idx] += 1
    return dict(zip(SPLIT_NAMES, floors, strict=True))


def _dominant_doc_type(chunks: list[DocumentChunk]) -> str:
    """Return the most frequent doc_type in a family, breaking ties alphabetically."""
    counts = Counter(chunk.doc_type for chunk in chunks)
    return min(counts.items(), key=lambda item: (-item[1], item[0]))[0]


def _word_ngrams(text: str, ngram_size: int) -> set[tuple[str, ...]]:
    """Extract lowercase word n-grams from text."""
    tokens = _WORD_RE.findall(text.lower())
    if len(tokens) < ngram_size:
        return set()
    return {tuple(tokens[idx : idx + ngram_size]) for idx in range(len(tokens) - ngram_size + 1)}


def _jaccard_similarity(left: set[tuple[str, ...]], right: set[tuple[str, ...]]) -> float:
    """Compute Jaccard similarity between two n-gram sets."""
    if not left or not right:
        return 0.0
    union_size = len(left | right)
    if union_size == 0:
        return 0.0
    return len(left & right) / union_size


def cap_chunks_per_document(
    chunks: list[DocumentChunk],
    max_per_doc: int = 40,
) -> list[DocumentChunk]:
    """Limit chunks per doc_id using evenly spaced positional sampling.

    Always retains the first and last chunk when downsampling so recitals,
    core articles, penalties, and annexes remain represented.
    """
    if max_per_doc <= 0 or not chunks:
        return list(chunks)

    by_doc: dict[str, list[DocumentChunk]] = defaultdict(list)
    doc_order: list[str] = []
    for chunk in chunks:
        if chunk.doc_id not in by_doc:
            doc_order.append(chunk.doc_id)
        by_doc[chunk.doc_id].append(chunk)

    selected: list[DocumentChunk] = []
    for doc_id in doc_order:
        doc_chunks = by_doc[doc_id]
        count = len(doc_chunks)
        if count <= max_per_doc:
            selected.extend(doc_chunks)
        elif max_per_doc == 1:
            selected.append(doc_chunks[0])
        else:
            indices = [
                round(step * (count - 1) / (max_per_doc - 1))
                for step in range(max_per_doc)
            ]
            for idx in indices:
                selected.append(doc_chunks[idx])
    return selected


def assign_splits(
    chunks: list[DocumentChunk],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> SplitAssignment:
    """Assign chunks to train, val, and benchmark splits grouped by doc_family_id.

    Families are stratified by dominant doc_type and shuffled deterministically
    using the supplied seed so bilingual variants always share a split.
    """
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(ratio < 0.0 for ratio in ratios):
        raise ValueError("Split ratios must be non-negative")
    if not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {sum(ratios):.6f}")

    if not chunks:
        return SplitAssignment()

    by_family: dict[str, list[DocumentChunk]] = defaultdict(list)
    for chunk in chunks:
        by_family[chunk.doc_family_id].append(chunk)

    strata: dict[str, list[str]] = defaultdict(list)
    for family_id, family_chunks in by_family.items():
        strata[_dominant_doc_type(family_chunks)].append(family_id)

    rng = random.Random(seed)
    targets = _compute_split_targets(len(by_family), ratios)
    remaining_cap = dict(targets)
    family_to_split: dict[str, str] = {}
    leftovers: list[tuple[str, dict[SplitName, float]]] = []

    for doc_type in sorted(strata):
        families = sorted(strata[doc_type])
        rng.shuffle(families)
        family_count = len(families)
        cursor = 0
        for split_name, ratio in zip(SPLIT_NAMES, ratios, strict=True):
            count = min(math.floor(family_count * ratio), remaining_cap[split_name])
            for family_id in families[cursor : cursor + count]:
                family_to_split[family_id] = split_name
            cursor += count
            remaining_cap[split_name] -= count
        remainders: dict[SplitName, float] = {
            split_name: (family_count * ratio) - math.floor(family_count * ratio)
            for split_name, ratio in zip(SPLIT_NAMES, ratios, strict=True)
        }
        for family_id in families[cursor:]:
            leftovers.append((family_id, remainders))

    rng.shuffle(leftovers)
    for split_name in SPLIT_NAMES:
        needed = remaining_cap[split_name]
        if needed <= 0:
            continue
        ranked = sorted(
            range(len(leftovers)),
            key=lambda idx: (-leftovers[idx][1][split_name], idx),
        )
        chosen = set(ranked[:needed])
        next_leftovers: list[tuple[str, dict[SplitName, float]]] = []
        for idx, item in enumerate(leftovers):
            if idx in chosen:
                family_to_split[item[0]] = split_name
                remaining_cap[split_name] -= 1
            else:
                next_leftovers.append(item)
        leftovers = next_leftovers

    grouped: dict[str, list[DocumentChunk]] = {name: [] for name in SPLIT_NAMES}
    for chunk in chunks:
        grouped[family_to_split[chunk.doc_family_id]].append(chunk)

    return SplitAssignment(
        train=grouped["train"],
        val=grouped["val"],
        benchmark=grouped["benchmark"],
        family_to_split=family_to_split,
    )


def verify_no_leakage(
    train_chunks: list[DocumentChunk],
    benchmark_chunks: list[DocumentChunk],
    ngram_size: int = 8,
    max_jaccard: float = 0.15,
) -> LeakageReport:
    """Check train and benchmark chunks for identity, hash, and n-gram overlap."""
    if ngram_size < 1:
        raise ValueError("ngram_size must be at least 1")
    if not 0.0 <= max_jaccard <= 1.0:
        raise ValueError("max_jaccard must be between 0.0 and 1.0")

    shared_family_ids = sorted(
        {chunk.doc_family_id for chunk in train_chunks}
        & {chunk.doc_family_id for chunk in benchmark_chunks}
    )
    shared_doc_ids = sorted(
        {chunk.doc_id for chunk in train_chunks}
        & {chunk.doc_id for chunk in benchmark_chunks}
    )
    shared_sha256 = sorted(
        {chunk.sha256 for chunk in train_chunks}
        & {chunk.sha256 for chunk in benchmark_chunks}
    )

    train_ngrams = [
        (chunk.chunk_id, _word_ngrams(chunk.text, ngram_size)) for chunk in train_chunks
    ]
    benchmark_ngrams = [
        (chunk.chunk_id, _word_ngrams(chunk.text, ngram_size)) for chunk in benchmark_chunks
    ]

    observed_max = 0.0
    flagged_pairs: list[tuple[str, str, float]] = []
    for train_id, train_set in train_ngrams:
        for benchmark_id, benchmark_set in benchmark_ngrams:
            score = _jaccard_similarity(train_set, benchmark_set)
            if score > observed_max:
                observed_max = score
            if score > max_jaccard:
                flagged_pairs.append((train_id, benchmark_id, score))

    flagged_pairs.sort(key=lambda item: (-item[2], item[0], item[1]))
    passed = (
        not shared_family_ids
        and not shared_doc_ids
        and not shared_sha256
        and not flagged_pairs
    )

    return LeakageReport(
        passed=passed,
        shared_family_ids=shared_family_ids,
        shared_doc_ids=shared_doc_ids,
        shared_sha256=shared_sha256,
        max_jaccard=observed_max,
        flagged_pairs=flagged_pairs,
    )
