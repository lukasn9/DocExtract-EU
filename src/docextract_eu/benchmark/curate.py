"""Leak-free curation, difficulty assignment, and freezing for DocExtract-EU benchmarks."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path

from docextract_eu.benchmark.manifest import (
    build_manifest,
    build_private_hash_commitment,
    save_benchmark_items,
    save_manifest,
    save_private_hash_commitment,
)
from docextract_eu.dataset.splits import _jaccard_similarity, _word_ngrams
from docextract_eu.schema import (
    BenchmarkItem,
    BenchmarkSplit,
    Difficulty,
    DocumentChunk,
    ExtractionResult,
    LengthBucket,
)

MIN_BENCHMARK_TOKENS = 400
MAX_BENCHMARK_TOKENS = 10000

_HARD_STATUSES = frozenset(
    {"draft_or_consultation", "superseded", "adopted_not_yet_applicable"}
)
_EASY_OBLIGATIONS = frozenset({"mandatory", "prohibited", "definition", "procedural"})


def classify_length_bucket(approx_tokens: int) -> LengthBucket:
    """Assign a document chunk to a short, medium, or long length bucket."""
    if approx_tokens < 1500:
        return "short"
    if approx_tokens < 4500:
        return "medium"
    return "long"


def infer_initial_difficulty(chunk: DocumentChunk, gold: ExtractionResult) -> Difficulty:
    """Heuristically infer an initial difficulty tier prior to manual sign-off."""
    if (
        gold.document.applicability_status in _HARD_STATUSES
        or len(gold.fields) == 0
        or chunk.approx_tokens >= 4500
        or any(field.status == "ambiguous" for field in gold.fields)
    ):
        return "hard"

    if (
        len(gold.fields) <= 4
        and chunk.approx_tokens < 2500
        and all(field.obligation_type in _EASY_OBLIGATIONS for field in gold.fields)
    ):
        return "easy"

    return "medium"


def _bucket_targets(size: int) -> dict[LengthBucket, int]:
    short_target = round(size * 0.25)
    medium_target = round(size * 0.40)
    long_target = max(0, size - short_target - medium_target)
    return {"short": short_target, "medium": medium_target, "long": long_target}


def _select_stratified(
    candidates: list[DocumentChunk],
    target_size: int,
    rng: random.Random,
) -> list[DocumentChunk]:
    """Greedily pick chunks balanced by language, length bucket, doc type, and family."""
    if target_size <= 0 or not candidates:
        return []
    if len(candidates) <= target_size:
        return list(candidates)

    pool = list(candidates)
    rng.shuffle(pool)

    lang_target = {"en": target_size // 2, "nl": target_size - (target_size // 2)}
    bucket_target = _bucket_targets(target_size)

    chosen: list[DocumentChunk] = []
    chosen_ids: set[str] = set()
    lang_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()

    while len(chosen) < target_size:
        remaining = [c for c in pool if c.chunk_id not in chosen_ids]
        if not remaining:
            break

        def _score(chunk: DocumentChunk) -> tuple[int, int, int, int]:
            bucket = classify_length_bucket(chunk.approx_tokens)
            need_lang = 1 if lang_counts[chunk.language] < lang_target.get(chunk.language, 0) else 0
            need_bucket = 1 if bucket_counts[bucket] < bucket_target[bucket] else 0
            return (
                need_lang + need_bucket,
                -family_counts[chunk.doc_family_id],
                -type_counts[chunk.doc_type],
                -int(need_lang),
            )

        best = max(remaining, key=_score)
        chosen.append(best)
        chosen_ids.add(best.chunk_id)
        lang_counts[best.language] += 1
        bucket_counts[classify_length_bucket(best.approx_tokens)] += 1
        family_counts[best.doc_family_id] += 1
        type_counts[best.doc_type] += 1

    return chosen


def _partition_families(
    by_family: dict[str, list[DocumentChunk]],
    public_size: int,
    private_size: int,
    rng: random.Random,
) -> tuple[list[str], list[str]]:
    """Partition document families into disjoint public and private pools."""
    families = sorted(by_family.keys())
    rng.shuffle(families)
    families.sort(key=lambda fam: len(by_family[fam]), reverse=True)

    public_fams: list[str] = []
    private_fams: list[str] = []
    public_langs: Counter[str] = Counter()
    private_langs: Counter[str] = Counter()
    public_types: Counter[str] = Counter()
    private_types: Counter[str] = Counter()
    public_count = 0
    private_count = 0

    for fam in families:
        chunks = by_family[fam]
        fam_langs = Counter(c.language for c in chunks)
        fam_type = Counter(c.doc_type for c in chunks).most_common(1)[0][0]

        pub_ratio = public_count / max(1, public_size)
        priv_ratio = private_count / max(1, private_size)

        pub_type_pen = public_types[fam_type]
        priv_type_pen = private_types[fam_type]

        pub_lang_need = sum(
            max(0, (public_size // 2) - public_langs[lang]) for lang in fam_langs
        )
        priv_lang_need = sum(
            max(0, (private_size // 2) - private_langs[lang]) for lang in fam_langs
        )

        pub_score = (-pub_ratio, -pub_type_pen, pub_lang_need)
        priv_score = (-priv_ratio, -priv_type_pen, priv_lang_need)

        if pub_score >= priv_score:
            public_fams.append(fam)
            public_count += len(chunks)
            public_langs.update(fam_langs)
            public_types[fam_type] += 1
        else:
            private_fams.append(fam)
            private_count += len(chunks)
            private_langs.update(fam_langs)
            private_types[fam_type] += 1

    return public_fams, private_fams


def _has_ngram_overlap(
    chunk_ngrams: set[tuple[str, ...]],
    reference_ngrams: list[set[tuple[str, ...]]],
    max_jaccard: float,
) -> bool:
    if not chunk_ngrams or not reference_ngrams:
        return False
    for ref_set in reference_ngrams:
        if _jaccard_similarity(chunk_ngrams, ref_set) > max_jaccard:
            return True
    return False


def curate_benchmark_chunks(
    pool_chunks: list[DocumentChunk],
    train_chunks: list[DocumentChunk],
    val_chunks: list[DocumentChunk],
    public_size: int = 50,
    private_size: int = 50,
    min_tokens: int = MIN_BENCHMARK_TOKENS,
    max_tokens: int = MAX_BENCHMARK_TOKENS,
    seed: int = 42,
    ngram_size: int = 8,
    max_jaccard: float = 0.15,
) -> tuple[list[DocumentChunk], list[DocumentChunk], dict[str, object]]:
    """Filter out leaked chunks and sample disjoint public and private benchmark pools."""
    rng = random.Random(seed)
    excluded_rows = [*train_chunks, *val_chunks]
    excluded_families = {c.doc_family_id for c in excluded_rows}
    excluded_doc_ids = {c.doc_id for c in excluded_rows}
    excluded_hashes = {c.sha256 for c in excluded_rows}
    reference_ngrams = [_word_ngrams(c.text, ngram_size) for c in excluded_rows]

    seen_hashes: set[str] = set()
    eligible: list[DocumentChunk] = []
    dropped_length = 0
    dropped_duplicate = 0
    dropped_identity_leak = 0
    dropped_ngram_leak = 0

    for chunk in pool_chunks:
        if chunk.approx_tokens < min_tokens or chunk.approx_tokens > max_tokens:
            dropped_length += 1
            continue
        if chunk.sha256 in seen_hashes:
            dropped_duplicate += 1
            continue
        if (
            chunk.doc_family_id in excluded_families
            or chunk.doc_id in excluded_doc_ids
            or chunk.sha256 in excluded_hashes
        ):
            dropped_identity_leak += 1
            continue
        chunk_ngrams = _word_ngrams(chunk.text, ngram_size)
        if _has_ngram_overlap(chunk_ngrams, reference_ngrams, max_jaccard):
            dropped_ngram_leak += 1
            continue
        seen_hashes.add(chunk.sha256)
        eligible.append(chunk)

    by_family: dict[str, list[DocumentChunk]] = defaultdict(list)
    for chunk in eligible:
        by_family[chunk.doc_family_id].append(chunk)

    public_fams, private_fams = _partition_families(by_family, public_size, private_size, rng)
    public_pool = [c for fam in public_fams for c in by_family[fam]]
    private_pool = [c for fam in private_fams for c in by_family[fam]]

    public_selected = _select_stratified(public_pool, public_size, rng)
    private_selected = _select_stratified(private_pool, private_size, rng)

    def _summarise(chunks: list[DocumentChunk]) -> dict[str, object]:
        return {
            "count": len(chunks),
            "families": len({c.doc_family_id for c in chunks}),
            "by_language": dict(sorted(Counter(c.language for c in chunks).items())),
            "by_doc_type": dict(sorted(Counter(c.doc_type for c in chunks).items())),
            "by_length_bucket": dict(
                sorted(Counter(classify_length_bucket(c.approx_tokens) for c in chunks).items())
            ),
        }

    summary: dict[str, object] = {
        "eligible_chunks": len(eligible),
        "eligible_families": len(by_family),
        "dropped_length": dropped_length,
        "dropped_duplicate": dropped_duplicate,
        "dropped_identity_leak": dropped_identity_leak,
        "dropped_ngram_leak": dropped_ngram_leak,
        "public": _summarise(public_selected),
        "private": _summarise(private_selected),
    }
    return public_selected, private_selected, summary


def build_benchmark_items(
    pairs: list[tuple[DocumentChunk, ExtractionResult]],
    split: BenchmarkSplit,
    id_prefix: str,
) -> list[BenchmarkItem]:
    """Convert chunk and gold extraction pairs into structured BenchmarkItem records."""
    items: list[BenchmarkItem] = []
    for idx, (chunk, gold) in enumerate(pairs, start=1):
        items.append(
            BenchmarkItem(
                item_id=f"{id_prefix}-{idx:03d}",
                chunk=chunk,
                gold=gold,
                split=split,
                length_bucket=classify_length_bucket(chunk.approx_tokens),
                difficulty=infer_initial_difficulty(chunk, gold),
                is_negative_case=(len(gold.fields) == 0),
            )
        )
    return items


def _check_disjoint(
    left_label: str,
    left_chunks: list[DocumentChunk],
    right_label: str,
    right_chunks: list[DocumentChunk],
) -> None:
    shared_families = sorted(
        {c.doc_family_id for c in left_chunks} & {c.doc_family_id for c in right_chunks}
    )
    shared_docs = sorted({c.doc_id for c in left_chunks} & {c.doc_id for c in right_chunks})
    shared_hashes = sorted({c.sha256 for c in left_chunks} & {c.sha256 for c in right_chunks})
    if shared_families or shared_docs or shared_hashes:
        raise ValueError(
            f"Overlap detected between {left_label} and {right_label}: "
            f"families={shared_families}, docs={shared_docs}, hashes={len(shared_hashes)}"
        )


def select_mini_subset(
    items: list[BenchmarkItem],
    size: int = 10,
    seed: int = 42,
) -> list[BenchmarkItem]:
    """Select a deterministic stratified mini subset balanced across key dimensions."""
    if size <= 0 or not items:
        return []
    if len(items) <= size:
        return sorted(items, key=lambda item: item.item_id)

    rng = random.Random(seed)
    pool = sorted(items, key=lambda item: item.item_id)
    rng.shuffle(pool)

    lang_target = {"en": size // 2, "nl": size - (size // 2)}
    diff_target = {"easy": max(1, round(size * 0.3)), "medium": max(1, round(size * 0.4))}
    diff_target["hard"] = max(1, size - diff_target["easy"] - diff_target["medium"])
    len_target = {"short": max(1, round(size * 0.3)), "medium": max(1, round(size * 0.4))}
    len_target["long"] = max(1, size - len_target["short"] - len_target["medium"])

    chosen: list[BenchmarkItem] = []
    chosen_ids: set[str] = set()
    lang_counts: Counter[str] = Counter()
    diff_counts: Counter[str] = Counter()
    len_counts: Counter[str] = Counter()
    fam_counts: Counter[str] = Counter()
    has_negative = False

    while len(chosen) < size:
        remaining = [item for item in pool if item.item_id not in chosen_ids]
        if not remaining:
            break

        need_any_neg = not has_negative

        def _score(
            item: BenchmarkItem,
            need_any_neg: bool = need_any_neg,
        ) -> tuple[int, int, int, int, int]:
            need_neg = 1 if (need_any_neg and item.is_negative_case) else 0
            lang = item.chunk.language
            need_lang = 1 if lang_counts[lang] < lang_target.get(lang, 0) else 0
            diff = item.difficulty
            need_diff = 1 if diff_counts[diff] < diff_target.get(diff, 0) else 0
            lb = item.length_bucket
            need_len = 1 if len_counts[lb] < len_target.get(lb, 0) else 0
            return (
                need_neg,
                need_lang + need_diff + need_len,
                -fam_counts[item.chunk.doc_family_id],
                need_lang,
                need_diff,
            )

        best = max(remaining, key=_score)
        chosen.append(best)
        chosen_ids.add(best.item_id)
        lang_counts[best.chunk.language] += 1
        diff_counts[best.difficulty] += 1
        len_counts[best.length_bucket] += 1
        fam_counts[best.chunk.doc_family_id] += 1
        if best.is_negative_case:
            has_negative = True

    return sorted(chosen, key=lambda item: item.item_id)


def _render_public_readme(
    version: str,
    public_count: int,
    private_count: int,
    mini_size: int = 10,
) -> str:
    mini_line = (
        f"- `public_mini{mini_size}.jsonl`: Stratified {min(mini_size, public_count)}-item subset "
        "for quick smoke tests.\n"
        if mini_size > 0 and public_count > 0
        else ""
    )
    return (
        f"# DocExtract-EU Benchmark ({version})\n\n"
        "This directory holds the frozen public split of the DocExtract-EU benchmark "
        "for structured information extraction and summarisation of English and Dutch "
        "EU/NL regulatory documents.\n\n"
        "## Splits\n\n"
        f"{mini_line}"
        f"- `public.jsonl`: {public_count} manually verified items (openly released).\n"
        f"- Private split: {private_count} held-out items stored outside this repository. "
        "Their input SHA-256 hashes are committed in `private_hashes.json`.\n\n"
        "## Files\n\n"
        "- `public.jsonl`: `BenchmarkItem` JSON Lines records.\n"
        "- `manifest_public.json`: Stratified counts and provenance metadata.\n"
        "- `private_hashes.json`: Item IDs and SHA-256 hashes for the private split "
        "(no source text or gold answers).\n"
    )


def freeze_benchmark(
    public_items: list[BenchmarkItem],
    private_items: list[BenchmarkItem],
    public_dir: Path,
    private_dir: Path,
    train_chunks: list[DocumentChunk] | None = None,
    val_chunks: list[DocumentChunk] | None = None,
    version: str = "v1",
    require_verified: bool = True,
    mini_size: int = 10,
) -> dict[str, Path]:
    """Validate disjointness and sign-off status, then write frozen benchmark artefacts."""
    if require_verified:
        unverified = [
            item.item_id
            for item in [*public_items, *private_items]
            if not (item.verified_by and item.verified_at)
        ]
        if unverified:
            preview = ", ".join(unverified[:10])
            raise ValueError(
                f"Cannot freeze benchmark with {len(unverified)} unverified item(s): {preview}"
            )

    public_chunks = [item.chunk for item in public_items]
    private_chunks = [item.chunk for item in private_items]
    _check_disjoint("public", public_chunks, "private", private_chunks)

    if train_chunks:
        _check_disjoint("train", train_chunks, "public", public_chunks)
        _check_disjoint("train", train_chunks, "private", private_chunks)
    if val_chunks:
        _check_disjoint("val", val_chunks, "public", public_chunks)
        _check_disjoint("val", val_chunks, "private", private_chunks)

    public_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)

    public_jsonl = public_dir / "public.jsonl"
    public_manifest_path = public_dir / "manifest_public.json"
    private_hashes_path = public_dir / "private_hashes.json"
    public_readme_path = public_dir / "README.md"

    private_jsonl = private_dir / "private.jsonl"
    private_manifest_path = private_dir / "manifest_private.json"

    save_benchmark_items(public_items, public_jsonl)
    save_manifest(
        build_manifest(public_items, version=version, split="public"),
        public_manifest_path,
    )
    save_private_hash_commitment(
        build_private_hash_commitment(private_items, version=version),
        private_hashes_path,
    )
    public_readme_path.write_text(
        _render_public_readme(version, len(public_items), len(private_items), mini_size=mini_size),
        encoding="utf-8",
    )

    save_benchmark_items(private_items, private_jsonl)
    save_manifest(
        build_manifest(private_items, version=version, split="private"),
        private_manifest_path,
    )

    written: dict[str, Path] = {
        "public_jsonl": public_jsonl,
        "manifest_public": public_manifest_path,
        "private_hashes": private_hashes_path,
        "public_readme": public_readme_path,
        "private_jsonl": private_jsonl,
        "manifest_private": private_manifest_path,
    }

    if mini_size > 0 and public_items:
        mini_items = select_mini_subset(public_items, size=mini_size)
        mini_path = public_dir / f"public_mini{mini_size}.jsonl"
        save_benchmark_items(mini_items, mini_path)
        written["public_mini_jsonl"] = mini_path

    full_items = [*public_items, *private_items]
    full_path = private_dir / f"full_{len(full_items)}.jsonl"
    save_benchmark_items(full_items, full_path)
    written["full_jsonl"] = full_path

    return written
