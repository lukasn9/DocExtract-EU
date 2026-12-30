"""Stratified human audit sampling and inter-rater agreement metrics."""

from __future__ import annotations

import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from docextract_eu.eval.runners import PredictionRecord
from docextract_eu.schema import BenchmarkItem

AUDIT_FIELDNAMES = (
    "item_id",
    "language",
    "doc_type",
    "title",
    "model_name",
    "chunk_text",
    "gold_json",
    "pred_json",
    "value_equivalence",
    "summary_faithfulness",
    "summary_completeness",
    "open_questions_usefulness",
    "notes",
)


def sample_audit_slice(
    items: list[BenchmarkItem],
    predictions: list[PredictionRecord],
    fraction: float = 0.25,
    seed: int = 42,
) -> list[dict[str, object]]:
    """Sample a language-stratified slice of items paired with predictions for human audit."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0.0 and 1.0")

    preds_by_item: dict[str, list[PredictionRecord]] = defaultdict(list)
    for pred in predictions:
        preds_by_item[pred.item_id].append(pred)

    by_language: dict[str, list[BenchmarkItem]] = defaultdict(list)
    for item in items:
        if item.item_id in preds_by_item:
            by_language[item.chunk.language].append(item)

    rng = random.Random(seed)
    rows: list[dict[str, object]] = []
    for language in sorted(by_language):
        group = sorted(by_language[language], key=lambda entry: entry.item_id)
        if fraction == 0.0 or not group:
            continue
        target_count = min(len(group), max(1, round(len(group) * fraction)))
        rng.shuffle(group)
        selected = sorted(group[:target_count], key=lambda entry: entry.item_id)
        for item in selected:
            gold_json = item.gold.model_dump_json()
            for pred in sorted(preds_by_item[item.item_id], key=lambda rec: rec.model_name):
                rows.append(
                    {
                        "item_id": item.item_id,
                        "language": item.chunk.language,
                        "doc_type": item.chunk.doc_type,
                        "title": item.chunk.title,
                        "model_name": pred.model_name,
                        "chunk_text": item.chunk.text,
                        "gold_json": gold_json,
                        "pred_json": pred.raw_output,
                        "value_equivalence": "",
                        "summary_faithfulness": "",
                        "summary_completeness": "",
                        "open_questions_usefulness": "",
                        "notes": "",
                    }
                )
    return rows


def export_audit_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    """Write human audit rows to a UTF-8 CSV file, creating parent directories as needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
    else:
        fieldnames = list(AUDIT_FIELDNAMES)

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def cohens_kappa(y_true: list[int], y_pred: list[int]) -> float:
    """Compute unweighted Cohen's kappa between two sequences of integer labels."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        raise ValueError("y_true and y_pred must not be empty")

    n = len(y_true)
    observed = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == b) / n
    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    labels = set(true_counts) | set(pred_counts)
    expected = sum((true_counts[label] / n) * (pred_counts[label] / n) for label in labels)

    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def _average_ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(indexed):
        end = start + 1
        while end < len(indexed) and indexed[end][1] == indexed[start][1]:
            end += 1
        avg_rank = ((start + 1) + end) / 2.0
        for pos in range(start, end):
            ranks[indexed[pos][0]] = avg_rank
        start = end
    return ranks


def spearman_rho(x: list[float], y: list[float]) -> float:
    """Compute Spearman's rank correlation using average ranks for ties."""
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if len(x) < 2:
        raise ValueError("x and y must contain at least two values")

    ranks_x = _average_ranks(x)
    ranks_y = _average_ranks(y)
    n = len(x)
    mean_x = sum(ranks_x) / n
    mean_y = sum(ranks_y) / n

    numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(ranks_x, ranks_y, strict=True))
    var_x = sum((a - mean_x) ** 2 for a in ranks_x)
    var_y = sum((b - mean_y) ** 2 for b in ranks_y)
    denominator = math.sqrt(var_x * var_y)
    if denominator == 0.0:
        return 0.0
    return numerator / denominator


def compute_judge_agreement(
    human_scores: list[int],
    judge_scores: list[int],
) -> dict[str, float]:
    """Compute agreement metrics comparing human and LLM judge ordinal scores."""
    if len(human_scores) != len(judge_scores):
        raise ValueError("human_scores and judge_scores must have the same length")
    if not human_scores:
        raise ValueError("human_scores and judge_scores must not be empty")

    n = len(human_scores)
    exact_matches = sum(1 for h, j in zip(human_scores, judge_scores, strict=True) if h == j)
    within_one = sum(1 for h, j in zip(human_scores, judge_scores, strict=True) if abs(h - j) <= 1)

    return {
        "cohens_kappa": cohens_kappa(human_scores, judge_scores),
        "spearman_rho": spearman_rho(
            [float(v) for v in human_scores],
            [float(v) for v in judge_scores],
        ),
        "exact_match_rate": exact_matches / n,
        "within_one_rate": within_one / n,
    }
