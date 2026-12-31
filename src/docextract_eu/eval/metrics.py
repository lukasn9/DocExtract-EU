"""Deterministic evaluation metrics for DocExtract-EU extraction outputs."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from pydantic import BaseModel, Field, ValidationError

from docextract_eu.dataset.verify import quote_match_score
from docextract_eu.eval.runners import PredictionRecord
from docextract_eu.schema import BenchmarkItem, ExtractionResult

__all__ = [
    "EvaluationMetrics",
    "PredictionRecord",
    "score_predictions",
    "strip_markdown_fences",
]

_METADATA_FIELDS = ("doc_type", "language", "effective_date", "applicability_status")
_FENCE_RE = re.compile(
    r"^```(?:[a-zA-Z0-9_-]+[ \t]*\r?\n)?(.*?)```$",
    re.DOTALL,
)
_EOS_TOKEN_RE = re.compile(r"(?:</s>|<\|im_end\|>|<\|eot_id\|>|<\|endoftext\|>)+\s*$")
_WHITESPACE_RE = re.compile(r"\s+")
_CITATION_PREFIX_RE: dict[str, re.Pattern[str]] = {
    "article": re.compile(r"^(?:articles?|artikelen|artikel|art\.?)\s*", re.IGNORECASE),
    "recital": re.compile(r"^(?:recitals?|overwegingen|overweging|rec\.?)\s*", re.IGNORECASE),
}


class EvaluationMetrics(BaseModel):
    """Aggregated deterministic evaluation metrics for a single model run."""

    model_name: str
    label: str | None = None
    n_items: int
    n_successful: int = 0
    json_parse_rate: float
    schema_valid_rate: float
    metadata_accuracy: dict[str, float]
    mean_metadata_accuracy: float = 0.0
    field_precision: float
    field_recall: float
    field_f1: float
    obligation_type_accuracy: float
    status_accuracy: float
    human_review_f1: float
    quote_grounding_rate: float
    article_f1: float
    recital_f1: float
    by_language: dict[str, dict[str, float]]
    by_doc_type: dict[str, dict[str, float]]
    by_difficulty: dict[str, dict[str, float]] = Field(default_factory=dict)
    by_length_bucket: dict[str, dict[str, float]] = Field(default_factory=dict)
    abstention_accuracy: float = 0.0
    mean_latency_s: float
    p50_latency_s: float = 0.0
    p95_latency_s: float = 0.0
    mean_output_tokens: float
    mean_cost_per_task_usd: float = 0.0
    cost_per_successful_task_usd: float = 0.0
    cost_per_1k_usd: float

    @property
    def display_name(self) -> str:
        """Return the configured display label, falling back to model_name."""
        return self.label or self.model_name


@dataclass
class _ItemEvaluation:
    """Per-item intermediate counts used for overall and stratified aggregation."""

    language: str
    doc_type: str
    difficulty: str
    length_bucket: str
    is_negative_case: bool
    abstained_correctly: bool
    parsed: bool
    schema_valid: bool
    metadata_correct: dict[str, bool] = field(default_factory=dict)
    field_tp: int = 0
    field_fp: int = 0
    field_fn: int = 0
    matched_fields: int = 0
    obligation_correct: int = 0
    status_correct: int = 0
    human_review_tp: int = 0
    human_review_fp: int = 0
    human_review_fn: int = 0
    pred_fields_total: int = 0
    pred_fields_grounded: int = 0
    article_tp: int = 0
    article_fp: int = 0
    article_fn: int = 0
    recital_tp: int = 0
    recital_fp: int = 0
    recital_fn: int = 0
    has_prediction: bool = False
    latency_s: float = 0.0
    output_tokens: int = 0
    cost_usd: float = 0.0


def strip_markdown_fences(text: str) -> str:
    """Remove trailing EOS tokens and a single wrapping markdown code fence."""
    stripped = _EOS_TOKEN_RE.sub("", text.strip()).strip()
    match = _FENCE_RE.match(stripped)
    if match is None:
        return stripped
    inner = match.group(1).strip()
    return _EOS_TOKEN_RE.sub("", inner).strip()


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _normalise_citation(value: str, kind: str) -> str:
    normalised = _WHITESPACE_RE.sub(" ", value.strip().lower())
    return _CITATION_PREFIX_RE[kind].sub("", normalised).strip()


def _collect_citations(result: ExtractionResult, kind: str) -> set[str]:
    citations: set[str] = set()
    for extracted in result.fields:
        raw = extracted.evidence.article if kind == "article" else extracted.evidence.recital
        if not raw:
            continue
        normalised = _normalise_citation(raw, kind)
        if normalised:
            citations.add(normalised)
    return citations


def _parse_prediction(record: PredictionRecord | None) -> tuple[bool, ExtractionResult | None]:
    if record is None or record.error is not None:
        return False, None
    cleaned = strip_markdown_fences(record.raw_output)
    if not cleaned:
        return False, None
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        return False, None
    if not isinstance(payload, dict):
        return True, None
    try:
        return True, ExtractionResult.model_validate(payload)
    except ValidationError:
        return True, None


def _evaluate_item(
    item: BenchmarkItem,
    record: PredictionRecord | None,
    min_quote_score: float,
) -> _ItemEvaluation:
    parsed, result = _parse_prediction(record)
    ev = _ItemEvaluation(
        language=item.chunk.language,
        doc_type=item.chunk.doc_type,
        difficulty=item.difficulty,
        length_bucket=item.length_bucket,
        is_negative_case=item.is_negative_case,
        abstained_correctly=(
            item.is_negative_case and result is not None and len(result.fields) == 0
        ),
        parsed=parsed,
        schema_valid=result is not None,
        metadata_correct={name: False for name in _METADATA_FIELDS},
        has_prediction=record is not None,
        latency_s=record.latency_s if record is not None else 0.0,
        output_tokens=record.output_tokens if record is not None else 0.0,
        cost_usd=record.cost_usd if record is not None else 0.0,
    )

    gold_fields = item.gold.fields
    gold_articles = _collect_citations(item.gold, "article")
    gold_recitals = _collect_citations(item.gold, "recital")

    if result is None:
        ev.field_fn = len(gold_fields)
        ev.article_fn = len(gold_articles)
        ev.recital_fn = len(gold_recitals)
        return ev

    for name in _METADATA_FIELDS:
        ev.metadata_correct[name] = getattr(result.document, name) == getattr(
            item.gold.document, name
        )

    pred_fields = result.fields
    gold_counts = Counter(f.field_name for f in gold_fields)
    pred_counts = Counter(f.field_name for f in pred_fields)
    ev.field_tp = sum((gold_counts & pred_counts).values())
    ev.field_fp = sum((pred_counts - gold_counts).values())
    ev.field_fn = sum((gold_counts - pred_counts).values())

    gold_by_name: dict[str, list] = defaultdict(list)
    pred_by_name: dict[str, list] = defaultdict(list)
    for extracted in gold_fields:
        gold_by_name[extracted.field_name].append(extracted)
    for extracted in pred_fields:
        pred_by_name[extracted.field_name].append(extracted)

    for name, g_list in gold_by_name.items():
        for gold_f, pred_f in zip(g_list, pred_by_name.get(name, []), strict=False):
            ev.matched_fields += 1
            if pred_f.obligation_type == gold_f.obligation_type:
                ev.obligation_correct += 1
            if pred_f.status == gold_f.status:
                ev.status_correct += 1
            if pred_f.needs_human_review and gold_f.needs_human_review:
                ev.human_review_tp += 1
            elif pred_f.needs_human_review and not gold_f.needs_human_review:
                ev.human_review_fp += 1
            elif not pred_f.needs_human_review and gold_f.needs_human_review:
                ev.human_review_fn += 1

    ev.pred_fields_total = len(pred_fields)
    for pred_f in pred_fields:
        if quote_match_score(pred_f.evidence.quote, item.chunk.text) >= min_quote_score:
            ev.pred_fields_grounded += 1

    pred_articles = _collect_citations(result, "article")
    ev.article_tp = len(gold_articles & pred_articles)
    ev.article_fp = len(pred_articles - gold_articles)
    ev.article_fn = len(gold_articles - pred_articles)

    pred_recitals = _collect_citations(result, "recital")
    ev.recital_tp = len(gold_recitals & pred_recitals)
    ev.recital_fp = len(pred_recitals - gold_recitals)
    ev.recital_fn = len(gold_recitals - pred_recitals)

    return ev


def _aggregate_group(evaluations: list[_ItemEvaluation]) -> dict[str, float]:
    n = len(evaluations)
    if n == 0:
        return {
            "n_items": 0.0,
            "json_parse_rate": 0.0,
            "schema_valid_rate": 0.0,
            "field_precision": 0.0,
            "field_recall": 0.0,
            "field_f1": 0.0,
            "obligation_type_accuracy": 0.0,
            "status_accuracy": 0.0,
            "human_review_f1": 0.0,
            "quote_grounding_rate": 0.0,
            "article_f1": 0.0,
            "recital_f1": 0.0,
            "mean_latency_s": 0.0,
            "mean_output_tokens": 0.0,
            "cost_per_1k_usd": 0.0,
        }

    field_p, field_r, field_f1 = _prf(
        sum(ev.field_tp for ev in evaluations),
        sum(ev.field_fp for ev in evaluations),
        sum(ev.field_fn for ev in evaluations),
    )
    _, _, human_review_f1 = _prf(
        sum(ev.human_review_tp for ev in evaluations),
        sum(ev.human_review_fp for ev in evaluations),
        sum(ev.human_review_fn for ev in evaluations),
    )
    _, _, article_f1 = _prf(
        sum(ev.article_tp for ev in evaluations),
        sum(ev.article_fp for ev in evaluations),
        sum(ev.article_fn for ev in evaluations),
    )
    _, _, recital_f1 = _prf(
        sum(ev.recital_tp for ev in evaluations),
        sum(ev.recital_fp for ev in evaluations),
        sum(ev.recital_fn for ev in evaluations),
    )

    matched_total = sum(ev.matched_fields for ev in evaluations)
    pred_fields_total = sum(ev.pred_fields_total for ev in evaluations)
    with_pred = [ev for ev in evaluations if ev.has_prediction]
    n_pred = len(with_pred)

    return {
        "n_items": float(n),
        "json_parse_rate": sum(ev.parsed for ev in evaluations) / n,
        "schema_valid_rate": sum(ev.schema_valid for ev in evaluations) / n,
        "field_precision": field_p,
        "field_recall": field_r,
        "field_f1": field_f1,
        "obligation_type_accuracy": (
            sum(ev.obligation_correct for ev in evaluations) / matched_total
            if matched_total > 0
            else 0.0
        ),
        "status_accuracy": (
            sum(ev.status_correct for ev in evaluations) / matched_total
            if matched_total > 0
            else 0.0
        ),
        "human_review_f1": human_review_f1,
        "quote_grounding_rate": (
            sum(ev.pred_fields_grounded for ev in evaluations) / pred_fields_total
            if pred_fields_total > 0
            else 0.0
        ),
        "article_f1": article_f1,
        "recital_f1": recital_f1,
        "mean_latency_s": sum(ev.latency_s for ev in with_pred) / n_pred if n_pred > 0 else 0.0,
        "mean_output_tokens": (
            sum(ev.output_tokens for ev in with_pred) / n_pred if n_pred > 0 else 0.0
        ),
        "cost_per_1k_usd": (
            (sum(ev.cost_usd for ev in with_pred) / n_pred) * 1000.0 if n_pred > 0 else 0.0
        ),
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] + frac * (ordered[high] - ordered[low])


def score_predictions(
    items: list[BenchmarkItem],
    predictions: list[PredictionRecord],
    model_name: str,
    min_quote_score: float = 0.92,
    label: str | None = None,
) -> EvaluationMetrics:
    """Score model predictions against benchmark gold records with stratification."""
    pred_by_id: dict[str, PredictionRecord] = {}
    for pred in predictions:
        if pred.item_id not in pred_by_id or pred.model_name == model_name:
            pred_by_id[pred.item_id] = pred

    evaluations = [
        _evaluate_item(item, pred_by_id.get(item.item_id), min_quote_score) for item in items
    ]
    overall = _aggregate_group(evaluations)

    n = len(evaluations)
    n_successful = sum(1 for ev in evaluations if ev.schema_valid)
    metadata_accuracy = {
        name: (sum(ev.metadata_correct[name] for ev in evaluations) / n if n > 0 else 0.0)
        for name in _METADATA_FIELDS
    }
    mean_metadata_accuracy = (
        sum(metadata_accuracy.values()) / len(metadata_accuracy)
        if metadata_accuracy
        else 0.0
    )

    with_pred = [ev for ev in evaluations if ev.has_prediction]
    latencies = [ev.latency_s for ev in with_pred]
    total_cost = sum(ev.cost_usd for ev in with_pred)
    mean_cost_per_task_usd = total_cost / len(with_pred) if with_pred else 0.0
    cost_per_successful_task_usd = total_cost / n_successful if n_successful > 0 else 0.0

    by_lang_groups: dict[str, list[_ItemEvaluation]] = defaultdict(list)
    by_doc_groups: dict[str, list[_ItemEvaluation]] = defaultdict(list)
    by_diff_groups: dict[str, list[_ItemEvaluation]] = defaultdict(list)
    by_len_groups: dict[str, list[_ItemEvaluation]] = defaultdict(list)
    for ev in evaluations:
        by_lang_groups[ev.language].append(ev)
        by_doc_groups[ev.doc_type].append(ev)
        by_diff_groups[ev.difficulty].append(ev)
        by_len_groups[ev.length_bucket].append(ev)

    negative_evals = [ev for ev in evaluations if ev.is_negative_case]
    abstention_accuracy = (
        sum(ev.abstained_correctly for ev in negative_evals) / len(negative_evals)
        if negative_evals
        else 0.0
    )

    return EvaluationMetrics(
        model_name=model_name,
        label=label,
        n_items=n,
        n_successful=n_successful,
        json_parse_rate=overall["json_parse_rate"],
        schema_valid_rate=overall["schema_valid_rate"],
        metadata_accuracy=metadata_accuracy,
        mean_metadata_accuracy=mean_metadata_accuracy,
        field_precision=overall["field_precision"],
        field_recall=overall["field_recall"],
        field_f1=overall["field_f1"],
        obligation_type_accuracy=overall["obligation_type_accuracy"],
        status_accuracy=overall["status_accuracy"],
        human_review_f1=overall["human_review_f1"],
        quote_grounding_rate=overall["quote_grounding_rate"],
        article_f1=overall["article_f1"],
        recital_f1=overall["recital_f1"],
        by_language={
            lang: _aggregate_group(by_lang_groups[lang])
            for lang in sorted(by_lang_groups)
        },
        by_doc_type={
            doc_type: _aggregate_group(by_doc_groups[doc_type])
            for doc_type in sorted(by_doc_groups)
        },
        by_difficulty={
            diff: _aggregate_group(by_diff_groups[diff])
            for diff in sorted(by_diff_groups)
        },
        by_length_bucket={
            bucket: _aggregate_group(by_len_groups[bucket])
            for bucket in sorted(by_len_groups)
        },
        abstention_accuracy=abstention_accuracy,
        mean_latency_s=overall["mean_latency_s"],
        p50_latency_s=_percentile(latencies, 50.0),
        p95_latency_s=_percentile(latencies, 95.0),
        mean_output_tokens=overall["mean_output_tokens"],
        mean_cost_per_task_usd=mean_cost_per_task_usd,
        cost_per_successful_task_usd=cost_per_successful_task_usd,
        cost_per_1k_usd=overall["cost_per_1k_usd"],
    )
