"""Deterministic quote grounding and extraction verification checks."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel, Field

from docextract_eu.schema import ExtractionResult
from docextract_eu.taxonomy import is_valid_field_name

_CHAR_TRANSLATIONS = str.maketrans(
    {
        "\u00a0": " ",
        "\u2002": " ",
        "\u2003": " ",
        "\u2004": " ",
        "\u2005": " ",
        "\u2006": " ",
        "\u2007": " ",
        "\u2008": " ",
        "\u2009": " ",
        "\u200a": " ",
        "\u202f": " ",
        "\u205f": " ",
        "\u3000": " ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2033": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\ufe58": "-",
        "\ufe63": "-",
        "\uff0d": "-",
        "\u2026": "...",
    }
)

_WHITESPACE_RE = re.compile(r"\s+")
_LEADING_NUMBER_RE = re.compile(r"\d+")

_REFERENCE_PATTERNS: dict[str, str] = {
    "article": r"\b(?:(?:articles?|artikelen|artikel)\s+|art\.\s*|art\s+)\(?{num}(?!\d)",
    "recital": r"\b(?:(?:recitals?|overwegingen|overweging)\s+|rec\.\s*|rec\s+)\(?{num}(?!\d)",
}


class VerificationReport(BaseModel):
    """Structured outcome of verifying an extraction against its source text."""

    passed: bool
    errors: list[str] = Field(default_factory=list)
    quote_scores: list[float] = Field(default_factory=list)
    article_checks: list[bool] = Field(default_factory=list)
    recital_checks: list[bool] = Field(default_factory=list)


def _strip_edge_ellipses(text: str) -> str:
    """Strip leading and trailing ellipsis runs in linear time without regex backtracking."""
    result = text.strip()
    while result.startswith("..."):
        result = result.lstrip(".").lstrip()
    while result.endswith("..."):
        result = result.rstrip(".").rstrip()
    return result


def normalize_for_match(text: str) -> str:
    """Normalise text for deterministic substring and fuzzy quote matching."""
    normalised = text.translate(_CHAR_TRANSLATIONS).lower()
    normalised = _WHITESPACE_RE.sub(" ", normalised).strip()
    return _strip_edge_ellipses(normalised)


def quote_match_score(quote: str, source_text: str) -> float:
    """Return 1.0 for an exact normalised substring match, else best window ratio."""
    norm_quote = normalize_for_match(quote)
    norm_source = normalize_for_match(source_text)
    if not norm_quote or not norm_source:
        return 0.0
    if norm_quote in norm_source:
        return 1.0

    q_len = len(norm_quote)
    s_len = len(norm_source)
    if s_len <= q_len:
        score = SequenceMatcher(None, norm_source, norm_quote, autojunk=False).ratio()
        return min(1.0, max(0.0, float(score)))

    matcher = SequenceMatcher(None, "", norm_quote, autojunk=False)
    max_start = s_len - q_len
    step = max(1, min(q_len // 8, 12))

    best = 0.0
    coarse_scores: list[tuple[float, int]] = []
    starts = list(range(0, max_start + 1, step))
    if starts[-1] != max_start:
        starts.append(max_start)

    for start in starts:
        matcher.set_seq1(norm_source[start : start + q_len])
        if matcher.real_quick_ratio() < best - 0.15 or matcher.quick_ratio() < best - 0.15:
            continue
        score = matcher.ratio()
        coarse_scores.append((score, start))
        if score > best:
            best = score

    if step > 1 and coarse_scores:
        coarse_scores.sort(reverse=True)
        seen_starts: set[int] = set()
        for _, candidate_start in coarse_scores[:5]:
            lo = max(0, candidate_start - step)
            hi = min(max_start, candidate_start + step)
            for start in range(lo, hi + 1):
                if start in seen_starts:
                    continue
                seen_starts.add(start)
                matcher.set_seq1(norm_source[start : start + q_len])
                if matcher.real_quick_ratio() <= best or matcher.quick_ratio() <= best:
                    continue
                score = matcher.ratio()
                if score > best:
                    best = score

    return min(1.0, max(0.0, float(best)))


def reference_present(
    reference: str,
    source_text: str,
    kind: Literal["article", "recital"],
) -> bool:
    """Return True when the reference number appears with an EN or NL keyword in source_text."""
    template = _REFERENCE_PATTERNS.get(kind)
    if template is None:
        raise ValueError(f"Unsupported reference kind: {kind!r}")

    match = _LEADING_NUMBER_RE.search(reference)
    if match is None:
        return False

    norm_source = normalize_for_match(source_text)
    if not norm_source:
        return False

    num = re.escape(match.group(0))
    pattern = re.compile(template.format(num=num))
    return pattern.search(norm_source) is not None


def verify_extraction(
    result: ExtractionResult,
    source_text: str,
    min_quote_score: float = 0.92,
    expected_language: str | None = None,
) -> VerificationReport:
    """Validate taxonomy membership, quote grounding, references, and language."""
    errors: list[str] = []
    quote_scores: list[float] = []
    article_checks: list[bool] = []
    recital_checks: list[bool] = []

    if expected_language is not None and result.document.language != expected_language:
        errors.append(
            f"language mismatch: expected '{expected_language}', got '{result.document.language}'"
        )

    for idx, field in enumerate(result.fields):
        if not is_valid_field_name(field.field_name):
            errors.append(f"fields[{idx}]: unknown field_name '{field.field_name}'")

        score = quote_match_score(field.evidence.quote, source_text)
        quote_scores.append(score)
        if score < min_quote_score:
            errors.append(
                f"fields[{idx}] ({field.field_name}): quote score {score:.3f} "
                f"below threshold {min_quote_score:.3f}"
            )

        if field.evidence.article is not None:
            article_ok = reference_present(field.evidence.article, source_text, "article")
            article_checks.append(article_ok)
            if not article_ok:
                errors.append(
                    f"fields[{idx}] ({field.field_name}): article reference "
                    f"'{field.evidence.article}' not found in source text"
                )

        if field.evidence.recital is not None:
            recital_ok = reference_present(field.evidence.recital, source_text, "recital")
            recital_checks.append(recital_ok)
            if not recital_ok:
                errors.append(
                    f"fields[{idx}] ({field.field_name}): recital reference "
                    f"'{field.evidence.recital}' not found in source text"
                )

        if (
            result.document.applicability_status == "draft_or_consultation"
            and not field.needs_human_review
        ):
            errors.append(
                f"fields[{idx}] ({field.field_name}): draft_or_consultation document "
                "requires needs_human_review=true"
            )
        elif field.status == "ambiguous" and not field.needs_human_review:
            errors.append(
                f"fields[{idx}] ({field.field_name}): ambiguous field "
                "requires needs_human_review=true"
            )

    return VerificationReport(
        passed=len(errors) == 0,
        errors=errors,
        quote_scores=quote_scores,
        article_checks=article_checks,
        recital_checks=recital_checks,
    )
