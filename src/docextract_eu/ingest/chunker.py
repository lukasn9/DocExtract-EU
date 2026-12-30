"""Section-aware document chunker for English and Dutch regulatory texts."""

from __future__ import annotations

import re

from docextract_eu.ingest.base import estimate_tokens, normalize_whitespace, sha256_text
from docextract_eu.schema import DocumentChunk, SourceDocument

_MARKDOWN_PREFIX_RE = re.compile(r"^#{1,6}\s+")
_HEADING_PREFIX_RE = re.compile(
    r"^(?:#{1,6}\s+)?"
    r"(?P<kw>(?i:Chapter|Section|Article|Hoofdstuk|Afdeling|Artikel|Recital|Overweging))"
    r"\s+(?P<num>\(?\d+[a-zA-Z]?(?:[.\-]\d+[a-zA-Z]?)*(?:\([0-9a-zA-Z]+\))*\)?|[IVXLCDM]+\b)"
    r"(?P<rest>.*)$"
)
_HEADING_PUNCTUATION = frozenset(":.-\u2013\u2014(")


def _match_heading(line: str) -> str | None:
    stripped = line.strip()
    if not stripped:
        return None
    match = _HEADING_PREFIX_RE.match(stripped)
    if not match:
        return None
    rest = match.group("rest").strip()
    if len(rest) > 120:
        return None
    if rest and rest[0] not in _HEADING_PUNCTUATION and not rest[0].isupper():
        return None
    return _MARKDOWN_PREFIX_RE.sub("", stripped)


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current_heading = ""
    current_lines: list[str] = []

    for line in text.split("\n"):
        heading = _match_heading(line)
        if heading is not None:
            if any(item.strip() for item in current_lines):
                sections.append((current_heading, normalize_whitespace("\n".join(current_lines))))
            current_heading = heading
            current_lines = [line]
        else:
            current_lines.append(line)

    if any(item.strip() for item in current_lines):
        sections.append((current_heading, normalize_whitespace("\n".join(current_lines))))

    return sections


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_long_unit(unit: str, max_tokens: int, separator: str) -> list[str]:
    if estimate_tokens(unit) <= max_tokens:
        return [unit]

    words = unit.split()
    chunks: list[str] = []
    buffer: list[str] = []
    for word in words:
        candidate = " ".join([*buffer, word])
        if buffer and estimate_tokens(candidate) > max_tokens:
            chunks.append(" ".join(buffer))
            buffer = [word]
        else:
            buffer.append(word)
    if buffer:
        chunks.append(" ".join(buffer))
    return chunks


def _split_oversized_paragraph(paragraph: str, max_tokens: int) -> list[str]:
    if estimate_tokens(paragraph) <= max_tokens:
        return [paragraph]

    lines = [line.strip() for line in paragraph.split("\n") if line.strip()]
    units: list[str] = []
    if len(lines) > 1:
        for line in lines:
            if estimate_tokens(line) <= max_tokens:
                units.append(line)
            else:
                units.extend(_split_oversized_paragraph(line, max_tokens))
    else:
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
        if len(sentences) > 1:
            for sentence in sentences:
                units.extend(_split_long_unit(sentence, max_tokens, " "))
        else:
            units.extend(_split_long_unit(paragraph, max_tokens, " "))

    parts: list[str] = []
    buffer: list[str] = []
    joiner = "\n" if len(lines) > 1 else " "
    for unit in units:
        candidate = joiner.join([*buffer, unit])
        if buffer and estimate_tokens(candidate) > max_tokens:
            parts.append(joiner.join(buffer))
            buffer = [unit]
        else:
            buffer.append(unit)
    if buffer:
        parts.append(joiner.join(buffer))
    return parts


def _split_oversized_section(
    heading: str,
    text: str,
    max_tokens: int,
) -> list[tuple[str, str]]:
    if estimate_tokens(text) <= max_tokens:
        return [(heading, text)]

    raw_paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
    paragraphs: list[str] = []
    for paragraph in raw_paragraphs:
        paragraphs.extend(_split_oversized_paragraph(paragraph, max_tokens))

    parts: list[tuple[str, str]] = []
    buffer: list[str] = []

    for paragraph in paragraphs:
        candidate = "\n\n".join([*buffer, paragraph])
        if buffer and estimate_tokens(candidate) > max_tokens:
            parts.append((heading, "\n\n".join(buffer)))
            buffer = [paragraph]
        else:
            buffer.append(paragraph)

    if buffer:
        parts.append((heading, "\n\n".join(buffer)))

    return parts


def _format_merged_heading(first_heading: str, last_heading: str) -> str:
    if not first_heading:
        return last_heading
    if not last_heading or first_heading == last_heading:
        return first_heading
    return f"{first_heading} - {last_heading}"


def _merge_small_sections(
    sections: list[tuple[str, str]],
    min_tokens: int,
    max_tokens: int,
) -> list[tuple[str, str]]:
    if not sections:
        return []

    merged: list[tuple[str, str, str]] = []
    first_heading, text = sections[0]
    last_heading = first_heading

    for next_heading, next_text in sections[1:]:
        combined = f"{text}\n\n{next_text}"
        if estimate_tokens(text) < min_tokens and estimate_tokens(combined) <= max_tokens:
            text = combined
            if not first_heading:
                first_heading = next_heading
            if next_heading:
                last_heading = next_heading
        else:
            merged.append((first_heading, last_heading, text))
            first_heading = next_heading
            last_heading = next_heading
            text = next_text

    merged.append((first_heading, last_heading, text))

    if len(merged) >= 2 and estimate_tokens(merged[-1][2]) < min_tokens:
        prev_first, prev_last, prev_text = merged[-2]
        tail_first, tail_last, tail_text = merged[-1]
        combined = f"{prev_text}\n\n{tail_text}"
        if estimate_tokens(combined) <= max_tokens:
            merged[-2] = (
                prev_first or tail_first,
                tail_last or prev_last,
                combined,
            )
            merged.pop()

    return [(_format_merged_heading(first, last), body) for first, last, body in merged]


def chunk_document(
    doc: SourceDocument,
    min_tokens: int = 400,
    max_tokens: int = 5000,
) -> list[DocumentChunk]:
    """Split a SourceDocument into section-aware chunks bounded by approximate token counts."""
    if min_tokens < 0:
        raise ValueError("min_tokens must be non-negative")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")

    effective_min = min(min_tokens, max_tokens)
    normalised = normalize_whitespace(doc.raw_text)
    if not normalised:
        return []

    raw_sections = _split_into_sections(normalised)
    bounded_sections: list[tuple[str, str]] = []
    for heading, body in raw_sections:
        bounded_sections.extend(_split_oversized_section(heading, body, max_tokens))

    final_sections = _merge_small_sections(bounded_sections, effective_min, max_tokens)

    return [
        DocumentChunk(
            chunk_id=f"{doc.doc_id}__c{idx:03d}",
            doc_id=doc.doc_id,
            doc_family_id=doc.doc_family_id,
            title=doc.title,
            doc_type=doc.doc_type,
            language=doc.language,
            section_heading=heading,
            text=body,
            char_count=len(body),
            approx_tokens=estimate_tokens(body),
            sha256=sha256_text(body),
        )
        for idx, (heading, body) in enumerate(final_sections)
    ]
