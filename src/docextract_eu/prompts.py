"""Shared prompt templates used across distillation, training, and evaluation."""

from __future__ import annotations

import json

from docextract_eu.schema import DocumentChunk, ExtractionResult
from docextract_eu.taxonomy import render_taxonomy_prompt

PROMPT_VERSION = "v2"


def build_system_prompt() -> str:
    """Return the system instruction shared by all models and baselines."""
    schema_json = json.dumps(ExtractionResult.model_json_schema(), indent=2)
    taxonomy_block = render_taxonomy_prompt()
    return (
        "You are DocExtract-EU, an expert assistant for structured extraction and concise "
        "summarisation of EU and Dutch regulatory documents.\n\n"
        "Rules:\n"
        "1. Return strictly valid JSON matching the schema below. Do not include markdown fences "
        "or prose outside the JSON object.\n"
        "2. Match the source language for free-text fields: if language is 'nl', write value, "
        "executive_bullets, and open_questions in Dutch. If language is 'en', write them in "
        "English. Always keep field_name and enum values in canonical English.\n"
        "3. Every evidence.quote must be copied verbatim from the source text in its original "
        "language. Never paraphrase or invent quotes.\n"
        "4. Populate evidence.article and evidence.recital only when explicitly present in the "
        "source text; otherwise set them to null.\n"
        "5. Set document.effective_date to ISO YYYY-MM-DD only when explicitly stated in the "
        "source text; otherwise set it to null.\n"
        "6. Only use field_name values from the canonical taxonomy below.\n"
        "7. Choose document.applicability_status accurately from in_force, "
        "adopted_not_yet_applicable, draft_or_consultation, superseded, guidance_non_binding, "
        "or unknown. Whenever document.applicability_status is 'draft_or_consultation', you MUST "
        "set needs_human_review to true on every extracted field and capture draft or "
        "consultation uncertainties in open_questions. Whenever any field has status "
        "'ambiguous' or depends on unspecified national implementing rules, you MUST set "
        "needs_human_review to true on that field and note the follow-up in open_questions.\n"
        "8. If the source text is purely procedural, a table of contents, or contains no rule "
        "matching the canonical taxonomy, return an empty fields list (\"fields\": []) and "
        "summarise the section's role in executive_bullets instead of forcing irrelevant "
        "fields.\n\n"
        f"Canonical field taxonomy:\n{taxonomy_block}\n\n"
        f"JSON schema:\n{schema_json}"
    )


def build_user_prompt(chunk: DocumentChunk) -> str:
    """Build the user message containing document context and source text."""
    header = (
        f"Title: {chunk.title}\n"
        f"Document type: {chunk.doc_type}\n"
        f"Language: {chunk.language}\n"
    )
    if chunk.section_heading:
        header += f"Section: {chunk.section_heading}\n"
    return f"{header}\nSource text:\n{chunk.text}"


def build_messages(chunk: DocumentChunk) -> list[dict[str, str]]:
    """Build chat messages in standard role/content format."""
    return [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": build_user_prompt(chunk)},
    ]
