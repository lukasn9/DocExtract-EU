"""Autoriteit Persoonsgegevens (AP) HTML and PDF ingestion helpers."""

from __future__ import annotations

import re

from docextract_eu.ingest.base import SourceDescriptor, build_source_document
from docextract_eu.ingest.edpb import _extract_clean_html_text, extract_pdf_text
from docextract_eu.schema import SourceDocument

_AP_BOILERPLATE_RE = re.compile(
    r"(?:cookie|koekje|consent[-_]?banner|breadcrumb|skip[-_]?link|social|share|"
    r"pagination|pager|sidebar|feedback|newsletter|nieuwsbrief)",
    re.IGNORECASE,
)
_AP_MAIN_SELECTORS = (
    "main",
    "[role='main']",
    "article",
    "#main-content",
    ".main-content",
    ".article-content",
)

AP_SEED_SOURCES: list[SourceDescriptor] = [
    SourceDescriptor(
        doc_id="ap-nl-guidance-grondslagen-avg",
        doc_family_id="ap-nl-guidance-grondslagen-avg",
        title="Grondslagen voor verwerking van persoonsgegevens",
        source_name="Autoriteit Persoonsgegevens",
        source_url="https://www.autoriteitpersoonsgegevens.nl/themas/basis-avg/privacy-en-persoonsgegevens/grondslagen-voor-verwerking",
        doc_type="dpa_guidance",
        language="nl",
        published_date=None,
    ),
    SourceDescriptor(
        doc_id="ap-nl-guidance-dpia",
        doc_family_id="ap-nl-guidance-dpia",
        title="Data protection impact assessment (DPIA)",
        source_name="Autoriteit Persoonsgegevens",
        source_url="https://www.autoriteitpersoonsgegevens.nl/themas/basis-avg/privacy-en-persoonsgegevens/data-protection-impact-assessment-dpia",
        doc_type="dpa_guidance",
        language="nl",
        published_date=None,
    ),
    SourceDescriptor(
        doc_id="ap-nl-guidance-algoritmes-ai",
        doc_family_id="ap-nl-guidance-algoritmes-ai",
        title="Algoritmes en AI",
        source_name="Autoriteit Persoonsgegevens",
        source_url="https://www.autoriteitpersoonsgegevens.nl/themas/algoritmes-en-ai",
        doc_type="dpa_guidance",
        language="nl",
        published_date=None,
    ),
    SourceDescriptor(
        doc_id="ap-nl-enforcement-boetebesluiten",
        doc_family_id="ap-nl-enforcement-boetebesluiten",
        title="Boetebesluiten Autoriteit Persoonsgegevens",
        source_name="Autoriteit Persoonsgegevens",
        source_url="https://www.autoriteitpersoonsgegevens.nl/themas/basis-avg/toezicht-en-handhaving/boetebesluiten",
        doc_type="dpa_enforcement_decision",
        language="nl",
        published_date=None,
    ),
]


def parse_ap_html(
    html: str,
    desc: SourceDescriptor,
    retrieved_at: str | None = None,
) -> SourceDocument:
    """Parse an Autoriteit Persoonsgegevens HTML page into a validated SourceDocument."""
    text = _extract_clean_html_text(
        html=html,
        boilerplate_re=_AP_BOILERPLATE_RE,
        main_selectors=_AP_MAIN_SELECTORS,
    )
    return build_source_document(desc=desc, raw_text=text, retrieved_at=retrieved_at)


def parse_ap_pdf(
    pdf_bytes: bytes,
    desc: SourceDescriptor,
    retrieved_at: str | None = None,
) -> SourceDocument:
    """Parse an Autoriteit Persoonsgegevens PDF document into a validated SourceDocument."""
    text = extract_pdf_text(pdf_bytes, strip_repeating_lines=True)
    return build_source_document(desc=desc, raw_text=text, retrieved_at=retrieved_at)
