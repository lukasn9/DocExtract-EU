"""Dutch parliamentary draft bills (Kamerstukken) ingestion helpers."""

from __future__ import annotations

import re

import httpx

from docextract_eu.ingest.base import SourceDescriptor, build_source_document
from docextract_eu.ingest.edpb import _extract_clean_html_text
from docextract_eu.schema import SourceDocument

_USER_AGENT = "DocExtract-EU/0.1 (regulatory research ingestion)"
_NL_DRAFT_BOILERPLATE_RE = re.compile(
    r"(?:cookie|koekje|consent[-_]?banner|breadcrumb|skip[-_]?link|social|share|"
    r"pagination|pager|sidebar|zoek|menu|broodkruimel)",
    re.IGNORECASE,
)
_NL_DRAFT_MAIN_SELECTORS = (
    "#main",
    "main",
    "[role='main']",
    "#inhoud",
    "article",
)

NL_DRAFT_SOURCES: list[SourceDescriptor] = [
    SourceDescriptor(
        doc_id="nl-draft-kst-36264-2",
        doc_family_id="nl-verzamelwet-gegevensbescherming-draft",
        title="Concept / Voorstel van wet: Verzamelwet gegevensbescherming (Kamerstuk 36264-2)",
        source_name="officielebekendmakingen.nl",
        source_url="https://zoek.officielebekendmakingen.nl/kst-36264-2.html",
        doc_type="national_statute",
        language="nl",
        published_date="2022-11-30",
    ),
    SourceDescriptor(
        doc_id="nl-draft-kst-36264-3",
        doc_family_id="nl-verzamelwet-gegevensbescherming-draft",
        title=(
            "Concept / Memorie van Toelichting: Verzamelwet gegevensbescherming "
            "(Kamerstuk 36264-3)"
        ),
        source_name="officielebekendmakingen.nl",
        source_url="https://zoek.officielebekendmakingen.nl/kst-36264-3.html",
        doc_type="national_statute",
        language="nl",
        published_date="2022-11-30",
    ),
    SourceDescriptor(
        doc_id="nl-draft-kst-36570-2",
        doc_family_id="nl-cyberbeveiligingswet-draft",
        title="Concept / Voorstel van wet: Kamerstuk 36570-2",
        source_name="officielebekendmakingen.nl",
        source_url="https://zoek.officielebekendmakingen.nl/kst-36570-2.html",
        doc_type="national_statute",
        language="nl",
        published_date=None,
    ),
]


def parse_nl_draft_html(
    html: str,
    desc: SourceDescriptor,
    retrieved_at: str | None = None,
) -> SourceDocument:
    """Parse a Dutch Kamerstukken draft HTML page into a validated SourceDocument."""
    text = _extract_clean_html_text(
        html=html,
        boilerplate_re=_NL_DRAFT_BOILERPLATE_RE,
        main_selectors=_NL_DRAFT_MAIN_SELECTORS,
    )
    return build_source_document(desc=desc, raw_text=text, retrieved_at=retrieved_at)


def fetch_nl_draft_document(
    desc: SourceDescriptor,
    client: httpx.Client | None = None,
    timeout: float = 30.0,
) -> SourceDocument:
    """Fetch a Dutch Kamerstukken draft bill over HTTP and parse it."""
    headers = {"User-Agent": _USER_AGENT}
    if client is not None:
        response = client.get(
            desc.source_url,
            headers=headers,
            timeout=timeout,
            follow_redirects=True,
        )
        response.raise_for_status()
        return parse_nl_draft_html(response.text, desc)

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as session:
        response = session.get(desc.source_url)
        response.raise_for_status()
        return parse_nl_draft_html(response.text, desc)
