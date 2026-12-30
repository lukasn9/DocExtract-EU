"""Autoriteit Persoonsgegevens (AP) HTML and PDF ingestion helpers."""

from __future__ import annotations

import re
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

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

_USER_AGENT = "DocExtract-EU/0.1 (regulatory research ingestion)"

AP_SEED_SOURCES: list[SourceDescriptor] = [
    SourceDescriptor(
        doc_id="ap-nl-guidance-grondslagen-avg",
        doc_family_id="ap-nl-guidance-grondslagen-avg",
        title="Grondslagen AVG uitgelegd",
        source_name="Autoriteit Persoonsgegevens",
        source_url="https://www.autoriteitpersoonsgegevens.nl/themas/basis-avg/avg-algemeen/grondslagen-avg-uitgelegd",
        doc_type="dpa_guidance",
        language="nl",
        published_date=None,
    ),
    SourceDescriptor(
        doc_id="ap-nl-guidance-belangrijkste-regels",
        doc_family_id="ap-nl-guidance-belangrijkste-regels",
        title="De AVG: de belangrijkste regels",
        source_name="Autoriteit Persoonsgegevens",
        source_url="https://www.autoriteitpersoonsgegevens.nl/themas/basis-avg/de-avg-de-belangrijkste-regels",
        doc_type="dpa_guidance",
        language="nl",
        published_date=None,
    ),
    SourceDescriptor(
        doc_id="ap-nl-guidance-privacyrechten",
        doc_family_id="ap-nl-guidance-privacyrechten",
        title="Privacyrechten onder de AVG",
        source_name="Autoriteit Persoonsgegevens",
        source_url="https://www.autoriteitpersoonsgegevens.nl/themas/basis-avg/privacyrechten-avg",
        doc_type="dpa_guidance",
        language="nl",
        published_date=None,
    ),
    SourceDescriptor(
        doc_id="ap-nl-guidance-ai-in-de-klas",
        doc_family_id="ap-nl-guidance-ai-in-de-klas",
        title="AP: AI in de klas mag, maar niet op deze manier",
        source_name="Autoriteit Persoonsgegevens",
        source_url="https://www.autoriteitpersoonsgegevens.nl/documenten/ap-ai-in-de-klas-mag-maar-niet-op-deze-manier",
        doc_type="dpa_guidance",
        language="nl",
        published_date=None,
    ),
    SourceDescriptor(
        doc_id="ap-nl-guidance-fria-pilot",
        doc_family_id="ap-nl-guidance-fria-pilot",
        title="Eerste voortgangsrapportage FRIA-pilot",
        source_name="Autoriteit Persoonsgegevens",
        source_url="https://www.autoriteitpersoonsgegevens.nl/documenten/eerste-voortgangsrapportage-fria-pilot",
        doc_type="dpa_guidance",
        language="nl",
        published_date=None,
    ),
    SourceDescriptor(
        doc_id="ap-nl-draft-review-beveiligen-personen",
        doc_family_id="ap-nl-draft-review-beveiligen-personen",
        title="Wetgevingstoets (concept): wetsvoorstel beveiligen van personen",
        source_name="Autoriteit Persoonsgegevens",
        source_url="https://www.autoriteitpersoonsgegevens.nl/documenten/wetgevingstoets-concept-voor-wetsvoorstel-beveiligen-van-personen",
        doc_type="dpa_guidance",
        language="nl",
        published_date=None,
    ),
    SourceDescriptor(
        doc_id="ap-nl-enforcement-gemeente-dordrecht",
        doc_family_id="ap-nl-enforcement-gemeente-dordrecht",
        title="Onderzoek gemeente Dordrecht (Autoriteit Persoonsgegevens)",
        source_name="Autoriteit Persoonsgegevens",
        source_url="https://www.autoriteitpersoonsgegevens.nl/documenten/onderzoek-gemeente-dordrecht",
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


def _find_ap_pdf_url(html: str, base_url: str) -> str | None:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all("a", href=True):
        href = str(tag.get("href", "")).strip()
        if not href or ".pdf" not in href.lower():
            continue
        full_url = urljoin(base_url, href)
        if "autoriteitpersoonsgegevens.nl" in full_url.lower() or href.startswith("/"):
            return full_url
    return None


def fetch_ap_document(
    desc: SourceDescriptor,
    client: httpx.Client | None = None,
    timeout: float = 30.0,
) -> SourceDocument:
    """Fetch an Autoriteit Persoonsgegevens document, preferring linked PDFs when present."""
    headers = {"User-Agent": _USER_AGENT}

    def _get(session: httpx.Client) -> SourceDocument:
        response = session.get(
            desc.source_url,
            headers=headers,
            timeout=timeout,
            follow_redirects=True,
        )
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").lower()
        if "application/pdf" in content_type or desc.source_url.lower().endswith(".pdf"):
            return parse_ap_pdf(response.content, desc)

        pdf_url = _find_ap_pdf_url(response.text, str(response.url))
        if pdf_url:
            pdf_resp = session.get(
                pdf_url,
                headers=headers,
                timeout=timeout,
                follow_redirects=True,
            )
            if pdf_resp.status_code == 200 and pdf_resp.content[:4] == b"%PDF":
                return parse_ap_pdf(pdf_resp.content, desc)
        return parse_ap_html(response.text, desc)

    if client is not None:
        return _get(client)

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as session:
        return _get(session)
