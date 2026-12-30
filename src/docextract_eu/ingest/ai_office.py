"""EU AI Office guidance HTML and PDF ingestion helpers."""

from __future__ import annotations

import re
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from docextract_eu.ingest.base import SourceDescriptor, build_source_document
from docextract_eu.ingest.edpb import _extract_clean_html_text, extract_pdf_text
from docextract_eu.schema import SourceDocument

_USER_AGENT = "DocExtract-EU/0.1 (regulatory research ingestion)"
_AI_OFFICE_BOILERPLATE_RE = re.compile(
    r"(?:cookie|consent[-_]?banner|breadcrumb|skip[-_]?link|social|share|"
    r"pagination|pager|sidebar|feedback|newsletter)",
    re.IGNORECASE,
)
_AI_OFFICE_MAIN_SELECTORS = (
    "main",
    "[role='main']",
    "article",
    "#main-content",
    ".ecl-page-header",
)

AI_OFFICE_SOURCES: list[SourceDescriptor] = [
    SourceDescriptor(
        doc_id="ai-office-prohibited-practices-en",
        doc_family_id="ai-office-prohibited-practices",
        title="EU AI Office Guidelines on Prohibited AI Practices (AI Act)",
        source_name="EU AI Office",
        source_url="https://digital-strategy.ec.europa.eu/en/library/commission-publishes-guidelines-prohibited-artificial-intelligence-ai-practices-defined-ai-act",
        doc_type="ai_office_guidance",
        language="en",
        published_date="2025-02-04",
    ),
    SourceDescriptor(
        doc_id="ai-office-ai-system-definition-en",
        doc_family_id="ai-office-ai-system-definition",
        title="EU AI Office Guidelines on the AI System Definition (AI Act)",
        source_name="EU AI Office",
        source_url="https://digital-strategy.ec.europa.eu/en/library/commission-publishes-guidelines-ai-system-definition-facilitate-first-ai-acts-rules-application",
        doc_type="ai_office_guidance",
        language="en",
        published_date="2025-02-06",
    ),
    SourceDescriptor(
        doc_id="ai-office-gpai-code-of-practice-en",
        doc_family_id="ai-office-gpai-code-of-practice",
        title="EU AI Office General-Purpose AI Code of Practice",
        source_name="EU AI Office",
        source_url="https://digital-strategy.ec.europa.eu/en/policies/contents-code-gpai",
        doc_type="ai_office_guidance",
        language="en",
        published_date=None,
    ),
]


def parse_ai_office_html(
    html: str,
    desc: SourceDescriptor,
    retrieved_at: str | None = None,
) -> SourceDocument:
    """Parse an EU AI Office HTML page into a validated SourceDocument."""
    text = _extract_clean_html_text(
        html=html,
        boilerplate_re=_AI_OFFICE_BOILERPLATE_RE,
        main_selectors=_AI_OFFICE_MAIN_SELECTORS,
    )
    return build_source_document(desc=desc, raw_text=text, retrieved_at=retrieved_at)


def parse_ai_office_pdf(
    pdf_bytes: bytes,
    desc: SourceDescriptor,
    retrieved_at: str | None = None,
) -> SourceDocument:
    """Parse an EU AI Office PDF document into a validated SourceDocument."""
    text = extract_pdf_text(pdf_bytes, strip_repeating_lines=True)
    return build_source_document(desc=desc, raw_text=text, retrieved_at=retrieved_at)


def _find_ai_office_pdf_urls(html: str, base_url: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    english_candidates: list[str] = []
    other_candidates: list[str] = []

    for tag in soup.find_all("a", href=True):
        href = str(tag.get("href", "")).strip()
        if not href:
            continue
        lowered = href.lower()
        if (
            ".pdf" not in lowered
            and "document/download" not in lowered
            and "newsroom/dae/redirection/document/" not in lowered
        ):
            continue
        full_url = urljoin(base_url, href)
        if "ec.europa.eu" not in full_url.lower():
            continue
        if full_url in english_candidates or full_url in other_candidates:
            continue

        context_text = tag.get_text(" ", strip=True)
        if tag.parent is not None and len(tag.parent.find_all("a", href=True)) == 1:
            context_text = f"{context_text} {tag.parent.get_text(' ', strip=True)}"

        if "english" in context_text.lower() or "(en)" in context_text.lower():
            english_candidates.append(full_url)
        else:
            other_candidates.append(full_url)

    return [*english_candidates, *other_candidates]


def fetch_ai_office_document(
    desc: SourceDescriptor,
    client: httpx.Client | None = None,
    timeout: float = 30.0,
) -> SourceDocument:
    """Fetch an EU AI Office publication, preferring linked English PDFs when available."""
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
            return parse_ai_office_pdf(response.content, desc)

        for pdf_url in _find_ai_office_pdf_urls(response.text, str(response.url))[:5]:
            pdf_resp = session.get(
                pdf_url,
                headers=headers,
                timeout=timeout,
                follow_redirects=True,
            )
            if pdf_resp.status_code == 200 and pdf_resp.content[:4] == b"%PDF":
                return parse_ai_office_pdf(pdf_resp.content, desc)
        return parse_ai_office_html(response.text, desc)

    if client is not None:
        return _get(client)

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as session:
        return _get(session)
