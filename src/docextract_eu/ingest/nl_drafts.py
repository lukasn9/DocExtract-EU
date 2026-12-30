"""Dutch parliamentary draft bills (Kamerstukken) ingestion helpers."""

from __future__ import annotations

import re

import httpx
from bs4 import BeautifulSoup, Tag

from docextract_eu.ingest.base import (
    SourceDescriptor,
    build_source_document,
    normalize_whitespace,
)
from docextract_eu.ingest.edpb import _extract_clean_html_text
from docextract_eu.schema import SourceDocument

_USER_AGENT = "DocExtract-EU/0.1 (regulatory research ingestion)"
_XML_STRIP_TAGS = ("metadata", "meta-data", "brondata", "extref-lijst", "bibliografische-gegevens")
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
        source_url="https://zoek.officielebekendmakingen.nl/kst-36264-2.xml",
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
        source_url="https://zoek.officielebekendmakingen.nl/kst-36264-3.xml",
        doc_type="national_statute",
        language="nl",
        published_date="2022-11-30",
    ),
    SourceDescriptor(
        doc_id="nl-draft-kst-36764-2",
        doc_family_id="nl-cyberbeveiligingswet-draft",
        title="Concept / Voorstel van wet: Cyberbeveiligingswet (Kamerstuk 36764-2)",
        source_name="officielebekendmakingen.nl",
        source_url="https://zoek.officielebekendmakingen.nl/kst-36764-2.xml",
        doc_type="national_statute",
        language="nl",
        published_date=None,
    ),
    SourceDescriptor(
        doc_id="nl-draft-kst-36531-2",
        doc_family_id="nl-uitvoeringswet-dsa-draft",
        title=(
            "Concept / Voorstel van wet: Uitvoeringswet digitaledienstenverordening "
            "(Kamerstuk 36531-2)"
        ),
        source_name="officielebekendmakingen.nl",
        source_url="https://zoek.officielebekendmakingen.nl/kst-36531-2.xml",
        doc_type="national_statute",
        language="nl",
        published_date=None,
    ),
]


def _is_officiele_publicatie_xml(markup: str) -> bool:
    cleaned = markup.lstrip("\ufeff").lstrip()
    lowered = cleaned[:600].lower()
    if "<html" in lowered:
        return False
    return lowered.startswith("<?xml") or "<officiele-publicatie" in lowered


def _extract_xml_blocks(xml_text: str) -> str:
    cleaned = xml_text.lstrip("\ufeff")
    soup = BeautifulSoup(cleaned, "xml")
    for tag in soup.find_all(_XML_STRIP_TAGS):
        tag.decompose()
    root: Tag | BeautifulSoup = (
        soup.find("kamerstuk")
        or soup.find("wettekst")
        or soup.find("memorie-van-toelichting")
        or soup.find("officiele-publicatie")
        or soup
    )
    block_names = {"kop", "titel", "al", "intitule"}
    blocks: list[str] = []
    for tag in root.find_all(block_names):
        if tag.find_parent(block_names) is not None:
            continue
        text = " ".join(tag.get_text(" ", strip=True).split())
        if text:
            blocks.append(text)
    if not blocks:
        raw = " ".join(root.get_text(" ", strip=True).split())
        return normalize_whitespace(raw)
    return normalize_whitespace("\n\n".join(blocks))


def parse_nl_draft_html(
    html: str,
    desc: SourceDescriptor,
    retrieved_at: str | None = None,
) -> SourceDocument:
    """Parse a Dutch Kamerstukken XML or HTML page into a validated SourceDocument."""
    if _is_officiele_publicatie_xml(html):
        text = _extract_xml_blocks(html)
    else:
        text = _extract_clean_html_text(
            html=html,
            boilerplate_re=_NL_DRAFT_BOILERPLATE_RE,
            main_selectors=_NL_DRAFT_MAIN_SELECTORS,
        )
    if not text:
        raise ValueError(f"No extractable text found in NL draft markup for {desc.doc_id}")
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
