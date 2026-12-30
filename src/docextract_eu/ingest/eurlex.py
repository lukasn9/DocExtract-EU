"""EUR-Lex HTML parser and HTTP fetcher for EU primary regulatory acts."""

from __future__ import annotations

import re

import httpx
from bs4 import BeautifulSoup, NavigableString, Tag

from docextract_eu.ingest.base import SourceDescriptor, build_source_document, normalize_whitespace
from docextract_eu.schema import SourceDocument

_USER_AGENT = "DocExtract-EU/0.1 (regulatory research ingestion)"
_WHITESPACE_RE = re.compile(r"\s+")
_BR_SENTINEL = "\ue000"
_STRIP_TAGS = (
    "script",
    "style",
    "nav",
    "header",
    "footer",
    "noscript",
    "svg",
    "form",
    "button",
    "iframe",
)
_BLOCK_TAGS = frozenset(
    {
        "article",
        "aside",
        "blockquote",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "main",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tbody",
        "tfoot",
        "thead",
        "tr",
        "ul",
    }
)


def _eurlex_url(celex: str, language: str) -> str:
    return f"https://eur-lex.europa.eu/legal-content/{language.upper()}/TXT/HTML/?uri=CELEX:{celex}"


EURLEX_SOURCES: list[SourceDescriptor] = [
    SourceDescriptor(
        doc_id="eurlex_32016R0679_en",
        doc_family_id="gdpr",
        title="General Data Protection Regulation (GDPR) - Regulation (EU) 2016/679",
        source_name="eur-lex",
        source_url=_eurlex_url("32016R0679", "en"),
        doc_type="regulation",
        language="en",
        published_date="2016-04-27",
    ),
    SourceDescriptor(
        doc_id="eurlex_32016R0679_nl",
        doc_family_id="gdpr",
        title="Algemene verordening gegevensbescherming (AVG) - Verordening (EU) 2016/679",
        source_name="eur-lex",
        source_url=_eurlex_url("32016R0679", "nl"),
        doc_type="regulation",
        language="nl",
        published_date="2016-04-27",
    ),
    SourceDescriptor(
        doc_id="eurlex_32024R1689_en",
        doc_family_id="ai_act",
        title="Artificial Intelligence Act (AI Act) - Regulation (EU) 2024/1689",
        source_name="eur-lex",
        source_url=_eurlex_url("32024R1689", "en"),
        doc_type="regulation",
        language="en",
        published_date="2024-06-13",
    ),
    SourceDescriptor(
        doc_id="eurlex_32024R1689_nl",
        doc_family_id="ai_act",
        title="Verordening kunstmatige intelligentie (AI-verordening) - Verordening (EU) 2024/1689",
        source_name="eur-lex",
        source_url=_eurlex_url("32024R1689", "nl"),
        doc_type="regulation",
        language="nl",
        published_date="2024-06-13",
    ),
    SourceDescriptor(
        doc_id="eurlex_32022L2555_en",
        doc_family_id="nis2",
        title="NIS2 Directive - Directive (EU) 2022/2555",
        source_name="eur-lex",
        source_url=_eurlex_url("32022L2555", "en"),
        doc_type="directive",
        language="en",
        published_date="2022-12-14",
    ),
    SourceDescriptor(
        doc_id="eurlex_32022L2555_nl",
        doc_family_id="nis2",
        title="NIS2-richtlijn - Richtlijn (EU) 2022/2555",
        source_name="eur-lex",
        source_url=_eurlex_url("32022L2555", "nl"),
        doc_type="directive",
        language="nl",
        published_date="2022-12-14",
    ),
    SourceDescriptor(
        doc_id="eurlex_32022R2554_en",
        doc_family_id="dora",
        title="Digital Operational Resilience Act (DORA) - Regulation (EU) 2022/2554",
        source_name="eur-lex",
        source_url=_eurlex_url("32022R2554", "en"),
        doc_type="regulation",
        language="en",
        published_date="2022-12-14",
    ),
    SourceDescriptor(
        doc_id="eurlex_32022R2554_nl",
        doc_family_id="dora",
        title="Verordening digitale operationele weerbaarheid (DORA) - Verordening (EU) 2022/2554",
        source_name="eur-lex",
        source_url=_eurlex_url("32022R2554", "nl"),
        doc_type="regulation",
        language="nl",
        published_date="2022-12-14",
    ),
]


def _clean_line(text: str) -> str:
    normalised = text.replace("\u00a0", " ")
    return _WHITESPACE_RE.sub(" ", normalised).strip()


def _extract_inline_text(node: Tag | NavigableString) -> str:
    if isinstance(node, NavigableString):
        return str(node)
    if node.name == "br":
        return _BR_SENTINEL
    return "".join(_extract_inline_text(child) for child in node.children)


def _extract_table_row(row: Tag) -> list[str]:
    cells = [cell for cell in row.find_all(["th", "td"], recursive=False)]
    if not cells:
        return []
    parts = [_clean_line(_extract_inline_text(cell).replace(_BR_SENTINEL, " ")) for cell in cells]
    joined = " ".join(part for part in parts if part)
    return [joined] if joined else []


def _collect_blocks(node: Tag, blocks: list[str]) -> None:
    if node.name == "tr":
        blocks.extend(_extract_table_row(node))
        return

    inline_buffer: list[str] = []

    def flush_inline() -> None:
        if not inline_buffer:
            return
        raw = "".join(inline_buffer)
        inline_buffer.clear()
        for line in raw.split(_BR_SENTINEL):
            cleaned = _clean_line(line)
            if cleaned:
                blocks.append(cleaned)

    for child in node.children:
        if isinstance(child, Tag):
            if child.name in _BLOCK_TAGS:
                flush_inline()
                _collect_blocks(child, blocks)
            else:
                inline_buffer.append(_extract_inline_text(child))
        elif isinstance(child, NavigableString):
            inline_buffer.append(str(child))

    flush_inline()


def _strip_boilerplate(soup: BeautifulSoup) -> None:
    for tag in soup.find_all(_STRIP_TAGS):
        tag.decompose()
    for tag in soup.find_all(attrs={"aria-hidden": "true"}):
        tag.decompose()


def parse_eurlex_html(
    html: str,
    desc: SourceDescriptor,
    retrieved_at: str | None = None,
) -> SourceDocument:
    """Parse EUR-Lex HTML into a validated SourceDocument preserving article and recital labels."""
    soup = BeautifulSoup(html, "lxml")
    _strip_boilerplate(soup)

    root = (
        soup.find(id="document1")
        or soup.find(id="textTabContent")
        or soup.find("main")
        or soup.body
        or soup
    )

    blocks: list[str] = []
    _collect_blocks(root, blocks)
    raw_text = normalize_whitespace("\n\n".join(blocks))
    if not raw_text:
        raise ValueError(f"No extractable text found in EUR-Lex HTML for {desc.doc_id}")

    return build_source_document(desc, raw_text, retrieved_at=retrieved_at)


def fetch_eurlex_document(
    desc: SourceDescriptor,
    client: httpx.Client | None = None,
    timeout: float = 30.0,
) -> SourceDocument:
    """Fetch an EUR-Lex document over HTTP and return its parsed SourceDocument."""
    headers = {"User-Agent": _USER_AGENT}
    if client is not None:
        response = client.get(
            desc.source_url,
            headers=headers,
            timeout=timeout,
            follow_redirects=True,
        )
        response.raise_for_status()
        return parse_eurlex_html(response.text, desc)

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as session:
        response = session.get(desc.source_url)
        response.raise_for_status()
        return parse_eurlex_html(response.text, desc)
