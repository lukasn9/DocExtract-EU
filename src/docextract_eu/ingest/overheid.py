"""Wetten.overheid.nl HTML and BWB XML parser and HTTP fetcher for Dutch statutes."""

from __future__ import annotations

import re

import httpx
from bs4 import BeautifulSoup, NavigableString, Tag

from docextract_eu.ingest.base import SourceDescriptor, build_source_document, normalize_whitespace
from docextract_eu.schema import SourceDocument

_USER_AGENT = "DocExtract-EU/0.1 (regulatory research ingestion)"
_WHITESPACE_RE = re.compile(r"\s+")
_BR_SENTINEL = "\ue000"
_HTML_STRIP_TAGS = (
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
_HTML_STRIP_CLASSES = frozenset(
    {
        "sidebar",
        "breadcrumb",
        "broodkruimel",
        "article-toolbar",
        "tool-bar",
        "wetgeving-acties",
        "visually-hidden",
        "sr-only",
    }
)
_XML_STRIP_TAGS = (
    "meta-data",
    "metadata",
    "brondata",
    "extref-lijst",
    "wijzig-lijn",
)
_XML_STRUCT_TAGS = frozenset(
    {
        "hoofdstuk",
        "afdeling",
        "paragraaf",
        "sub-paragraaf",
        "artikel",
        "titeldeel",
        "boek",
    }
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

OVERHEID_SOURCES: list[SourceDescriptor] = [
    SourceDescriptor(
        doc_id="overheid_BWBR0040940_nl",
        doc_family_id="uavg",
        title="Uitvoeringswet Algemene verordening gegevensbescherming (UAVG)",
        source_name="wetten.overheid.nl",
        source_url="https://wetten.overheid.nl/BWBR0040940",
        doc_type="national_statute",
        language="nl",
        published_date="2018-05-16",
    ),
    SourceDescriptor(
        doc_id="overheid_BWBR0009950_nl",
        doc_family_id="telecommunicatiewet",
        title="Telecommunicatiewet",
        source_name="wetten.overheid.nl",
        source_url="https://wetten.overheid.nl/BWBR0009950",
        doc_type="national_statute",
        language="nl",
        published_date="1998-10-19",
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


def _is_bwb_xml(markup: str) -> bool:
    lowered = markup.lower()
    if "<html" in lowered:
        return False
    return any(
        marker in lowered
        for marker in ("<toestand", "<wettekst", "<wetgeving", "<wet-besluit", "<artikel")
    )


def _format_xml_kop(kop: Tag) -> str:
    label_tag = kop.find("label", recursive=False)
    nr_tag = kop.find("nr", recursive=False)
    titel_tag = kop.find("titel", recursive=False)

    label = _clean_line(label_tag.get_text(" ", strip=True)) if label_tag else ""
    nr = _clean_line(nr_tag.get_text(" ", strip=True)) if nr_tag else ""
    titel = _clean_line(titel_tag.get_text(" ", strip=True)) if titel_tag else ""

    head = " ".join(part for part in (label, nr) if part)
    if head and titel:
        return f"{head}. {titel}" if not head.endswith((".", ":")) else f"{head} {titel}"
    return head or titel


def _format_numbered_xml_block(label: str, paragraphs: list[str]) -> list[str]:
    if not paragraphs:
        return [label] if label else []
    if not label:
        return paragraphs
    prefix = label if label.endswith((".", ")", ":")) else f"{label}."
    return [f"{prefix} {paragraphs[0]}", *paragraphs[1:]]


def _collect_xml_blocks(node: Tag, blocks: list[str]) -> None:
    for child in node.children:
        if not isinstance(child, Tag):
            continue
        name = child.name.lower()
        if name in _XML_STRIP_TAGS:
            continue
        if name == "kop":
            heading = _format_xml_kop(child)
            if heading:
                blocks.append(heading)
            continue
        if name in {"intitule", "titel", "al"}:
            text = _clean_line(child.get_text(" ", strip=True))
            if text:
                blocks.append(text)
            continue
        if name == "lid":
            lidnr_tag = child.find("lidnr", recursive=False)
            lidnr = _clean_line(lidnr_tag.get_text(" ", strip=True)) if lidnr_tag else ""
            sub_blocks: list[str] = []
            for sub in child.children:
                if isinstance(sub, Tag) and sub.name.lower() != "lidnr":
                    if sub.name.lower() == "al":
                        text = _clean_line(sub.get_text(" ", strip=True))
                        if text:
                            sub_blocks.append(text)
                    else:
                        _collect_xml_blocks(sub, sub_blocks)
            blocks.extend(_format_numbered_xml_block(lidnr, sub_blocks))
            continue
        if name == "li":
            nr_tag = child.find("li.nr", recursive=False)
            nr = _clean_line(nr_tag.get_text(" ", strip=True)) if nr_tag else ""
            sub_blocks = []
            for sub in child.children:
                if isinstance(sub, Tag) and sub.name.lower() != "li.nr":
                    if sub.name.lower() == "al":
                        text = _clean_line(sub.get_text(" ", strip=True))
                        if text:
                            sub_blocks.append(text)
                    else:
                        _collect_xml_blocks(sub, sub_blocks)
            blocks.extend(_format_numbered_xml_block(nr, sub_blocks))
            continue
        if name in _XML_STRUCT_TAGS or name in {
            "toestand",
            "wetgeving",
            "wet-besluit",
            "wettekst",
            "lijst",
            "aanhef",
            "slotformulering",
            "circulaire.tekst",
            "tekst",
        }:
            _collect_xml_blocks(child, blocks)
            continue
        _collect_xml_blocks(child, blocks)


def _strip_html_boilerplate(soup: BeautifulSoup) -> None:
    for tag in soup.find_all(_HTML_STRIP_TAGS):
        tag.decompose()
    for tag in soup.find_all(attrs={"aria-hidden": "true"}):
        tag.decompose()
    for tag in list(soup.find_all(True)):
        if tag.attrs is None:
            continue
        classes = tag.get("class")
        if classes and any(cls in _HTML_STRIP_CLASSES for cls in classes):
            tag.decompose()


def _extract_table_row(row: Tag) -> list[str]:
    cells = row.find_all(["th", "td"], recursive=False)
    if not cells:
        return []
    parts = [_clean_line(_extract_inline_text(cell).replace(_BR_SENTINEL, " ")) for cell in cells]
    joined = " ".join(part for part in parts if part)
    return [joined] if joined else []


def _collect_html_blocks(node: Tag, blocks: list[str]) -> None:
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
                _collect_html_blocks(child, blocks)
            else:
                inline_buffer.append(_extract_inline_text(child))
        elif isinstance(child, NavigableString):
            inline_buffer.append(str(child))

    flush_inline()


def parse_overheid_html(
    html: str,
    desc: SourceDescriptor,
    retrieved_at: str | None = None,
) -> SourceDocument:
    """Parse Wetten.overheid.nl HTML or BWB XML into a validated SourceDocument."""
    blocks: list[str] = []
    if _is_bwb_xml(html):
        soup = BeautifulSoup(html, "xml")
        for tag in soup.find_all(_XML_STRIP_TAGS):
            tag.decompose()
        root = (
            soup.find("wettekst")
            or soup.find("wetgeving")
            or soup.find("toestand")
            or soup
        )
        _collect_xml_blocks(root, blocks)
    else:
        soup = BeautifulSoup(html, "lxml")
        _strip_html_boilerplate(soup)
        root = (
            soup.find(id="wetgeving")
            or soup.find(id="wettekst")
            or soup.find("main")
            or soup.find("article")
            or soup.body
            or soup
        )
        _collect_html_blocks(root, blocks)

    raw_text = normalize_whitespace("\n\n".join(blocks))
    if not raw_text:
        raise ValueError(f"No extractable text found in Overheid markup for {desc.doc_id}")

    return build_source_document(desc, raw_text, retrieved_at=retrieved_at)


def fetch_overheid_document(
    desc: SourceDescriptor,
    client: httpx.Client | None = None,
    timeout: float = 30.0,
) -> SourceDocument:
    """Fetch a Wetten.overheid.nl document over HTTP and return its parsed SourceDocument."""
    headers = {"User-Agent": _USER_AGENT}
    if client is not None:
        response = client.get(
            desc.source_url,
            headers=headers,
            timeout=timeout,
            follow_redirects=True,
        )
        response.raise_for_status()
        return parse_overheid_html(response.text, desc)

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as session:
        response = session.get(desc.source_url)
        response.raise_for_status()
        return parse_overheid_html(response.text, desc)
