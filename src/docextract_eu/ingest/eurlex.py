"""EUR-Lex HTML parser and HTTP fetcher for EU primary regulatory acts."""

from __future__ import annotations

import re
import warnings

import httpx
from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning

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


_CELLAR_LANG_MAP = {"en": "eng", "nl": "nld"}


def _eurlex_url(celex: str, language: str) -> str:
    return f"https://publications.europa.eu/resource/celex/{celex}"


def _pick_cellar_manifestation_url(html: str) -> str | None:
    soup = BeautifulSoup(html, "lxml")
    hrefs = [
        str(tag.get("href", "")).strip()
        for tag in soup.find_all("a", href=True)
        if str(tag.get("href", "")).strip().startswith("http")
    ]
    for href in hrefs:
        if href.rstrip("/").endswith("/DOC_1"):
            return href
    for href in hrefs:
        if "/DOC_" in href:
            return href
    return hrefs[0] if hrefs else None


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
    SourceDescriptor(
        doc_id="eurlex_32022R2065_en",
        doc_family_id="dsa",
        title="Digital Services Act (DSA) - Regulation (EU) 2022/2065",
        source_name="eur-lex",
        source_url=_eurlex_url("32022R2065", "en"),
        doc_type="regulation",
        language="en",
        published_date="2022-10-19",
    ),
    SourceDescriptor(
        doc_id="eurlex_32022R2065_nl",
        doc_family_id="dsa",
        title="Digitaledienstenverordening (DSA) - Verordening (EU) 2022/2065",
        source_name="eur-lex",
        source_url=_eurlex_url("32022R2065", "nl"),
        doc_type="regulation",
        language="nl",
        published_date="2022-10-19",
    ),
    SourceDescriptor(
        doc_id="eurlex_32022R1925_en",
        doc_family_id="dma",
        title="Digital Markets Act (DMA) - Regulation (EU) 2022/1925",
        source_name="eur-lex",
        source_url=_eurlex_url("32022R1925", "en"),
        doc_type="regulation",
        language="en",
        published_date="2022-09-14",
    ),
    SourceDescriptor(
        doc_id="eurlex_32022R1925_nl",
        doc_family_id="dma",
        title="Digitalemarktenverordening (DMA) - Verordening (EU) 2022/1925",
        source_name="eur-lex",
        source_url=_eurlex_url("32022R1925", "nl"),
        doc_type="regulation",
        language="nl",
        published_date="2022-09-14",
    ),
    SourceDescriptor(
        doc_id="eurlex_32023R2854_en",
        doc_family_id="data_act",
        title="Data Act - Regulation (EU) 2023/2854",
        source_name="eur-lex",
        source_url=_eurlex_url("32023R2854", "en"),
        doc_type="regulation",
        language="en",
        published_date="2023-12-13",
    ),
    SourceDescriptor(
        doc_id="eurlex_32023R2854_nl",
        doc_family_id="data_act",
        title="Dataverordening (Data Act) - Verordening (EU) 2023/2854",
        source_name="eur-lex",
        source_url=_eurlex_url("32023R2854", "nl"),
        doc_type="regulation",
        language="nl",
        published_date="2023-12-13",
    ),
    SourceDescriptor(
        doc_id="eurlex_32022R0868_en",
        doc_family_id="dga",
        title="Data Governance Act (DGA) - Regulation (EU) 2022/868",
        source_name="eur-lex",
        source_url=_eurlex_url("32022R0868", "en"),
        doc_type="regulation",
        language="en",
        published_date="2022-05-30",
    ),
    SourceDescriptor(
        doc_id="eurlex_32022R0868_nl",
        doc_family_id="dga",
        title="Datagovernanceverordening (DGA) - Verordening (EU) 2022/868",
        source_name="eur-lex",
        source_url=_eurlex_url("32022R0868", "nl"),
        doc_type="regulation",
        language="nl",
        published_date="2022-05-30",
    ),
    SourceDescriptor(
        doc_id="eurlex_32002L0058_en",
        doc_family_id="eprivacy_directive",
        title="ePrivacy Directive - Directive 2002/58/EC",
        source_name="eur-lex",
        source_url=_eurlex_url("32002L0058", "en"),
        doc_type="directive",
        language="en",
        published_date="2002-07-12",
    ),
    SourceDescriptor(
        doc_id="eurlex_32002L0058_nl",
        doc_family_id="eprivacy_directive",
        title="e-Privacyrichtlijn - Richtlijn 2002/58/EG",
        source_name="eur-lex",
        source_url=_eurlex_url("32002L0058", "nl"),
        doc_type="directive",
        language="nl",
        published_date="2002-07-12",
    ),
    SourceDescriptor(
        doc_id="eurlex_32016L0680_en",
        doc_family_id="led",
        title="Law Enforcement Directive (LED) - Directive (EU) 2016/680",
        source_name="eur-lex",
        source_url=_eurlex_url("32016L0680", "en"),
        doc_type="directive",
        language="en",
        published_date="2016-04-27",
    ),
    SourceDescriptor(
        doc_id="eurlex_32016L0680_nl",
        doc_family_id="led",
        title="Richtlijn gegevensbescherming bij rechtshandhaving - Richtlijn (EU) 2016/680",
        source_name="eur-lex",
        source_url=_eurlex_url("32016L0680", "nl"),
        doc_type="directive",
        language="nl",
        published_date="2016-04-27",
    ),
    SourceDescriptor(
        doc_id="eurlex_32024R2847_en",
        doc_family_id="cra",
        title="Cyber Resilience Act (CRA) - Regulation (EU) 2024/2847",
        source_name="eur-lex",
        source_url=_eurlex_url("32024R2847", "en"),
        doc_type="regulation",
        language="en",
        published_date="2024-10-23",
    ),
    SourceDescriptor(
        doc_id="eurlex_32024R2847_nl",
        doc_family_id="cra",
        title="Verordening cyberweerbaarheid (CRA) - Verordening (EU) 2024/2847",
        source_name="eur-lex",
        source_url=_eurlex_url("32024R2847", "nl"),
        doc_type="regulation",
        language="nl",
        published_date="2024-10-23",
    ),
    SourceDescriptor(
        doc_id="eurlex_32024R1183_en",
        doc_family_id="eidas2",
        title="European Digital Identity Framework (eIDAS 2.0) - Regulation (EU) 2024/1183",
        source_name="eur-lex",
        source_url=_eurlex_url("32024R1183", "en"),
        doc_type="regulation",
        language="en",
        published_date="2024-04-11",
    ),
    SourceDescriptor(
        doc_id="eurlex_32024R1183_nl",
        doc_family_id="eidas2",
        title="Europees kader voor digitale identiteit (eIDAS 2.0) - Verordening (EU) 2024/1183",
        source_name="eur-lex",
        source_url=_eurlex_url("32024R1183", "nl"),
        doc_type="regulation",
        language="nl",
        published_date="2024-04-11",
    ),
    SourceDescriptor(
        doc_id="eurlex_31995L0046_en",
        doc_family_id="dpd_1995_superseded",
        title="Data Protection Directive 95/46/EC (Superseded by GDPR)",
        source_name="eur-lex",
        source_url=_eurlex_url("31995L0046", "en"),
        doc_type="directive",
        language="en",
        published_date="1995-10-24",
    ),
    SourceDescriptor(
        doc_id="eurlex_31995L0046_nl",
        doc_family_id="dpd_1995_superseded",
        title="Richtlijn 95/46/EG gegevensbescherming (Ingetrokken / vervangen door AVG)",
        source_name="eur-lex",
        source_url=_eurlex_url("31995L0046", "nl"),
        doc_type="directive",
        language="nl",
        published_date="1995-10-24",
    ),
]

EURLEX_DRAFT_SOURCES: list[SourceDescriptor] = [
    SourceDescriptor(
        doc_id="eurlex_52017PC0010_en",
        doc_family_id="eprivacy_reg_proposal",
        title="Draft Proposal: ePrivacy Regulation - COM(2017) 10 final",
        source_name="eur-lex",
        source_url=_eurlex_url("52017PC0010", "en"),
        doc_type="regulation",
        language="en",
        published_date="2017-01-10",
    ),
    SourceDescriptor(
        doc_id="eurlex_52017PC0010_nl",
        doc_family_id="eprivacy_reg_proposal",
        title="Ontwerpvoorstel: e-Privacyverordening - COM(2017) 10 final",
        source_name="eur-lex",
        source_url=_eurlex_url("52017PC0010", "nl"),
        doc_type="regulation",
        language="nl",
        published_date="2017-01-10",
    ),
    SourceDescriptor(
        doc_id="eurlex_52023PC0348_en",
        doc_family_id="gdpr_procedural_proposal",
        title="Draft Proposal: GDPR Procedural Enforcement Regulation - COM(2023) 348 final",
        source_name="eur-lex",
        source_url=_eurlex_url("52023PC0348", "en"),
        doc_type="regulation",
        language="en",
        published_date="2023-07-04",
    ),
    SourceDescriptor(
        doc_id="eurlex_52023PC0348_nl",
        doc_family_id="gdpr_procedural_proposal",
        title="Ontwerpvoorstel: Verordening procedureregels AVG-handhaving - COM(2023) 348 final",
        source_name="eur-lex",
        source_url=_eurlex_url("52023PC0348", "nl"),
        doc_type="regulation",
        language="nl",
        published_date="2023-07-04",
    ),
    SourceDescriptor(
        doc_id="eurlex_52022PC0496_en",
        doc_family_id="ai_liability_proposal",
        title="Draft Proposal: AI Liability Directive - COM(2022) 496 final",
        source_name="eur-lex",
        source_url=_eurlex_url("52022PC0496", "en"),
        doc_type="directive",
        language="en",
        published_date="2022-09-28",
    ),
    SourceDescriptor(
        doc_id="eurlex_52022PC0496_nl",
        doc_family_id="ai_liability_proposal",
        title="Ontwerpvoorstel: Richtlijn AI-aansprakelijkheid - COM(2022) 496 final",
        source_name="eur-lex",
        source_url=_eurlex_url("52022PC0496", "nl"),
        doc_type="directive",
        language="nl",
        published_date="2022-09-28",
    ),
    SourceDescriptor(
        doc_id="eurlex_52022PC0209_en",
        doc_family_id="csam_reg_proposal",
        title="Draft Proposal: CSAM Prevention Regulation - COM(2022) 209 final",
        source_name="eur-lex",
        source_url=_eurlex_url("52022PC0209", "en"),
        doc_type="regulation",
        language="en",
        published_date="2022-05-11",
    ),
    SourceDescriptor(
        doc_id="eurlex_52022PC0209_nl",
        doc_family_id="csam_reg_proposal",
        title="Ontwerpvoorstel: Verordening bestrijding CSAM - COM(2022) 209 final",
        source_name="eur-lex",
        source_url=_eurlex_url("52022PC0209", "nl"),
        doc_type="regulation",
        language="nl",
        published_date="2022-05-11",
    ),
]


def _clean_line(text: str) -> str:
    normalised = text.replace("\u00a0", " ")
    return _WHITESPACE_RE.sub(" ", normalised).strip()


_DOCVARS_RE = re.compile(
    r"^all docVars name and value:.*?(?=\n\n(?:EUROPEAN COMMISSION|EUROPESE COMMISSIE|"
    r"Brussels,|Brussel,|Proposal for|Voorstel voor)|\Z)",
    re.DOTALL | re.IGNORECASE,
)


def _join_inline_parts(left: str, right: str) -> str:
    if not left:
        return right
    if not right:
        return left
    if left[-1].isspace() or right[0].isspace():
        return left + right
    if (left[-1].isalnum() or left[-1] in ".,;:!?)\"'") and right[0].isalnum():
        return f"{left} {right}"
    return left + right


def _extract_inline_text(node: Tag | NavigableString) -> str:
    if isinstance(node, NavigableString):
        return str(node)
    if node.name == "br":
        return _BR_SENTINEL
    result = ""
    for child in node.children:
        result = _join_inline_parts(result, _extract_inline_text(child))
    return result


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
        raw = ""
        for part in inline_buffer:
            raw = _join_inline_parts(raw, part)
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
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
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
    if blocks and blocks[0].lower().startswith("avis juridique important"):
        blocks = blocks[1:]
        if blocks and blocks[0] == "|":
            blocks = blocks[1:]

    raw_text = normalize_whitespace("\n\n".join(blocks))
    raw_text = _DOCVARS_RE.sub("", raw_text).lstrip()
    raw_text = normalize_whitespace(raw_text)
    if not raw_text:
        raise ValueError(f"No extractable text found in EUR-Lex HTML for {desc.doc_id}")

    return build_source_document(desc, raw_text, retrieved_at=retrieved_at)


def fetch_eurlex_document(
    desc: SourceDescriptor,
    client: httpx.Client | None = None,
    timeout: float = 30.0,
) -> SourceDocument:
    """Fetch an EUR-Lex document via the Cellar API (or direct URL) and parse it."""
    headers = {
        "User-Agent": _USER_AGENT,
        "Accept": "application/xhtml+xml, text/html",
        "Accept-Language": _CELLAR_LANG_MAP.get(desc.language, "eng"),
    }

    def _get(session: httpx.Client) -> SourceDocument:
        response = session.get(
            desc.source_url,
            headers=headers,
            timeout=timeout,
            follow_redirects=True,
        )
        if response.status_code == 300:
            target_url = _pick_cellar_manifestation_url(response.text)
            if not target_url:
                raise ValueError(
                    f"Cellar returned 300 Multiple-Choice with no usable link for {desc.doc_id}"
                )
            response = session.get(
                target_url,
                headers=headers,
                timeout=timeout,
                follow_redirects=True,
            )
        response.raise_for_status()
        return parse_eurlex_html(response.text, desc)

    if client is not None:
        return _get(client)

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as session:
        return _get(session)
