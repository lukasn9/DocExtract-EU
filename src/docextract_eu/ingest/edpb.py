"""EDPB PDF and HTML ingestion helpers and representative seed descriptors."""

from __future__ import annotations

import re
from collections import Counter
from urllib.parse import urljoin

import httpx
import pymupdf
from bs4 import BeautifulSoup, Comment, NavigableString, PageElement, Tag

from docextract_eu.ingest.base import (
    SourceDescriptor,
    build_source_document,
    normalize_whitespace,
)
from docextract_eu.schema import SourceDocument

_HORIZONTAL_WS_RE = re.compile(r"[ \t]+")
_LONE_PAGE_NUMBER_RE = re.compile(
    r"^(?:"
    r"\d{1,3}"
    r"|[-\u2013\u2014]\s*\d{1,4}\s*[-\u2013\u2014]"
    r"|(?:page|pagina|p\.?|blz\.?)\s*\d{1,4}(?:\s*(?:of|van|/)\s*\d{1,4})?"
    r"|\d{1,4}\s*(?:/|of|van)\s*\d{1,4}"
    r")$",
    re.IGNORECASE,
)
_EMBEDDED_PAGE_MARKER_RE = re.compile(
    r"\b(?:page|pagina|p\.?|blz\.?)\s*\d{1,4}(?:\s*(?:of|van|/)\s*\d{1,4})?\b",
    re.IGNORECASE,
)

_DECOMPOSE_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "button",
)
_BOILERPLATE_ROLES = frozenset({"navigation", "banner", "contentinfo", "complementary"})
_PROTECTED_CONTAINER_TAGS = frozenset({"html", "body", "main", "article"})
_BLOCK_TAGS = frozenset(
    {
        "p",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "tr",
        "blockquote",
        "pre",
        "dt",
        "dd",
        "div",
        "section",
        "article",
        "table",
        "thead",
        "tbody",
        "tfoot",
        "ul",
        "ol",
        "dl",
        "figure",
        "figcaption",
    }
)

_EDPB_BOILERPLATE_RE = re.compile(
    r"(?:cookie|breadcrumb|skip[-_]?link|social|share|pagination|pager|sidebar|consent[-_]?banner)",
    re.IGNORECASE,
)
_EDPB_MAIN_SELECTORS = (
    "main",
    "[role='main']",
    "article",
    "#main-content",
    ".main-content",
    ".node__content",
    ".field--name-body",
)

_USER_AGENT = "DocExtract-EU/0.1 (regulatory research ingestion)"

EDPB_SEED_SOURCES: list[SourceDescriptor] = [
    SourceDescriptor(
        doc_id="edpb-guidelines-05-2020-consent-en",
        doc_family_id="edpb-guidelines-05-2020-consent",
        title="Guidelines 05/2020 on consent under Regulation 2016/679",
        source_name="EDPB",
        source_url="https://www.edpb.europa.eu/our-work-tools/our-documents/guidelines/guidelines-052020-consent-under-regulation-2016679_en",
        doc_type="edpb_guideline",
        language="en",
        published_date="2020-05-04",
    ),
    SourceDescriptor(
        doc_id="edpb-guidelines-05-2020-consent-nl",
        doc_family_id="edpb-guidelines-05-2020-consent",
        title="Richtsnoeren 05/2020 inzake toestemming overeenkomstig Verordening 2016/679",
        source_name="EDPB",
        source_url="https://www.edpb.europa.eu/our-work-tools/our-documents/guidelines/guidelines-052020-consent-under-regulation-2016679_nl",
        doc_type="edpb_guideline",
        language="nl",
        published_date="2020-05-04",
    ),
    SourceDescriptor(
        doc_id="edpb-guidelines-07-2020-controller-processor-en",
        doc_family_id="edpb-guidelines-07-2020-controller-processor",
        title="Guidelines 07/2020 on the concepts of controller and processor in the GDPR",
        source_name="EDPB",
        source_url="https://www.edpb.europa.eu/our-work-tools/our-documents/guidelines/guidelines-072020-concepts-controller-and-processor-gdpr_en",
        doc_type="edpb_guideline",
        language="en",
        published_date=None,
    ),
    SourceDescriptor(
        doc_id="edpb-guidelines-07-2020-controller-processor-nl",
        doc_family_id="edpb-guidelines-07-2020-controller-processor",
        title=(
            "Richtsnoeren 07/2020 over de begrippen verwerkingsverantwoordelijke "
            "en verwerker in de AVG"
        ),
        source_name="EDPB",
        source_url="https://www.edpb.europa.eu/our-work-tools/our-documents/guidelines/guidelines-072020-concepts-controller-and-processor-gdpr_nl",
        doc_type="edpb_guideline",
        language="nl",
        published_date=None,
    ),
    SourceDescriptor(
        doc_id="edpb-guidelines-09-2022-breach-notification-en",
        doc_family_id="edpb-guidelines-09-2022-breach-notification",
        title="Guidelines 9/2022 on personal data breach notification under GDPR",
        source_name="EDPB",
        source_url="https://www.edpb.europa.eu/our-work-tools/our-documents/guidelines/guidelines-92022-personal-data-breach-notification-under_en",
        doc_type="edpb_guideline",
        language="en",
        published_date="2023-03-28",
    ),
    SourceDescriptor(
        doc_id="edpb-guidelines-09-2022-breach-notification-nl",
        doc_family_id="edpb-guidelines-09-2022-breach-notification",
        title="Richtsnoeren 9/2022 betreffende de melding van inbreuken onder de AVG",
        source_name="EDPB",
        source_url="https://www.edpb.europa.eu/our-work-tools/our-documents/guidelines/guidelines-92022-personal-data-breach-notification-under_nl",
        doc_type="edpb_guideline",
        language="nl",
        published_date="2023-03-28",
    ),
    SourceDescriptor(
        doc_id="edpb-guidelines-03-2018-territorial-scope-en",
        doc_family_id="edpb-guidelines-03-2018-territorial-scope",
        title="Guidelines 3/2018 on the territorial scope of the GDPR (Article 3)",
        source_name="EDPB",
        source_url="https://www.edpb.europa.eu/our-work-tools/our-documents/guidelines/guidelines-32018-territorial-scope-gdpr-article-3-version_en",
        doc_type="edpb_guideline",
        language="en",
        published_date="2019-11-12",
    ),
    SourceDescriptor(
        doc_id="edpb-guidelines-01-2024-legitimate-interest-draft-en",
        doc_family_id="edpb-guidelines-01-2024-legitimate-interest-draft",
        title=(
            "Public Consultation Draft: Guidelines 1/2024 on processing of personal data "
            "based on Article 6(1)(f) GDPR"
        ),
        source_name="EDPB",
        source_url="https://www.edpb.europa.eu/our-work-tools/documents/public-consultations/2024/guidelines-12024-processing-personal-data-based_en",
        doc_type="edpb_guideline",
        language="en",
        published_date="2024-10-08",
    ),
    SourceDescriptor(
        doc_id="edpb-opinion-28-2024-ai-models-en",
        doc_family_id="edpb-opinion-28-2024-ai-models",
        title=(
            "Opinion 28/2024 on certain data protection aspects related to the "
            "processing of personal data in the context of AI models"
        ),
        source_name="EDPB",
        source_url="https://www.edpb.europa.eu/our-work-tools/our-documents/opinion-board-art-64/opinion-282024-certain-data-protection-aspects-related_en",
        doc_type="edpb_opinion",
        language="en",
        published_date="2024-12-17",
    ),
    SourceDescriptor(
        doc_id="edpb-binding-decision-03-2022-meta-en",
        doc_family_id="edpb-binding-decision-03-2022-meta",
        title="Binding Decision 3/2022 on the dispute submitted by the Irish SA on Meta",
        source_name="EDPB",
        source_url="https://www.edpb.europa.eu/our-work-tools/our-documents/binding-decision-board-art-65/binding-decision-32022-dispute-submitted_en",
        doc_type="edpb_binding_decision",
        language="en",
        published_date="2022-12-05",
    ),
]


def _normalise_line_key(line: str) -> str:
    collapsed = _HORIZONTAL_WS_RE.sub(" ", line.strip())
    return _EMBEDDED_PAGE_MARKER_RE.sub("<PAGE>", collapsed).lower()


def _is_lone_page_number(line: str) -> bool:
    return bool(_LONE_PAGE_NUMBER_RE.match(line.strip()))


def _clean_inline_buffer(chunks: list[str]) -> str:
    raw = "".join(chunks).replace("\u00a0", " ")
    lines = [_HORIZONTAL_WS_RE.sub(" ", part).strip() for part in raw.split("\n")]
    return "\n".join(line for line in lines if line)


def _extract_inline_text(node: PageElement) -> str:
    if isinstance(node, Comment):
        return ""
    if isinstance(node, NavigableString):
        return str(node).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    if isinstance(node, Tag):
        if node.name == "br":
            return "\n"
        return "".join(_extract_inline_text(child) for child in node.children)
    return ""


def _contains_block_tag(tag: Tag) -> bool:
    return any(isinstance(desc, Tag) and desc.name in _BLOCK_TAGS for desc in tag.descendants)


def _collect_blocks(node: Tag, blocks: list[str]) -> None:
    if node.name == "tr":
        cells: list[str] = []
        for child in node.find_all(["th", "td"], recursive=False):
            text = _clean_inline_buffer([_extract_inline_text(child)])
            if text:
                cells.append(text)
        if cells:
            blocks.append(" | ".join(cells))
        return

    inline_buffer: list[str] = []

    def flush_inline() -> None:
        if not inline_buffer:
            return
        cleaned = _clean_inline_buffer(inline_buffer)
        if cleaned:
            blocks.append(cleaned)
        inline_buffer.clear()

    for child in node.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, NavigableString):
            text = str(child).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
            inline_buffer.append(text)
            continue
        if not isinstance(child, Tag):
            continue
        if child.name == "br":
            inline_buffer.append("\n")
            continue
        if child.name in _BLOCK_TAGS or _contains_block_tag(child):
            flush_inline()
            _collect_blocks(child, blocks)
        else:
            inline_buffer.append(_extract_inline_text(child))

    flush_inline()


def _extract_clean_html_text(
    html: str,
    boilerplate_re: re.Pattern[str],
    main_selectors: tuple[str, ...],
) -> str:
    soup = BeautifulSoup(html, "lxml")

    for tag in list(soup.find_all(_DECOMPOSE_TAGS)):
        if not tag.decomposed:
            tag.decompose()

    for tag in list(soup.find_all(True)):
        if tag.decomposed or tag.attrs is None:
            continue
        if tag.name in _PROTECTED_CONTAINER_TAGS:
            continue
        role = str(tag.get("role", "")).strip().lower()
        if role in _BOILERPLATE_ROLES:
            tag.decompose()
            continue
        class_tokens = " ".join(tag.get("class", []))
        identifier = str(tag.get("id", ""))
        aria_label = str(tag.get("aria-label", ""))
        marker = f"{identifier} {class_tokens} {aria_label}"
        if marker.strip() and boilerplate_re.search(marker):
            tag.decompose()

    container: Tag | BeautifulSoup = soup
    for selector in main_selectors:
        found = soup.select_one(selector)
        if found is not None:
            container = found
            break
    else:
        if soup.body is not None:
            container = soup.body

    blocks: list[str] = []
    _collect_blocks(container, blocks)
    return normalize_whitespace("\n\n".join(blocks))


_PUA_BULLET_TRANSLATIONS = str.maketrans(
    {
        "\uf02d": "- ",
        "\uf0a7": "- ",
        "\uf0b7": "- ",
        "\uf0fc": "- ",
    }
)


def extract_pdf_text(pdf_bytes: bytes, strip_repeating_lines: bool = True) -> str:
    """Extract text from PDF bytes using PyMuPDF, optionally stripping page chrome."""
    pages_lines: list[list[str]] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        for page in document:
            raw_page = page.get_text("text").translate(_PUA_BULLET_TRANSLATIONS)
            normalised = raw_page.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
            lines = [line.rstrip(" \t") for line in normalised.split("\n")]
            pages_lines.append(lines)

    repeating_keys: set[str] = set()
    if strip_repeating_lines and len(pages_lines) >= 3:
        threshold = len(pages_lines) // 2 + 1
        page_counts: Counter[str] = Counter()
        for lines in pages_lines:
            seen_on_page = {
                _normalise_line_key(line)
                for line in lines
                if line.strip() and not _is_lone_page_number(line)
            }
            page_counts.update(seen_on_page)
        repeating_keys = {key for key, count in page_counts.items() if count >= threshold}

    cleaned_pages: list[str] = []
    for lines in pages_lines:
        kept_lines: list[str] = []
        for line in lines:
            if strip_repeating_lines:
                if line.strip() and _is_lone_page_number(line):
                    continue
                if line.strip() and _normalise_line_key(line) in repeating_keys:
                    continue
            kept_lines.append(line)
        page_text = normalize_whitespace("\n".join(kept_lines))
        if page_text:
            cleaned_pages.append(page_text)

    return normalize_whitespace("\n\n".join(cleaned_pages))


def parse_edpb_pdf(
    pdf_bytes: bytes,
    desc: SourceDescriptor,
    retrieved_at: str | None = None,
) -> SourceDocument:
    """Parse an EDPB PDF document into a validated SourceDocument."""
    text = extract_pdf_text(pdf_bytes, strip_repeating_lines=True)
    return build_source_document(desc=desc, raw_text=text, retrieved_at=retrieved_at)


def parse_edpb_html(
    html: str,
    desc: SourceDescriptor,
    retrieved_at: str | None = None,
) -> SourceDocument:
    """Parse an EDPB HTML page into a validated SourceDocument."""
    text = _extract_clean_html_text(
        html=html,
        boilerplate_re=_EDPB_BOILERPLATE_RE,
        main_selectors=_EDPB_MAIN_SELECTORS,
    )
    return build_source_document(desc=desc, raw_text=text, retrieved_at=retrieved_at)


def _find_edpb_pdf_url(html: str, base_url: str) -> str | None:
    soup = BeautifulSoup(html, "lxml")
    candidates: list[str] = []
    for tag in soup.find_all("a", href=True):
        href = str(tag.get("href", "")).strip()
        if not href or ".pdf" not in href.lower():
            continue
        full_url = urljoin(base_url, href)
        lowered = full_url.lower()
        if "edpb.europa.eu" not in lowered and not href.startswith("/"):
            continue
        if full_url not in candidates:
            candidates.append(full_url)

    preferred = [url for url in candidates if "at-a-glance" not in url.lower()]
    if preferred:
        return preferred[0]
    return candidates[0] if candidates else None


def fetch_edpb_document(
    desc: SourceDescriptor,
    client: httpx.Client | None = None,
    timeout: float = 30.0,
) -> SourceDocument:
    """Fetch an EDPB document, preferring the full official PDF when linked."""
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
            return parse_edpb_pdf(response.content, desc)

        pdf_url = _find_edpb_pdf_url(response.text, str(response.url))
        if pdf_url:
            pdf_resp = session.get(
                pdf_url,
                headers=headers,
                timeout=timeout,
                follow_redirects=True,
            )
            if pdf_resp.status_code == 200 and pdf_resp.content[:4] == b"%PDF":
                return parse_edpb_pdf(pdf_resp.content, desc)
        return parse_edpb_html(response.text, desc)

    if client is not None:
        return _get(client)

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as session:
        return _get(session)
