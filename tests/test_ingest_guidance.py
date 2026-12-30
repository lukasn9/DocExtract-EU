"""Tests for EDPB and Autoriteit Persoonsgegevens ingestion parsers."""

from __future__ import annotations

import httpx
import pymupdf

from docextract_eu.ingest.ai_office import AI_OFFICE_SOURCES, fetch_ai_office_document
from docextract_eu.ingest.ap_nl import (
    AP_SEED_SOURCES,
    fetch_ap_document,
    parse_ap_html,
    parse_ap_pdf,
)
from docextract_eu.ingest.base import SourceDescriptor, sha256_text
from docextract_eu.ingest.edpb import (
    EDPB_SEED_SOURCES,
    extract_pdf_text,
    fetch_edpb_document,
    parse_edpb_html,
    parse_edpb_pdf,
)
from docextract_eu.ingest.nl_drafts import NL_DRAFT_SOURCES, fetch_nl_draft_document


def _build_synthetic_pdf(pages: list[list[str]]) -> bytes:
    """Create an in-memory PDF where each page renders the supplied text lines."""
    doc = pymupdf.open()
    try:
        for lines in pages:
            page = doc.new_page(width=595, height=842)
            y = 50
            for line in lines:
                page.insert_text((50, y), line, fontsize=11)
                y += 22
        return doc.tobytes()
    finally:
        doc.close()


def _edpb_descriptor(doc_id: str = "edpb-test-01") -> SourceDescriptor:
    return SourceDescriptor(
        doc_id=doc_id,
        doc_family_id="edpb-test-family",
        title="Guidelines on Synthetic Testing",
        source_name="EDPB",
        source_url="https://www.edpb.europa.eu/our-work-tools/test",
        doc_type="edpb_guideline",
        language="en",
        published_date="2024-05-01",
    )


def _ap_descriptor(doc_id: str = "ap-test-01") -> SourceDescriptor:
    return SourceDescriptor(
        doc_id=doc_id,
        doc_family_id="ap-test-family",
        title="Richtlijn grondslagen AVG",
        source_name="Autoriteit Persoonsgegevens",
        source_url="https://www.autoriteitpersoonsgegevens.nl/themas/test",
        doc_type="dpa_guidance",
        language="nl",
        published_date="2024-06-15",
    )


def test_extract_pdf_text_strips_repeated_chrome_and_page_numbers() -> None:
    pages = [
        [
            "European Data Protection Board",
            "Guidelines 05/2020 on consent",
            "Article 1 defines the scope of valid consent.",
            "Consent must be freely given, specific, and informed.",
            "Adopted version 1.1",
            "1",
        ],
        [
            "European Data Protection Board",
            "Guidelines 05/2020 on consent",
            "Article 2 addresses withdrawal of consent.",
            "Data subjects may withdraw consent at any time.",
            "Adopted version 1.1",
            "2",
        ],
        [
            "European Data Protection Board",
            "Guidelines 05/2020 on consent",
            "Article 3 covers children and verifiable consent.",
            "Controllers must make reasonable efforts to verify age.",
            "Adopted version 1.1",
            "Page 3 of 4",
        ],
        [
            "European Data Protection Board",
            "Guidelines 05/2020 on consent",
            "Article 4 summarises documentation obligations.",
            "Records of consent must be maintained by the controller.",
            "Adopted version 1.1",
            "4",
        ],
    ]
    pdf_bytes = _build_synthetic_pdf(pages)

    cleaned = extract_pdf_text(pdf_bytes, strip_repeating_lines=True)

    assert "European Data Protection Board" not in cleaned
    assert "Guidelines 05/2020 on consent" not in cleaned
    assert "Adopted version 1.1" not in cleaned
    assert "Page 3 of 4" not in cleaned
    assert "\n1\n" not in f"\n{cleaned}\n"
    assert "\n2\n" not in f"\n{cleaned}\n"
    assert "\n4\n" not in f"\n{cleaned}\n"

    assert "Article 1 defines the scope of valid consent." in cleaned
    assert "Article 2 addresses withdrawal of consent." in cleaned
    assert "Article 3 covers children and verifiable consent." in cleaned
    assert "Article 4 summarises documentation obligations." in cleaned

    raw = extract_pdf_text(pdf_bytes, strip_repeating_lines=False)
    assert "European Data Protection Board" in raw
    assert "Adopted version 1.1" in raw
    assert "Page 3 of 4" in raw


def test_extract_pdf_text_strips_embedded_page_counter_header() -> None:
    pages = [
        [
            "EDPB Opinion 28/2024 | Page 1 of 3",
            "AI models trained on personal data require careful review.",
        ],
        [
            "EDPB Opinion 28/2024 | Page 2 of 3",
            "Article 1 assessment covers direct and probabilistic extraction.",
        ],
        [
            "EDPB Opinion 28/2024 | Page 3 of 3",
            "Article 2 assessment covers legitimate interest balancing.",
        ],
    ]
    pdf_bytes = _build_synthetic_pdf(pages)

    cleaned = extract_pdf_text(pdf_bytes, strip_repeating_lines=True)

    assert "EDPB Opinion 28/2024" not in cleaned
    assert "AI models trained on personal data require careful review." in cleaned
    assert "Article 1 assessment covers direct and probabilistic extraction." in cleaned
    assert "Article 2 assessment covers legitimate interest balancing." in cleaned


def test_extract_pdf_text_keeps_repeating_lines_under_three_pages() -> None:
    pages = [
        ["Shared Header", "First page body content.", "1"],
        ["Shared Header", "Second page body content.", "2"],
    ]
    pdf_bytes = _build_synthetic_pdf(pages)

    cleaned = extract_pdf_text(pdf_bytes, strip_repeating_lines=True)

    assert "Shared Header" in cleaned
    assert "First page body content." in cleaned
    assert "Second page body content." in cleaned
    assert "\n1\n" not in f"\n{cleaned}\n"
    assert "\n2\n" not in f"\n{cleaned}\n"


def test_parse_edpb_and_ap_pdf_return_valid_source_documents() -> None:
    pdf_bytes = _build_synthetic_pdf(
        [
            ["Header", "First clause on accountability.", "1"],
            ["Header", "Second clause on transparency.", "2"],
            ["Header", "Third clause on retention.", "3"],
        ]
    )

    retrieved_at = "2026-12-30T00:00:00+00:00"
    edpb_doc = parse_edpb_pdf(pdf_bytes, _edpb_descriptor(), retrieved_at=retrieved_at)
    ap_doc = parse_ap_pdf(pdf_bytes, _ap_descriptor(), retrieved_at=retrieved_at)

    for doc in (edpb_doc, ap_doc):
        assert "Header" not in doc.raw_text
        assert "First clause on accountability." in doc.raw_text
        assert doc.sha256 == sha256_text(doc.raw_text)
        assert doc.retrieved_at == "2026-12-30T00:00:00+00:00"


def test_parse_edpb_html_strips_boilerplate_and_preserves_article() -> None:
    html = """
    <html lang="en">
      <head>
        <title>EDPB Guideline</title>
        <style>.hidden { display: none; }</style>
        <script>console.log("tracking");</script>
      </head>
      <body class="has-cookie-banner with-sidebar">
        <div class="eu-cookie-compliance-banner">Accept cookies to continue</div>
        <header>EDPB Site Banner</header>
        <nav aria-label="Main navigation">Home | About | Documents</nav>
        <div class="breadcrumb">Home > Guidelines</div>
        <main id="main-content">
          <aside class="sidebar">Related links</aside>
          <article>
            <h1>Guidelines on Consent</h1>
            <p>
              Under <a href="/gdpr">Article 6(1)(a)</a>, consent must be
              <strong>freely given</strong>.
            </p>
            <p>Controllers must keep records demonstrating valid consent.</p>
          </article>
        </main>
        <footer>European Data Protection Board footer text</footer>
      </body>
    </html>
    """

    doc = parse_edpb_html(html, _edpb_descriptor(), retrieved_at="2026-12-30T00:00:00+00:00")

    assert "console.log" not in doc.raw_text
    assert ".hidden" not in doc.raw_text
    assert "Accept cookies" not in doc.raw_text
    assert "EDPB Site Banner" not in doc.raw_text
    assert "Home | About | Documents" not in doc.raw_text
    assert "Home > Guidelines" not in doc.raw_text
    assert "Related links" not in doc.raw_text
    assert "footer text" not in doc.raw_text

    assert "Guidelines on Consent" in doc.raw_text
    assert "Under Article 6(1)(a), consent must be freely given." in doc.raw_text
    assert "Controllers must keep records demonstrating valid consent." in doc.raw_text
    assert doc.sha256 == sha256_text(doc.raw_text)


def test_parse_ap_html_strips_cookie_banners_and_chrome() -> None:
    html = """
    <html lang="nl">
      <head>
        <title>Grondslagen AVG</title>
        <script>window.analytics = true;</script>
      </head>
      <body class="with-cookie-banner">
        <div id="cookiemelding" class="cookiebar">
          Wij gebruiken cookies om de website te verbeteren.
        </div>
        <header>Autoriteit Persoonsgegevens Koptekst</header>
        <nav>Menu | Thema's | Nieuws</nav>
        <main>
          <div class="breadcrumb">Home > AVG > Grondslagen</div>
          <article class="article-content">
            <h1>Grondslagen voor verwerking</h1>
            <p>
              Elke verwerking van persoonsgegevens moet gebaseerd zijn op een
              <em>geldige grondslag</em> uit artikel 6 AVG.
            </p>
            <ul>
              <li>Toestemming van de betrokkene</li>
              <li>Uitvoering van een overeenkomst</li>
            </ul>
          </article>
          <aside>Zie ook andere dossiers</aside>
          <div class="feedback-form">Was deze pagina nuttig?</div>
        </main>
        <footer>Contact en privacyverklaring</footer>
      </body>
    </html>
    """

    doc = parse_ap_html(html, _ap_descriptor(), retrieved_at="2026-12-30T00:00:00+00:00")

    assert "window.analytics" not in doc.raw_text
    assert "Wij gebruiken cookies" not in doc.raw_text
    assert "Koptekst" not in doc.raw_text
    assert "Menu | Thema's" not in doc.raw_text
    assert "Home > AVG" not in doc.raw_text
    assert "Zie ook andere dossiers" not in doc.raw_text
    assert "Was deze pagina nuttig?" not in doc.raw_text
    assert "Contact en privacyverklaring" not in doc.raw_text

    assert "Grondslagen voor verwerking" in doc.raw_text
    assert (
        "Elke verwerking van persoonsgegevens moet gebaseerd zijn op een "
        "geldige grondslag uit artikel 6 AVG."
    ) in doc.raw_text
    assert "Toestemming van de betrokkene" in doc.raw_text
    assert "Uitvoering van een overeenkomst" in doc.raw_text
    assert doc.sha256 == sha256_text(doc.raw_text)


def test_seed_sources_cover_expected_types_and_languages() -> None:
    assert len(EDPB_SEED_SOURCES) >= 3
    edpb_languages = {desc.language for desc in EDPB_SEED_SOURCES}
    edpb_types = {desc.doc_type for desc in EDPB_SEED_SOURCES}
    assert {"en", "nl"}.issubset(edpb_languages)
    assert {"edpb_guideline", "edpb_opinion"}.issubset(edpb_types)

    assert len(AP_SEED_SOURCES) >= 3
    ap_types = {desc.doc_type for desc in AP_SEED_SOURCES}
    assert {"dpa_guidance", "dpa_enforcement_decision"}.issubset(ap_types)
    assert all(desc.language == "nl" for desc in AP_SEED_SOURCES)


def test_fetch_edpb_prefers_full_pdf_over_at_a_glance() -> None:
    desc = _edpb_descriptor()
    pdf_bytes = _build_synthetic_pdf(
        [
            ["Header", "Full guideline clause one.", "1"],
            ["Header", "Full guideline clause two.", "2"],
            ["Header", "Full guideline clause three.", "3"],
        ]
    )
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requested.append(url)
        if url == desc.source_url:
            html = (
                '<html><body><main>'
                '<a href="/system/files/guideline_at-a-glance_en.pdf">Summary</a>'
                '<a href="/system/files/guideline_full_en.pdf">Full PDF</a>'
                "</main></body></html>"
            )
            return httpx.Response(200, text=html)
        assert "guideline_full_en.pdf" in url
        return httpx.Response(200, content=pdf_bytes, headers={"content-type": "application/pdf"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        doc = fetch_edpb_document(desc, client=client, timeout=10.0)

    assert len(requested) == 2
    assert "Full guideline clause one." in doc.raw_text


def test_fetch_ap_ai_office_and_nl_drafts_mocked() -> None:
    ap_desc = _ap_descriptor()

    def ap_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=(
                "<html><body><main><h1>Grondslag</h1>"
                "<p>Artikel 6 AVG uitleg.</p></main></body></html>"
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(ap_handler)) as client:
        ap_doc = fetch_ap_document(ap_desc, client=client, timeout=10.0)
    assert "Artikel 6 AVG uitleg." in ap_doc.raw_text

    ai_desc = AI_OFFICE_SOURCES[0]

    def ai_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=(
                "<html><body><main><h1>Prohibited AI</h1>"
                "<p>Article 5 AI Act guidance.</p></main></body></html>"
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(ai_handler)) as client:
        ai_doc = fetch_ai_office_document(ai_desc, client=client, timeout=10.0)
    assert "Article 5 AI Act guidance." in ai_doc.raw_text

    nl_desc = NL_DRAFT_SOURCES[0]

    def nl_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=(
                "<html><body><main><h1>Voorstel van wet</h1>"
                "<p>Wijziging van de UAVG.</p></main></body></html>"
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(nl_handler)) as client:
        nl_doc = fetch_nl_draft_document(nl_desc, client=client, timeout=10.0)
    assert "Wijziging van de UAVG." in nl_doc.raw_text


def test_nl_draft_xml_and_ai_office_redirection_and_pua_bullets() -> None:
    from docextract_eu.ingest.nl_drafts import parse_nl_draft_html

    xml_body = (
        "\ufeff<?xml version='1.0' encoding='utf-8'?>"
        "<officiele-publicatie>"
        "<metadata><brondata>kst-36264-2</brondata></metadata>"
        "<kamerstuk><kop><titel>Voorstel van wet</titel></kop>"
        "<artikel><kop>Artikel I</kop><al>De UAVG wordt gewijzigd.</al></artikel>"
        "</kamerstuk></officiele-publicatie>"
    )
    xml_doc = parse_nl_draft_html(xml_body, NL_DRAFT_SOURCES[0])
    assert "Voorstel van wet" in xml_doc.raw_text
    assert "De UAVG wordt gewijzigd." in xml_doc.raw_text
    assert "kst-36264-2" not in xml_doc.raw_text

    pdf_bytes = _build_synthetic_pdf(
        [
            ["Header", "English AI Act guidance body text.", "1"],
            ["Header", "Prohibited practices section two.", "2"],
            ["Header", "Compliance obligations section three.", "3"],
        ]
    )
    seen: list[str] = []

    def ai_redirect_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen.append(url)
        if url == AI_OFFICE_SOURCES[0].source_url:
            html = (
                "<html><body><main>"
                "<div><span>French</span>"
                "<a href='https://ec.europa.eu/newsroom/dae/redirection/document/111'>Download</a>"
                "</div>"
                "<div><span>Guidelines (English)</span>"
                "<a href='https://ec.europa.eu/newsroom/dae/redirection/document/222'>Download</a>"
                "</div></main></body></html>"
            )
            return httpx.Response(200, text=html)
        assert url.endswith("/222")
        return httpx.Response(200, content=pdf_bytes, headers={"content-type": "application/pdf"})

    with httpx.Client(transport=httpx.MockTransport(ai_redirect_handler)) as client:
        ai_doc = fetch_ai_office_document(AI_OFFICE_SOURCES[0], client=client, timeout=10.0)
    assert "English AI Act guidance body text." in ai_doc.raw_text
    assert any(u.endswith("/222") for u in seen)

    from docextract_eu.ingest.edpb import _PUA_BULLET_TRANSLATIONS

    raw_with_pua = "\uf0b7 First bullet item. \uf0a7 Second bullet. \uf02d Third bullet."
    translated = raw_with_pua.translate(_PUA_BULLET_TRANSLATIONS)
    assert "\uf0b7" not in translated
    assert "\uf0a7" not in translated
    assert "\uf02d" not in translated
    assert "-  First bullet item." in translated or "- First bullet item." in translated
