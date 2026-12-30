"""Tests for EUR-Lex and Wetten.overheid.nl statute ingestion parsers."""

from __future__ import annotations

import httpx
import pytest

from docextract_eu.ingest.base import sha256_text
from docextract_eu.ingest.chunker import chunk_document
from docextract_eu.ingest.eurlex import (
    EURLEX_DRAFT_SOURCES,
    EURLEX_SOURCES,
    fetch_eurlex_document,
    parse_eurlex_html,
)
from docextract_eu.ingest.overheid import (
    OVERHEID_SOURCES,
    fetch_overheid_document,
    parse_overheid_html,
)
from docextract_eu.schema import SourceDocument

EURLEX_EN_FIXTURE = """<!DOCTYPE html>
<html lang="en">
<head>
  <title>GDPR Test</title>
  <style>.oj-normal { color: black; }</style>
  <script>console.log("should be stripped");</script>
</head>
<body>
  <header>EUR-Lex Banner Navigation</header>
  <nav>Menu Item 1 | Menu Item 2</nav>
  <div id="document1">
    <p class="oj-doc-ti">REGULATION (EU) 2016/679</p>
    <div id="rct_1" class="eli-subdivision">
      <table>
        <tr>
          <td>(1)</td>
          <td>
            The protection of natural persons in relation to the processing of personal data is a
            fundamental right.
          </td>
        </tr>
      </table>
    </div>
    <p class="oj-ti-section-1">CHAPTER II</p>
    <p class="oj-ti-section-2">Principles</p>
    <div id="art_5" class="eli-subdivision">
      <p class="oj-ti-art">Article 5</p>
      <p class="oj-sti-art">Principles relating to processing of personal data</p>
      <p class="oj-normal">
        1. Personal data shall be processed lawfully, fairly and in a transparent manner.
      </p>
    </div>
    <span aria-hidden="true">Hidden decorative marker</span>
  </div>
  <footer>European Union Publications Office</footer>
</body>
</html>
"""

EURLEX_NL_FIXTURE = """<!DOCTYPE html>
<html lang="nl">
<head>
  <title>AVG Test</title>
  <script>alert("ignore");</script>
</head>
<body>
  <nav>Navigatie</nav>
  <main>
    <p class="oj-doc-ti">VERORDENING (EU) 2016/679</p>
    <div id="rct_1" class="eli-subdivision">
      <table>
        <tr>
          <td>(1)</td>
          <td>
            De bescherming van natuurlijke personen bij de verwerking van persoonsgegevens is een
            grondrecht.
          </td>
        </tr>
      </table>
    </div>
    <div id="art_5" class="eli-subdivision">
      <p class="oj-ti-art">Artikel 5</p>
      <p class="oj-sti-art">Beginselen inzake verwerking van persoonsgegevens</p>
      <p class="oj-normal">
        1. Persoonsgegevens moeten worden verwerkt op een wijze die rechtmatig, behoorlijk en
        transparant is.
      </p>
    </div>
  </main>
</body>
</html>
"""

OVERHEID_HTML_FIXTURE = """<!DOCTYPE html>
<html lang="nl">
<head>
  <title>UAVG</title>
  <style>body { font-family: sans-serif; }</style>
  <script>window.track = true;</script>
</head>
<body>
  <header>Overheid.nl</header>
  <nav class="broodkruimel">Home &gt; Wetten</nav>
  <div id="wetgeving">
    <div class="article-toolbar">Print | Bewaar</div>
    <h2 class="kop">Hoofdstuk 1. Algemene bepalingen</h2>
    <div class="artikel">
      <h3 class="kop">Artikel 1. Begripsbepalingen</h3>
      <p class="al">In deze wet wordt verstaan onder autoriteit: de Autoriteit persoonsgegevens.</p>
    </div>
    <div class="artikel">
      <h3 class="kop">Artikel 6. Autoriteit persoonsgegevens</h3>
      <p class="al">1. Er is een Autoriteit persoonsgegevens.</p>
    </div>
  </div>
  <footer>Rijksoverheid</footer>
</body>
</html>
"""

OVERHEID_XML_FIXTURE = """<?xml version="1.0" encoding="UTF-8"?>
<wetgeving>
  <meta-data>
    <brondata>BWBR0040940</brondata>
  </meta-data>
  <wettekst>
    <hoofdstuk>
      <kop>
        <label>Hoofdstuk</label>
        <nr>1</nr>
        <titel>Algemene bepalingen</titel>
      </kop>
      <artikel>
        <kop>
          <label>Artikel</label>
          <nr>1</nr>
        </kop>
        <lid>
          <lidnr>1</lidnr>
          <al>In deze wet wordt verstaan onder:</al>
          <lijst>
            <li>
              <li.nr>a.</li.nr>
              <al>autoriteit: de Autoriteit persoonsgegevens;</al>
            </li>
            <li>
              <li.nr>b.</li.nr>
              <al>verordening: Verordening (EU) 2016/679.</al>
            </li>
          </lijst>
        </lid>
      </artikel>
    </hoofdstuk>
  </wettekst>
</wetgeving>
"""


def _eurlex_by_id(doc_id: str):
    return next(item for item in EURLEX_SOURCES if item.doc_id == doc_id)


def _overheid_by_id(doc_id: str):
    return next(item for item in OVERHEID_SOURCES if item.doc_id == doc_id)


def test_eurlex_sources_have_matching_en_nl_family_pairs() -> None:
    expected_celex = {
        "gdpr": "32016R0679",
        "ai_act": "32024R1689",
        "nis2": "32022L2555",
        "dora": "32022R2554",
        "dsa": "32022R2065",
        "dma": "32022R1925",
        "data_act": "32023R2854",
        "dga": "32022R0868",
        "eprivacy_directive": "32002L0058",
        "led": "32016L0680",
        "cra": "32024R2847",
        "eidas2": "32024R1183",
        "dpd_1995_superseded": "31995L0046",
    }
    by_family: dict[str, set[str]] = {}
    for desc in EURLEX_SOURCES:
        by_family.setdefault(desc.doc_family_id, set()).add(desc.language)
        assert desc.doc_family_id in expected_celex
        assert expected_celex[desc.doc_family_id] in desc.source_url
        assert desc.source_name == "eur-lex"

    assert set(by_family.keys()) == set(expected_celex.keys())
    for family, languages in by_family.items():
        assert languages == {"en", "nl"}, f"Missing EN/NL pair for {family}"

    assert len({desc.doc_id for desc in EURLEX_SOURCES}) == len(EURLEX_SOURCES)

    draft_families: dict[str, set[str]] = {}
    for desc in EURLEX_DRAFT_SOURCES:
        draft_families.setdefault(desc.doc_family_id, set()).add(desc.language)
        assert desc.source_name == "eur-lex"
    assert len(draft_families) == 4
    for family, languages in draft_families.items():
        assert languages == {"en", "nl"}, f"Missing EN/NL draft pair for {family}"


def test_overheid_sources_include_uavg_and_telecommunicatiewet() -> None:
    urls = {desc.doc_family_id: desc.source_url for desc in OVERHEID_SOURCES}
    assert "BWBR0040940" in urls["uavg"]
    assert "BWBR0009950" in urls["telecommunicatiewet"]
    for desc in OVERHEID_SOURCES:
        assert desc.language == "nl"
        assert desc.doc_type == "national_statute"
        assert desc.source_name == "wetten.overheid.nl"


def test_parse_eurlex_en_strips_boilerplate_and_preserves_labels() -> None:
    desc = _eurlex_by_id("eurlex_32016R0679_en")
    timestamp = "2026-12-30T00:00:00+00:00"
    doc = parse_eurlex_html(EURLEX_EN_FIXTURE, desc, retrieved_at=timestamp)

    assert isinstance(doc, SourceDocument)
    assert doc.doc_id == desc.doc_id
    assert doc.doc_family_id == "gdpr"
    assert doc.language == "en"
    assert doc.retrieved_at == timestamp
    assert doc.sha256 == sha256_text(doc.raw_text)

    assert (
        "(1) The protection of natural persons in relation to the processing of personal data "
        "is a fundamental right." in doc.raw_text
    )
    assert "CHAPTER II" in doc.raw_text
    assert "Article 5" in doc.raw_text
    assert "Principles relating to processing of personal data" in doc.raw_text
    assert "1. Personal data shall be processed lawfully" in doc.raw_text

    assert "should be stripped" not in doc.raw_text
    assert "EUR-Lex Banner Navigation" not in doc.raw_text
    assert "Menu Item 1" not in doc.raw_text
    assert "Publications Office" not in doc.raw_text
    assert "Hidden decorative marker" not in doc.raw_text
    assert "color: black" not in doc.raw_text

    chunks = chunk_document(doc, min_tokens=1, max_tokens=500)
    headings = [chunk.section_heading for chunk in chunks]
    assert any("Article 5" in heading for heading in headings)


def test_parse_eurlex_nl_preserves_dutch_article_and_recital() -> None:
    desc = _eurlex_by_id("eurlex_32016R0679_nl")
    doc = parse_eurlex_html(EURLEX_NL_FIXTURE, desc, retrieved_at="2026-12-30T00:00:00+00:00")

    assert doc.language == "nl"
    assert doc.doc_family_id == "gdpr"
    assert "(1) De bescherming van natuurlijke personen" in doc.raw_text
    assert "Artikel 5" in doc.raw_text
    assert "Beginselen inzake verwerking van persoonsgegevens" in doc.raw_text
    assert "alert(" not in doc.raw_text
    assert "Navigatie" not in doc.raw_text


def test_parse_eurlex_empty_markup_raises() -> None:
    desc = _eurlex_by_id("eurlex_32024R1689_en")
    with pytest.raises(ValueError, match="No extractable text"):
        parse_eurlex_html(
            "<html><body><nav>Only menu</nav><script>x=1</script></body></html>",
            desc,
        )


def test_parse_overheid_html_extracts_articles_and_headings() -> None:
    desc = _overheid_by_id("overheid_BWBR0040940_nl")
    doc = parse_overheid_html(OVERHEID_HTML_FIXTURE, desc, retrieved_at="2026-12-30T00:00:00+00:00")

    assert doc.doc_id == desc.doc_id
    assert doc.doc_family_id == "uavg"
    assert doc.doc_type == "national_statute"
    assert doc.sha256 == sha256_text(doc.raw_text)

    assert "Hoofdstuk 1. Algemene bepalingen" in doc.raw_text
    assert "Artikel 1. Begripsbepalingen" in doc.raw_text
    assert "Artikel 6. Autoriteit persoonsgegevens" in doc.raw_text
    assert "Autoriteit persoonsgegevens" in doc.raw_text

    assert "window.track" not in doc.raw_text
    assert "Print | Bewaar" not in doc.raw_text
    assert "Home > Wetten" not in doc.raw_text
    assert "Rijksoverheid" not in doc.raw_text


def test_parse_overheid_xml_extracts_structured_bwb_articles() -> None:
    desc = _overheid_by_id("overheid_BWBR0040940_nl")
    doc = parse_overheid_html(OVERHEID_XML_FIXTURE, desc, retrieved_at="2026-12-30T00:00:00+00:00")

    assert "Hoofdstuk 1. Algemene bepalingen" in doc.raw_text
    assert "Artikel 1" in doc.raw_text
    assert "1. In deze wet wordt verstaan onder:" in doc.raw_text
    assert "a. autoriteit: de Autoriteit persoonsgegevens;" in doc.raw_text
    assert "b. verordening: Verordening (EU) 2016/679." in doc.raw_text
    assert "BWBR0040940" not in doc.raw_text


def test_parse_overheid_empty_markup_raises() -> None:
    desc = _overheid_by_id("overheid_BWBR0009950_nl")
    with pytest.raises(ValueError, match="No extractable text"):
        parse_overheid_html("<html><body><nav>Menu</nav></body></html>", desc)


def test_fetch_eurlex_document_uses_mock_transport() -> None:
    desc = _eurlex_by_id("eurlex_32022R2554_en")
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, text=EURLEX_EN_FIXTURE)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        doc = fetch_eurlex_document(desc, client=client, timeout=10.0)

    assert requested_urls == [desc.source_url]
    assert doc.doc_id == desc.doc_id
    assert "Article 5" in doc.raw_text


def test_fetch_eurlex_handles_cellar_300_multiple_choice() -> None:
    desc = EURLEX_DRAFT_SOURCES[0]
    chosen_url = "https://publications.europa.eu/resource/cellar/abc/DOC_1"
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if str(request.url) == desc.source_url:
            body = (
                '<html><body><ul>'
                '<li><a href="https://publications.europa.eu/resource/cellar/abc/DOC_2">DOC_2</a></li>'
                f'<li><a href="{chosen_url}">DOC_1</a></li>'
                "</ul></body></html>"
            )
            return httpx.Response(300, text=body)
        return httpx.Response(200, text=EURLEX_EN_FIXTURE)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        doc = fetch_eurlex_document(desc, client=client, timeout=10.0)

    assert seen == [desc.source_url, chosen_url]
    assert "Article 5" in doc.raw_text


def test_fetch_overheid_document_uses_mock_transport_and_raises_on_error() -> None:
    desc = _overheid_by_id("overheid_BWBR0040940_nl")
    xml_url = "https://repository.officiele-overheidspublicaties.nl/bwb/BWBR0040940/test.xml"
    sru_body = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<searchRetrieveResponse><records><record><recordData><gzd>"
        f"<enrichedData><locatie_toestand>{xml_url}</locatie_toestand></enrichedData>"
        "</gzd></recordData></record></records></searchRetrieveResponse>"
    )

    def ok_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "zoekservice.overheid.nl/sru/Search" in url:
            return httpx.Response(200, text=sru_body)
        assert url == xml_url
        return httpx.Response(200, text=OVERHEID_XML_FIXTURE)

    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as client:
        doc = fetch_overheid_document(desc, client=client, timeout=10.0)

    assert doc.doc_id == desc.doc_id
    assert "Artikel 1" in doc.raw_text

    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="Not Found")

    with httpx.Client(transport=httpx.MockTransport(error_handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            fetch_overheid_document(desc, client=client, timeout=10.0)


def test_parse_eurlex_strips_docvars_and_legacy_banner_and_preserves_spaces() -> None:
    desc = EURLEX_DRAFT_SOURCES[0]
    html = (
        "<html><body><div id='document1'>"
        "<p>Avis juridique important</p><p>|</p>"
        "<p>all docVars name and value:(34),[name=COVERPAGE_EXISTS;value=\"True\"]</p>"
        "<p>EUROPEAN COMMISSION</p>"
        "<p><span>COUNCIL</span><span>of 24 October 1995</span><span>on data protection.</span></p>"
        "</div></body></html>"
    )
    doc = parse_eurlex_html(html, desc)
    assert "all docVars" not in doc.raw_text
    assert "Avis juridique important" not in doc.raw_text
    assert "EUROPEAN COMMISSION" in doc.raw_text
    assert "COUNCIL of 24 October 1995 on data protection." in doc.raw_text
