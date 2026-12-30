from pathlib import Path

import pytest

from docextract_eu.ingest.base import (
    SourceDescriptor,
    build_source_document,
    estimate_tokens,
    load_jsonl,
    normalize_whitespace,
    save_jsonl,
    sha256_text,
)
from docextract_eu.ingest.chunker import chunk_document
from docextract_eu.schema import DocumentChunk, SourceDocument


def _make_doc(
    raw_text: str,
    *,
    doc_id: str = "doc-en-1",
    language: str = "en",
    doc_type: str = "regulation",
) -> SourceDocument:
    desc = SourceDescriptor(
        doc_id=doc_id,
        doc_family_id="fam-1",
        title="Test Regulation",
        source_name="eur-lex",
        source_url="https://example.eu/doc",
        doc_type=doc_type,
        language=language,
    )
    return build_source_document(desc, raw_text, retrieved_at="2026-01-01T00:00:00+00:00")


def test_normalize_whitespace_hash_and_tokens() -> None:
    raw = "Line 1   \r\n\r\n\r\n\r\nLine 2\t \rLine 3\u00a0end   "
    cleaned = normalize_whitespace(raw)
    assert cleaned == "Line 1\n\nLine 2\nLine 3 end"
    assert len(sha256_text(cleaned)) == 64
    assert sha256_text(cleaned) == sha256_text(cleaned)
    assert estimate_tokens("") == 0
    assert estimate_tokens("   ") == 0
    assert estimate_tokens("ab") == 1
    assert estimate_tokens("a" * 400) == 100


def test_english_heading_splitting() -> None:
    text = (
        "Chapter I - General provisions\n"
        "Introductory clause explaining the chapter scope.\n\n"
        "Section 2: Core rules\n"
        "Article 5 requires controllers to act lawfully and transparently.\n\n"
        "## Article 5. Principles\n"
        "Personal data shall be processed lawfully, fairly, and transparently.\n\n"
        "Recital (91): Monitoring\n"
        "Large-scale systematic monitoring triggers an impact assessment."
    )
    doc = _make_doc(text, doc_id="gdpr-sample", language="en")
    chunks = chunk_document(doc, min_tokens=1, max_tokens=5000)

    assert len(chunks) == 4
    assert [c.chunk_id for c in chunks] == [
        "gdpr-sample__c000",
        "gdpr-sample__c001",
        "gdpr-sample__c002",
        "gdpr-sample__c003",
    ]
    assert chunks[0].section_heading == "Chapter I - General provisions"
    assert chunks[1].section_heading == "Section 2: Core rules"
    assert "Article 5 requires controllers" in chunks[1].text
    assert chunks[2].section_heading == "Article 5. Principles"
    assert chunks[3].section_heading == "Recital (91): Monitoring"


def test_dutch_heading_splitting() -> None:
    text = (
        "Hoofdstuk 1 Algemene bepalingen\n"
        "Algemene toelichting op de reikwijdte van deze wet.\n\n"
        "Afdeling 2.1 Toezicht\n"
        "De toezichthouder ziet toe op naleving van de regels.\n\n"
        "Artikel 3a. Begripsbepalingen\n"
        "In deze wet wordt verstaan onder autoriteit de Autoriteit Persoonsgegevens.\n\n"
        "Overweging 12\n"
        "Bescherming van natuurlijke personen bij de verwerking van gegevens."
    )
    doc = _make_doc(text, doc_id="uavg-sample", language="nl", doc_type="national_statute")
    chunks = chunk_document(doc, min_tokens=1, max_tokens=5000)

    assert len(chunks) == 4
    assert [c.section_heading for c in chunks] == [
        "Hoofdstuk 1 Algemene bepalingen",
        "Afdeling 2.1 Toezicht",
        "Artikel 3a. Begripsbepalingen",
        "Overweging 12",
    ]
    assert all(c.language == "nl" for c in chunks)


def test_merge_tiny_consecutive_articles() -> None:
    articles = [f"Article {i}\n" + ("word " * 100).strip() for i in range(1, 6)]
    doc = _make_doc("\n\n".join(articles), doc_id="merge-doc")

    chunks = chunk_document(doc, min_tokens=300, max_tokens=450)
    assert len(chunks) == 2
    assert "Article 1" in chunks[0].text
    assert "Article 3" in chunks[0].text
    assert chunks[0].section_heading == "Article 1 - Article 3"
    assert "Article 4" in chunks[1].text
    assert "Article 5" in chunks[1].text
    assert chunks[1].section_heading == "Article 4 - Article 5"
    assert all(c.approx_tokens <= 450 for c in chunks)


def test_merge_trailing_tiny_section_into_previous() -> None:
    big = "Article 1\n" + ("a" * 1700)
    tiny = "Article 2\nEntry into force."
    doc = _make_doc(f"{big}\n\n{tiny}", doc_id="tail-doc")

    chunks = chunk_document(doc, min_tokens=400, max_tokens=600)
    assert len(chunks) == 1
    assert chunks[0].section_heading == "Article 1 - Article 2"
    assert "Entry into force." in chunks[0].text


def test_split_oversized_section_by_paragraphs() -> None:
    p1 = "Article 10\n" + ("alpha " * 150).strip()
    p2 = ("beta " * 150).strip()
    p3 = ("gamma " * 150).strip()
    doc = _make_doc(f"{p1}\n\n{p2}\n\n{p3}", doc_id="big-doc")

    chunks = chunk_document(doc, min_tokens=50, max_tokens=280)
    assert len(chunks) == 3
    assert all(c.section_heading == "Article 10" for c in chunks)
    assert all(c.approx_tokens <= 280 for c in chunks)
    assert "alpha" in chunks[0].text
    assert "beta" in chunks[1].text
    assert "gamma" in chunks[2].text


def test_single_oversized_paragraph_kept_intact() -> None:
    huge = "x" * 2400
    doc = _make_doc(f"Article 1\n\n{huge}", doc_id="huge-para")

    chunks = chunk_document(doc, max_tokens=200)
    assert len(chunks) == 2
    assert chunks[1].text == huge
    assert chunks[1].approx_tokens > 200


def test_single_oversized_multi_sentence_paragraph_is_split() -> None:
    sentences = [
        f"Sentence {i} states a clear compliance requirement for data controllers."
        for i in range(60)
    ]
    huge = " ".join(sentences)
    doc = _make_doc(f"Article 1\n\n{huge}", doc_id="huge-sentences")

    chunks = chunk_document(doc, min_tokens=50, max_tokens=250)
    assert len(chunks) >= 3
    assert all(c.approx_tokens <= 250 for c in chunks)


def test_short_single_section_document_kept_intact() -> None:
    doc = _make_doc("Short compliance notice without any headings.", doc_id="short-1")
    chunks = chunk_document(doc, min_tokens=400, max_tokens=5000)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == "short-1__c000"
    assert chunk.section_heading == ""
    assert chunk.text == "Short compliance notice without any headings."
    assert chunk.char_count == len(chunk.text)
    assert chunk.approx_tokens == estimate_tokens(chunk.text)
    assert chunk.sha256 == sha256_text(chunk.text)


def test_invalid_chunk_bounds_raise() -> None:
    doc = _make_doc("Article 1\nText.")
    with pytest.raises(ValueError):
        chunk_document(doc, min_tokens=-1)
    with pytest.raises(ValueError):
        chunk_document(doc, max_tokens=0)


def test_jsonl_round_trip(tmp_path: Path) -> None:
    doc = _make_doc("Article 1\nScope of the rules.\n\nArticle 2\nDefinitions.", doc_id="io-1")
    chunks = chunk_document(doc, min_tokens=1, max_tokens=5000)

    doc_path = tmp_path / "nested" / "docs.jsonl"
    chunk_path = tmp_path / "nested" / "chunks.jsonl"
    save_jsonl([doc], doc_path)
    save_jsonl(chunks, chunk_path)

    with chunk_path.open("a", encoding="utf-8") as handle:
        handle.write("\n")

    assert load_jsonl(SourceDocument, doc_path) == [doc]
    assert load_jsonl(DocumentChunk, chunk_path) == chunks
