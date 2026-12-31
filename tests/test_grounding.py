from __future__ import annotations

from docextract_eu.dataset.verify import (
    VerificationReport,
    normalize_for_match,
    quote_match_score,
    reference_present,
    verify_extraction,
)
from docextract_eu.schema import (
    DocumentMetadata,
    Evidence,
    ExtractedField,
    ExtractionResult,
    Summary,
)

SOURCE_EN = (
    "Article 35(3)(c) requires a data protection impact assessment in the case of "
    "\u201csystematic monitoring\u201d of a publicly accessible area on a large scale\u00a0"
    "\u2014 as further clarified in Recital (91)."
)

SOURCE_NL = (
    "Artikel 35, lid 3, onder c, vereist een gegevensbeschermingseffectbeoordeling "
    "bij stelselmatige monitoring op grote schaal van een openbaar toegankelijk gebied. "
    "Zie ook Overweging 91."
)


def _make_result(
    *,
    language: str = "en",
    field_name: str = "dpia_required_trigger",
    article: str | None = "Art. 35(3)(c)",
    recital: str | None = "Recital 91",
    quote: str = "systematic monitoring of a publicly accessible area on a large scale",
) -> ExtractionResult:
    return ExtractionResult(
        document=DocumentMetadata(
            title="Test Regulation",
            doc_type="regulation",
            language=language,
            effective_date=None,
            applicability_status="in_force",
        ),
        fields=[
            ExtractedField(
                field_name=field_name,
                value="Large-scale monitoring of public areas",
                obligation_type="conditional",
                status="extracted",
                evidence=Evidence(article=article, recital=recital, quote=quote),
            )
        ],
        summary=Summary(executive_bullets=["Test summary bullet."]),
    )


def test_exact_quote_match() -> None:
    source = "The controller shall carry out an assessment of the impact."
    quote = "carry out an assessment of the impact"
    assert quote_match_score(quote, source) == 1.0


def test_normalised_quote_match_whitespace_smart_quotes_dashes_ellipsis() -> None:
    raw = (
        "  \u2026\u201cSystematic\u00a0\n  monitoring\u201d of a publicly "
        "accessible area\u2014large scale... "
    )
    assert (
        normalize_for_match(raw)
        == '"systematic monitoring" of a publicly accessible area-large scale'
    )

    quote = '  ..."systematic  monitoring" of a publicly\naccessible area on a large scale - ... '
    assert quote_match_score(quote, SOURCE_EN) == 1.0


def test_empty_inputs_return_zero() -> None:
    assert quote_match_score("", SOURCE_EN) == 0.0
    assert quote_match_score("...", SOURCE_EN) == 0.0
    assert quote_match_score("systematic monitoring", "") == 0.0


def test_minor_typo_passes_and_fabricated_quote_fails() -> None:
    typo_quote = "systematic monitoring of a publicy accessible area on a large scale"
    typo_score = quote_match_score(typo_quote, SOURCE_EN)
    assert typo_score >= 0.92
    assert typo_score < 1.0

    typo_report = verify_extraction(_make_result(quote=typo_quote), SOURCE_EN)
    assert isinstance(typo_report, VerificationReport)
    assert typo_report.passed is True
    assert typo_report.quote_scores == [typo_score]

    fabricated = "providers shall delete all training datasets within forty-eight hours"
    fab_score = quote_match_score(fabricated, SOURCE_EN)
    assert fab_score < 0.92

    fab_report = verify_extraction(_make_result(quote=fabricated), SOURCE_EN)
    assert fab_report.passed is False
    assert fab_report.quote_scores == [fab_score]
    assert any("below threshold" in err for err in fab_report.errors)


def test_english_and_dutch_reference_matching() -> None:
    assert reference_present("Art. 35(3)(c)", SOURCE_EN, "article") is True
    assert reference_present("Artikel 35", SOURCE_EN, "article") is True
    assert reference_present("Art. 35(3)(c)", SOURCE_NL, "article") is True
    assert reference_present("Artikel 35", SOURCE_NL, "article") is True

    assert reference_present("Recital 91", SOURCE_EN, "recital") is True
    assert reference_present("Overweging 91", SOURCE_EN, "recital") is True
    assert reference_present("Recital 91", SOURCE_NL, "recital") is True
    assert reference_present("Overweging 91", SOURCE_NL, "recital") is True

    assert reference_present("Art. 5", "See Article 50 of the Regulation.", "article") is False
    assert reference_present("Recital 9", SOURCE_EN, "recital") is False
    assert reference_present("Recital 35", SOURCE_EN, "recital") is False
    assert reference_present("Art. 91", SOURCE_EN, "article") is False
    assert reference_present("Annex III", SOURCE_EN, "article") is False


def test_verify_extraction_catches_unknown_field_language_and_missing_refs() -> None:
    result = _make_result(
        language="en",
        field_name="invented_field",
        article="Art. 99",
        recital="Recital 120",
        quote='"systematic monitoring" of a publicly accessible area on a large scale',
    )
    report = verify_extraction(result, SOURCE_EN, expected_language="nl")

    assert report.passed is False
    assert report.quote_scores == [1.0]
    assert report.article_checks == [False]
    assert report.recital_checks == [False]
    assert any("unknown field_name 'invented_field'" in err for err in report.errors)
    assert any("language mismatch" in err for err in report.errors)
    assert any("article reference 'Art. 99'" in err for err in report.errors)
    assert any("recital reference 'Recital 120'" in err for err in report.errors)


def test_verify_extraction_passes_with_dutch_document_and_null_recital() -> None:
    result = _make_result(
        language="nl",
        article="Artikel 35",
        recital=None,
        quote="stelselmatige monitoring op grote schaal van een openbaar toegankelijk gebied",
    )
    report = verify_extraction(result, SOURCE_NL, expected_language="nl")

    assert report.passed is True
    assert report.errors == []
    assert report.quote_scores == [1.0]
    assert report.article_checks == [True]
    assert report.recital_checks == []


def test_verify_extraction_enforces_needs_human_review_for_draft_and_ambiguous() -> None:
    draft_bad = _make_result()
    draft_bad.document.applicability_status = "draft_or_consultation"
    draft_bad.fields[0].needs_human_review = False
    bad_report = verify_extraction(draft_bad, SOURCE_EN)
    assert bad_report.passed is False
    assert any("draft_or_consultation" in err for err in bad_report.errors)

    draft_good = draft_bad.model_copy(deep=True)
    draft_good.fields[0].needs_human_review = True
    assert verify_extraction(draft_good, SOURCE_EN).passed is True

    ambiguous_bad = _make_result()
    ambiguous_bad.fields[0].status = "ambiguous"
    ambiguous_bad.fields[0].needs_human_review = False
    amb_report = verify_extraction(ambiguous_bad, SOURCE_EN)
    assert amb_report.passed is False
    assert any("ambiguous field" in err for err in amb_report.errors)

    ambiguous_good = ambiguous_bad.model_copy(deep=True)
    ambiguous_good.fields[0].needs_human_review = True
    assert verify_extraction(ambiguous_good, SOURCE_EN).passed is True


def test_normalize_for_match_handles_long_toc_dot_leaders() -> None:
    toc_text = "... " + "Section 1 " + ("." * 80) + " 42 ..."
    normalised = normalize_for_match(toc_text)
    assert normalised == "section 1 " + ("." * 80) + " 42"
