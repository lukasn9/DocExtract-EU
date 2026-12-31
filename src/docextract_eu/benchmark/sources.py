"""Dedicated benchmark-only regulatory sources kept strictly out of training ingest."""

from __future__ import annotations

from docextract_eu.dataset.splits import cap_chunks_per_document
from docextract_eu.ingest.ap_nl import fetch_ap_document
from docextract_eu.ingest.base import SourceDescriptor
from docextract_eu.ingest.chunker import chunk_document
from docextract_eu.ingest.edpb import fetch_edpb_document
from docextract_eu.ingest.eurlex import fetch_eurlex_document
from docextract_eu.ingest.overheid import fetch_overheid_document
from docextract_eu.schema import DocumentChunk


def _cellar_url(celex: str) -> str:
    return f"https://publications.europa.eu/resource/celex/{celex}"


BENCHMARK_EURLEX_SOURCES: list[SourceDescriptor] = [
    SourceDescriptor(
        doc_id="bench_eurlex_32018R1725_en",
        doc_family_id="eudpr",
        title=(
            "EU Data Protection Regulation for EU Institutions (EUDPR) "
            "- Regulation (EU) 2018/1725"
        ),
        source_name="eur-lex",
        source_url=_cellar_url("32018R1725"),
        doc_type="regulation",
        language="en",
        published_date="2018-10-23",
    ),
    SourceDescriptor(
        doc_id="bench_eurlex_32018R1725_nl",
        doc_family_id="eudpr",
        title=(
            "Verordening (EU) 2018/1725 betreffende bescherming van "
            "persoonsgegevens door EU-instellingen"
        ),
        source_name="eur-lex",
        source_url=_cellar_url("32018R1725"),
        doc_type="regulation",
        language="nl",
        published_date="2018-10-23",
    ),
    SourceDescriptor(
        doc_id="bench_eurlex_32024L2853_en",
        doc_family_id="pld_2024",
        title="Product Liability Directive - Directive (EU) 2024/2853",
        source_name="eur-lex",
        source_url=_cellar_url("32024L2853"),
        doc_type="directive",
        language="en",
        published_date="2024-10-23",
    ),
    SourceDescriptor(
        doc_id="bench_eurlex_32024L2853_nl",
        doc_family_id="pld_2024",
        title="Richtlijn (EU) 2024/2853 inzake aansprakelijkheid voor producten met gebreken",
        source_name="eur-lex",
        source_url=_cellar_url("32024L2853"),
        doc_type="directive",
        language="nl",
        published_date="2024-10-23",
    ),
    SourceDescriptor(
        doc_id="bench_eurlex_32025R0327_en",
        doc_family_id="ehds",
        title="European Health Data Space Regulation (EHDS) - Regulation (EU) 2025/327",
        source_name="eur-lex",
        source_url=_cellar_url("32025R0327"),
        doc_type="regulation",
        language="en",
        published_date="2025-02-11",
    ),
    SourceDescriptor(
        doc_id="bench_eurlex_32025R0327_nl",
        doc_family_id="ehds",
        title="Verordening (EU) 2025/327 betreffende de Europese ruimte voor gezondheidsgegevens",
        source_name="eur-lex",
        source_url=_cellar_url("32025R0327"),
        doc_type="regulation",
        language="nl",
        published_date="2025-02-11",
    ),
    SourceDescriptor(
        doc_id="bench_eurlex_32025R0038_en",
        doc_family_id="cyber_solidarity",
        title="Cyber Solidarity Act - Regulation (EU) 2025/38",
        source_name="eur-lex",
        source_url=_cellar_url("32025R0038"),
        doc_type="regulation",
        language="en",
        published_date="2024-12-19",
    ),
    SourceDescriptor(
        doc_id="bench_eurlex_32025R0038_nl",
        doc_family_id="cyber_solidarity",
        title="Verordening (EU) 2025/38 inzake cybersolidariteit",
        source_name="eur-lex",
        source_url=_cellar_url("32025R0038"),
        doc_type="regulation",
        language="nl",
        published_date="2024-12-19",
    ),
    SourceDescriptor(
        doc_id="bench_eurlex_32006L0024_en",
        doc_family_id="data_retention_2006_superseded",
        title="Data Retention Directive - Directive 2006/24/EC (superseded/invalidated)",
        source_name="eur-lex",
        source_url=_cellar_url("32006L0024"),
        doc_type="directive",
        language="en",
        published_date="2006-03-15",
    ),
    SourceDescriptor(
        doc_id="bench_eurlex_32006L0024_nl",
        doc_family_id="data_retention_2006_superseded",
        title="Richtlijn 2006/24/EG betreffende bewaring van gegevens (ingetrokken/ongeldig)",
        source_name="eur-lex",
        source_url=_cellar_url("32006L0024"),
        doc_type="directive",
        language="nl",
        published_date="2006-03-15",
    ),
]

BENCHMARK_EDPB_SOURCES: list[SourceDescriptor] = [
    SourceDescriptor(
        doc_id="bench_edpb-guidelines-01-2022-right-of-access-en",
        doc_family_id="edpb-guidelines-01-2022-right-of-access",
        title="Guidelines 01/2022 on data subject rights - Right of access",
        source_name="EDPB",
        source_url="https://www.edpb.europa.eu/our-work-tools/our-documents/guidelines/guidelines-012022-data-subject-rights-right-access_en",
        doc_type="edpb_guideline",
        language="en",
        published_date="2023-03-28",
    ),
    SourceDescriptor(
        doc_id="bench_edpb-opinion-08-2024-consent-or-pay-en",
        doc_family_id="edpb-opinion-08-2024-consent-or-pay",
        title="Opinion 08/2024 on Valid Consent in the Context of Consent or Pay Models",
        source_name="EDPB",
        source_url="https://www.edpb.europa.eu/our-work-tools/our-documents/opinion-board-art-64/opinion-082024-valid-consent-context-consent-or_en",
        doc_type="edpb_opinion",
        language="en",
        published_date="2024-04-17",
    ),
    SourceDescriptor(
        doc_id="bench_edpb-binding-decision-01-2023-meta-en",
        doc_family_id="edpb-binding-decision-01-2023-meta",
        title=(
            "Binding Decision 1/2023 on the dispute submitted by the Irish SA "
            "regarding Meta Platforms Ireland Limited"
        ),
        source_name="EDPB",
        source_url="https://www.edpb.europa.eu/our-work-tools/our-documents/binding-decision-board-art-65/binding-decision-12023-dispute-submitted_en",
        doc_type="edpb_binding_decision",
        language="en",
        published_date="2023-04-13",
    ),
]

BENCHMARK_OVERHEID_SOURCES: list[SourceDescriptor] = [
    SourceDescriptor(
        doc_id="bench_overheid_BWBR0048156_nl",
        doc_family_id="wdo",
        title="Wet digitale overheid (Wdo)",
        source_name="wetten.overheid.nl",
        source_url="https://wetten.overheid.nl/BWBR0048156",
        doc_type="national_statute",
        language="nl",
        published_date="2023-03-14",
    ),
]

BENCHMARK_AP_SOURCES: list[SourceDescriptor] = [
    SourceDescriptor(
        doc_id="bench_ap-nl-guidance-datalek-melden",
        doc_family_id="ap-nl-guidance-datalek-melden",
        title="Datalek melden (Autoriteit Persoonsgegevens)",
        source_name="Autoriteit Persoonsgegevens",
        source_url="https://www.autoriteitpersoonsgegevens.nl/themas/beveiliging/datalekken/datalek-melden",
        doc_type="dpa_guidance",
        language="nl",
        published_date=None,
    ),
    SourceDescriptor(
        doc_id="bench_ap-nl-guidance-dpia",
        doc_family_id="ap-nl-guidance-dpia",
        title="Data protection impact assessment (DPIA) - Autoriteit Persoonsgegevens",
        source_name="Autoriteit Persoonsgegevens",
        source_url="https://www.autoriteitpersoonsgegevens.nl/themas/basis-avg/praktisch-aan-de-slag/data-protection-impact-assessment-dpia",
        doc_type="dpa_guidance",
        language="nl",
        published_date=None,
    ),
]

BENCHMARK_ONLY_SOURCES: list[SourceDescriptor] = [
    *BENCHMARK_EURLEX_SOURCES,
    *BENCHMARK_EDPB_SOURCES,
    *BENCHMARK_OVERHEID_SOURCES,
    *BENCHMARK_AP_SOURCES,
]


def fetch_benchmark_only_chunks(
    min_tokens: int = 400,
    max_tokens: int = 10000,
    max_chunks_per_doc: int = 40,
    skip_errors: bool = True,
) -> tuple[list[DocumentChunk], dict[str, int]]:
    """Fetch and chunk all benchmark-only regulatory sources."""
    registry = [
        (BENCHMARK_EURLEX_SOURCES, fetch_eurlex_document),
        (BENCHMARK_EDPB_SOURCES, fetch_edpb_document),
        (BENCHMARK_OVERHEID_SOURCES, fetch_overheid_document),
        (BENCHMARK_AP_SOURCES, fetch_ap_document),
    ]

    raw_chunks: list[DocumentChunk] = []
    ok_docs = 0
    failed_docs = 0

    for source_list, fetcher in registry:
        for desc in source_list:
            try:
                doc = fetcher(desc)
                doc_chunks = chunk_document(doc, min_tokens=min_tokens, max_tokens=max_tokens)
                raw_chunks.extend(doc_chunks)
                ok_docs += 1
            except Exception:
                failed_docs += 1
                if not skip_errors:
                    raise

    capped = cap_chunks_per_document(raw_chunks, max_per_doc=max_chunks_per_doc)
    stats = {
        "documents_ok": ok_docs,
        "documents_failed": failed_docs,
        "chunks_raw": len(raw_chunks),
        "chunks": len(capped),
    }
    return capped, stats
