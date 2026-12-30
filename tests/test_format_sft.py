import json
from pathlib import Path

import pytest

from docextract_eu.dataset.format_sft import (
    MODEL_FAMILIES,
    format_sft_example,
    write_sft_jsonl,
)
from docextract_eu.prompts import PROMPT_VERSION
from docextract_eu.schema import DocumentChunk, ExtractionResult


def _sample_dutch_pair() -> tuple[DocumentChunk, ExtractionResult]:
    chunk = DocumentChunk(
        chunk_id="nl_uavg_art4_01",
        doc_id="uavg_2018",
        doc_family_id="fam_uavg",
        title="Uitvoeringswet AVG (één uitzondering voor financiële gegevens)",
        doc_type="national_statute",
        language="nl",
        section_heading="Artikel 4",
        text=(
            "Artikel 4. De beoordeling van de financiële situatie omvat ook "
            "gegevens over één of meer coördinatoren en één cliënt in België."
        ),
        char_count=126,
        approx_tokens=28,
        sha256="b" * 64,
    )
    target = ExtractionResult.model_validate(
        {
            "document": {
                "title": "Uitvoeringswet AVG (één uitzondering voor financiële gegevens)",
                "doc_type": "national_statute",
                "language": "nl",
                "effective_date": "2018-05-25",
                "applicability_status": "in_force",
            },
            "fields": [
                {
                    "field_name": "scope_or_exemption",
                    "value": "Beoordeling van financiële gegevens van één cliënt en coördinatoren.",
                    "obligation_type": "procedural",
                    "status": "extracted",
                    "evidence": {
                        "article": "Artikel 4",
                        "recital": None,
                        "quote": (
                            "De beoordeling van de financiële situatie omvat ook "
                            "gegevens over één of meer coördinatoren en één cliënt in België."
                        ),
                    },
                    "needs_human_review": False,
                }
            ],
            "summary": {
                "executive_bullets": [
                    "Beschrijft verwerking van financiële gegevens en coördinatoren in België."
                ],
                "open_questions": ["Geen openstaande vragen over één uitzondering."],
            },
        }
    )
    return chunk, target


def test_model_families_registry() -> None:
    assert set(MODEL_FAMILIES.keys()) == {
        "ministral3_3b",
        "ministral3_8b",
        "qwen3_4b",
        "qwen3_8b",
    }
    assert MODEL_FAMILIES["ministral3_3b"]["model_id"] == (
        "mistralai/Ministral-3-3B-Instruct-2512-BF16"
    )
    assert MODEL_FAMILIES["ministral3_8b"]["model_id"] == (
        "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    )
    assert MODEL_FAMILIES["qwen3_4b"]["model_id"] == "Qwen/Qwen3-4B"
    assert MODEL_FAMILIES["qwen3_8b"]["model_id"] == "Qwen/Qwen3-8B"
    assert MODEL_FAMILIES["qwen3_4b"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert MODEL_FAMILIES["qwen3_8b"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_write_sft_jsonl_preserves_utf8_and_round_trips(tmp_path: Path) -> None:
    chunk, target = _sample_dutch_pair()
    output_path = tmp_path / "nested" / "train.jsonl"

    count = write_sft_jsonl([(chunk, target)], output_path, target_family="generic")
    assert count == 1

    raw_text = output_path.read_text(encoding="utf-8")
    assert "\\u" not in raw_text
    for snippet in ("financiële", "één", "coördinatoren", "cliënt", "België"):
        assert snippet in raw_text

    lines = [line for line in raw_text.splitlines() if line]
    assert len(lines) == 1
    record = json.loads(lines[0])

    assert record["chunk_id"] == chunk.chunk_id
    assert record["doc_family_id"] == chunk.doc_family_id
    assert record["language"] == "nl"
    assert record["doc_type"] == "national_statute"
    assert record["prompt_version"] == PROMPT_VERSION
    assert record["target_family"] == "generic"
    assert record["chat_template_kwargs"] == {}

    messages = record["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert "Language: nl" in messages[1]["content"]

    assistant_content = messages[2]["content"]
    assert ": " not in assistant_content
    parsed = ExtractionResult.model_validate_json(assistant_content)
    assert parsed == target


@pytest.mark.parametrize("family", ["qwen3_4b", "qwen3_8b"])
def test_qwen3_families_disable_thinking(family: str) -> None:
    chunk, target = _sample_dutch_pair()
    record = format_sft_example(chunk, target, target_family=family)
    assert record["target_family"] == family
    assert record["chat_template_kwargs"] == {"enable_thinking": False}
    record["chat_template_kwargs"]["enable_thinking"] = True
    assert MODEL_FAMILIES[family]["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("family", ["ministral3_3b", "ministral3_8b"])
def test_ministral3_families_have_empty_template_kwargs(family: str) -> None:
    chunk, target = _sample_dutch_pair()
    record = format_sft_example(chunk, target, target_family=family, compact_json=False)
    assert record["target_family"] == family
    assert record["chat_template_kwargs"] == {}
    assistant_content = record["messages"][2]["content"]
    assert ": " in assistant_content
    assert ExtractionResult.model_validate_json(assistant_content) == target


def test_unknown_target_family_raises(tmp_path: Path) -> None:
    chunk, target = _sample_dutch_pair()
    with pytest.raises(ValueError, match="Unknown target_family"):
        format_sft_example(chunk, target, target_family="unknown_model")
    with pytest.raises(ValueError, match="Unknown target_family"):
        write_sft_jsonl([], tmp_path / "empty.jsonl", target_family="unknown_model")
