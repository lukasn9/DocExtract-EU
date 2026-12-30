import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from docextract_eu.cli import app
from docextract_eu.eval.runners import ModelSpec
from docextract_eu.prompts import build_messages
from docextract_eu.schema import (
    DocumentChunk,
    DocumentMetadata,
    Evidence,
    ExtractedField,
    ExtractionResult,
    Summary,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def test_cli_help_lists_subcommands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("version", "benchmark", "split", "distil", "train", "report"):
        assert command in result.output


def test_cli_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == "0.1.0"


def test_cli_train_dry_run(tmp_path: Path) -> None:
    chunk = DocumentChunk(
        chunk_id="c1",
        doc_id="d1",
        doc_family_id="fam1",
        title="GDPR",
        doc_type="regulation",
        language="en",
        section_heading="Article 35",
        text="Article 35 requires a DPIA for large-scale monitoring.",
        char_count=53,
        approx_tokens=14,
        sha256="b" * 64,
    )
    target = ExtractionResult(
        document=DocumentMetadata(
            title="GDPR",
            doc_type="regulation",
            language="en",
            effective_date="2018-05-25",
            applicability_status="in_force",
        ),
        fields=[
            ExtractedField(
                field_name="dpia_required_trigger",
                value="Large-scale monitoring",
                obligation_type="conditional",
                status="extracted",
                evidence=Evidence(
                    article="Art. 35",
                    recital=None,
                    quote="large-scale monitoring",
                ),
                needs_human_review=False,
            )
        ],
        summary=Summary(
            executive_bullets=["Requires a DPIA for large-scale monitoring."],
            open_questions=[],
        ),
    )
    messages = build_messages(chunk)
    messages.append({"role": "assistant", "content": target.model_dump_json()})
    sft_file = tmp_path / "train.jsonl"
    sft_file.write_text(json.dumps({"messages": messages}) + "\n", encoding="utf-8")

    cfg_path = tmp_path / "cfg.yaml"
    base_cfg = yaml.safe_load(
        (REPO_ROOT / "configs/train/ministral3_3b.yaml").read_text(encoding="utf-8")
    )
    base_cfg["train_file"] = str(sft_file)
    base_cfg["val_file"] = str(sft_file)
    cfg_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    result = runner.invoke(app, ["train", str(cfg_path), "--dry-run"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["status"] == "dry_run_ok"


def test_baselines_yaml_validates_against_model_spec() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs/eval/baselines.yaml").read_text(encoding="utf-8"))
    models = raw["models"]
    assert len(models) == 16
    for entry in models:
        spec = ModelSpec.model_validate(entry)
        assert spec.name
