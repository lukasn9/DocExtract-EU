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
    for command in (
        "version",
        "ingest",
        "split",
        "distil",
        "format-sft",
        "benchmark",
        "train",
        "export-gguf",
        "report",
    ):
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


def test_cli_format_sft_writes_all_families(tmp_path: Path) -> None:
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
                evidence=Evidence(article="Art. 35", recital=None, quote="large-scale monitoring"),
                needs_human_review=False,
            )
        ],
        summary=Summary(executive_bullets=["Requires a DPIA."], open_questions=[]),
    )
    distil_path = tmp_path / "distil.jsonl"
    distil_path.write_text(
        json.dumps(
            {
                "chunk_id": chunk.chunk_id,
                "chunk": chunk.model_dump(mode="json"),
                "result": target.model_dump(mode="json"),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "sft"
    result = runner.invoke(
        app,
        ["format-sft", str(distil_path), str(out_dir), "--split-name", "train"],
    )
    assert result.exit_code == 0, result.output
    for fam in ("ministral3_3b", "ministral3_8b", "qwen3_4b", "qwen3_8b"):
        assert (out_dir / fam / "train.jsonl").is_file()


def test_training_notebook_qlora_merge_and_baseline_paths() -> None:
    nb_path = REPO_ROOT / "notebooks/training.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    select_cell = next(c for c in nb["cells"] if c.get("id") == "select-config")
    ns: dict[str, object] = {}
    exec("".join(select_cell["source"]), ns)
    merged = ns["merged_cfg"]
    assert isinstance(merged, dict)
    assert merged["model_name"] == "mistralai/Ministral-3-3B-Instruct-2512-BF16"
    assert merged["target_family"] == "ministral3_3b"
    assert merged["load_in_4bit"] is True
    assert merged["output_dir"] == "outputs/ministral3_3b_lora_v2_qlora"
    assert merged["save_strategy"] == "steps"
    assert merged["eval_strategy"] == "steps"
    assert merged["save_steps"] == merged["eval_steps"] == 30
    assert merged["save_total_limit"] == 4
    assert merged["load_best_model_at_end"] is True
    assert merged["metric_for_best_model"] == "eval_loss"
    assert merged["greater_is_better"] is False

    save_cell = next(c for c in nb["cells"] if c.get("id") == "save-summary")
    assert "adapter_config.json" in "".join(save_cell["source"])

    train_outputs = set()
    for name in ("ministral3_3b.yaml", "ministral3_8b.yaml", "qwen3_4b.yaml", "qwen3_8b.yaml"):
        cfg = yaml.safe_load((REPO_ROOT / "configs/train" / name).read_text(encoding="utf-8"))
        train_outputs.add(cfg["output_dir"])
    raw = yaml.safe_load((REPO_ROOT / "configs/eval/baselines.yaml").read_text(encoding="utf-8"))
    for entry in raw["models"]:
        if entry["lora_path"] is not None:
            assert entry["lora_path"] in train_outputs


def test_load_dotenv_file(tmp_path: Path, monkeypatch) -> None:
    from docextract_eu.cli import load_dotenv_file

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment line\n"
        "\n"
        "TEST_UNQUOTED=abc123\n"
        'TEST_DOUBLE="quoted value"\n'
        "TEST_SINGLE='single value'\n"
        "TEST_EXISTING=from_file\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("TEST_UNQUOTED", raising=False)
    monkeypatch.delenv("TEST_DOUBLE", raising=False)
    monkeypatch.delenv("TEST_SINGLE", raising=False)
    monkeypatch.setenv("TEST_EXISTING", "from_shell")

    load_dotenv_file(env_file)

    assert __import__("os").environ["TEST_UNQUOTED"] == "abc123"
    assert __import__("os").environ["TEST_DOUBLE"] == "quoted value"
    assert __import__("os").environ["TEST_SINGLE"] == "single value"
    assert __import__("os").environ["TEST_EXISTING"] == "from_shell"
