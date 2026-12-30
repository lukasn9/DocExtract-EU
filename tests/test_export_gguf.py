"""Tests for LoRA merge and calibrated GGUF export helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from docextract_eu.train.export_gguf import (
    build_gguf_commands,
    build_gguf_filename,
    build_imatrix_calibration_text,
    build_imatrix_command,
    build_llama_server_command,
    export_lora_to_gguf,
    find_first_adapter,
    infer_sft_family,
    resolve_base_model,
)


def _write_adapter_config(adapter_dir: Path, base_model: str) -> None:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    payload = {"base_model_name_or_path": base_model, "r": 32}
    (adapter_dir / "adapter_config.json").write_text(json.dumps(payload), encoding="utf-8")


def _write_sample_sft(sft_path: Path) -> None:
    records = [
        {
            "language": "en",
            "messages": [
                {"role": "system", "content": "SYSTEM_SCHEMA_HEADER"},
                {"role": "user", "content": "Article 35 requires a DPIA."},
                {"role": "assistant", "content": '{"document":{"language":"en"}}'},
            ],
        },
        {
            "language": "en",
            "messages": [
                {"role": "system", "content": "SYSTEM_SCHEMA_HEADER"},
                {"role": "user", "content": "Article 33 breach notice within 72 hours."},
                {"role": "assistant", "content": '{"document":{"language":"en"}}'},
            ],
        },
        {
            "language": "nl",
            "messages": [
                {"role": "system", "content": "SYSTEM_SCHEMA_HEADER"},
                {"role": "user", "content": "Uitvoeringswet AVG artikel 22 regels."},
                {"role": "assistant", "content": '{"document":{"language":"nl"}}'},
            ],
        },
        {
            "language": "nl",
            "messages": [
                {"role": "system", "content": "SYSTEM_SCHEMA_HEADER"},
                {"role": "user", "content": "Autoriteit Persoonsgegevens richtsnoeren."},
                {"role": "assistant", "content": '{"document":{"language":"nl"}}'},
            ],
        },
    ]
    sft_path.write_text(
        "\n".join(json.dumps(rec, ensure_ascii=False) for rec in records) + "\n",
        encoding="utf-8",
    )


def test_resolve_base_model_reads_config_and_override(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "ckpt"
    _write_adapter_config(adapter_dir, "mistralai/Ministral-3-8B-Instruct-2512-BF16")

    assert resolve_base_model(adapter_dir) == "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    assert resolve_base_model(adapter_dir, base_model="Qwen/Qwen3-4B") == "Qwen/Qwen3-4B"


def test_resolve_base_model_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_base_model(tmp_path / "missing")


def test_build_gguf_commands(tmp_path: Path) -> None:
    merged_dir = tmp_path / "merged"
    llama_dir = tmp_path / "llama.cpp"
    out_gguf = tmp_path / "out" / "model.gguf"

    convert_cmd, quant_cmd = build_gguf_commands(
        merged_dir, llama_dir, out_gguf, quant_type="Q8_0", outtype="bf16"
    )
    assert "convert_hf_to_gguf.py" in convert_cmd[1]
    assert str(merged_dir) in convert_cmd
    assert "--outtype" in convert_cmd
    assert quant_cmd[0].endswith("llama-quantize")
    assert quant_cmd[-1] == "Q8_0"
    assert quant_cmd[-2] == str(out_gguf)


def test_build_gguf_commands_sota_extraction_recipe(tmp_path: Path) -> None:
    merged_dir = tmp_path / "merged"
    llama_dir = tmp_path / "llama.cpp"
    out_gguf = tmp_path / "out" / "model.gguf"
    imatrix = tmp_path / "out" / "model.imatrix.gguf"

    _, quant_cmd = build_gguf_commands(
        merged_dir,
        llama_dir,
        out_gguf,
        quant_type="Q4_K_M",
        recipe="sota_extraction",
        imatrix_path=imatrix,
    )
    assert "--imatrix" in quant_cmd
    assert str(imatrix) in quant_cmd
    assert "--output-tensor-type" in quant_cmd
    assert "Q8_0" in quant_cmd
    assert "--token-embedding-type" in quant_cmd
    assert "attn_v=q6_k" in quant_cmd
    assert "ffn_down=q6_k" in quant_cmd
    assert quant_cmd[-2:] == [str(out_gguf), "Q4_K_M"]


def test_build_imatrix_and_server_commands(tmp_path: Path) -> None:
    llama_dir = tmp_path / "llama.cpp"
    unquantised = tmp_path / "model-bf16.gguf"
    calib = tmp_path / "calib.txt"
    imatrix = tmp_path / "model.imatrix.gguf"
    final_gguf = tmp_path / "model.gguf"

    imatrix_cmd = build_imatrix_command(
        unquantised, llama_dir, calib, imatrix, chunks=80, ctx_size=512, n_gpu_layers=99
    )
    assert imatrix_cmd[0].endswith("llama-imatrix")
    assert "--chunks" in imatrix_cmd and "80" in imatrix_cmd
    assert "-ngl" in imatrix_cmd and "99" in imatrix_cmd

    server_cmd = build_llama_server_command(final_gguf, llama_cpp_dir=llama_dir)
    assert server_cmd[0].endswith("llama-server")
    assert "--cache-type-k" in server_cmd and "q8_0" in server_cmd
    assert "--flash-attn" in server_cmd and "on" in server_cmd
    assert "--spec-type" in server_cmd and "ngram-map-k4v" in server_cmd


def test_build_imatrix_calibration_text_balances_languages(tmp_path: Path) -> None:
    sft_path = tmp_path / "train.jsonl"
    _write_sample_sft(sft_path)
    out_txt = tmp_path / "calib.txt"

    summary = build_imatrix_calibration_text(
        sft_files=sft_path,
        output_path=out_txt,
        max_records=4,
        include_system_prompt_every=2,
    )
    assert out_txt.is_file()
    content = out_txt.read_text(encoding="utf-8")
    assert summary["domain_records"] == 4
    assert summary["language_counts"] == {"en": 2, "nl": 2}
    assert summary["general_blocks"] == 4
    assert content.count("SYSTEM_SCHEMA_HEADER") == 2
    assert "Article 35 requires a DPIA." in content
    assert "Uitvoeringswet AVG artikel 22 regels." in content


@pytest.mark.parametrize(
    ("base_model", "expected_mistral3"),
    [
        ("mistralai/Ministral-3-8B-Instruct-2512-BF16", True),
        ("Qwen/Qwen3-8B", False),
    ],
)
def test_export_lora_to_gguf_dry_run(
    tmp_path: Path,
    base_model: str,
    expected_mistral3: bool,
) -> None:
    adapter_dir = tmp_path / "adapter"
    _write_adapter_config(adapter_dir, base_model)
    merged_dir = tmp_path / "merged"
    llama_dir = tmp_path / "llama.cpp"
    out_gguf = tmp_path / "export.gguf"

    had_torch = "torch" in sys.modules
    had_peft = "peft" in sys.modules
    result = export_lora_to_gguf(
        adapter_dir=adapter_dir,
        merged_dir=merged_dir,
        output_gguf=out_gguf,
        llama_cpp_dir=llama_dir,
        quant_type="Q4_K_M",
        dry_run=True,
    )

    assert result["status"] == "dry_run_ok"
    assert result["base_model"] == base_model
    assert result["is_multimodal_mistral3"] is expected_mistral3
    assert len(result["commands"]) == 2
    if not had_torch:
        assert "torch" not in sys.modules
    if not had_peft:
        assert "peft" not in sys.modules


def test_export_lora_to_gguf_sota_recipe_dry_run(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "adapter"
    _write_adapter_config(adapter_dir, "Qwen/Qwen3-4B")
    sft_path = tmp_path / "train.jsonl"
    _write_sample_sft(sft_path)

    result = export_lora_to_gguf(
        adapter_dir=adapter_dir,
        merged_dir=tmp_path / "merged",
        output_gguf=tmp_path / "export.gguf",
        llama_cpp_dir=tmp_path / "llama.cpp",
        quant_type="Q4_K_M",
        recipe="sota_extraction",
        calibration_sft=sft_path,
        dry_run=True,
    )
    assert result["status"] == "dry_run_ok"
    assert result["recipe"] == "sota_extraction"
    commands = result["commands"]
    assert isinstance(commands, list) and len(commands) == 3
    assert commands[1][0].endswith("llama-imatrix")
    assert "--imatrix" in commands[2]
    assert result["recommended_server_command"] is not None

    with pytest.raises(ValueError, match="requires an imatrix"):
        export_lora_to_gguf(
            adapter_dir=adapter_dir,
            merged_dir=tmp_path / "merged",
            output_gguf=tmp_path / "export.gguf",
            llama_cpp_dir=tmp_path / "llama.cpp",
            recipe="sota_extraction",
            dry_run=True,
        )


def test_find_first_adapter_skips_incomplete_and_finds_valid(tmp_path: Path) -> None:
    outputs_root = tmp_path / "outputs"
    incomplete = outputs_root / "a_empty_lora"
    _write_adapter_config(incomplete, "mistralai/Ministral-3-3B-Instruct-2512-BF16")

    valid = outputs_root / "b_ministral3_8b_lora" / "checkpoint-84"
    _write_adapter_config(valid, "mistralai/Ministral-3-8B-Instruct-2512-BF16")
    (valid / "adapter_model.safetensors").write_bytes(b"weights")

    later = outputs_root / "c_qwen3_4b_lora"
    _write_adapter_config(later, "Qwen/Qwen3-4B")
    (later / "adapter_model.bin").write_bytes(b"weights")

    assert find_first_adapter(outputs_root) == valid

    empty_root = tmp_path / "no_adapters"
    empty_root.mkdir()
    with pytest.raises(FileNotFoundError, match="No valid LoRA adapter"):
        find_first_adapter(empty_root)


@pytest.mark.parametrize(
    ("base_model", "quant_type", "recipe", "expected"),
    [
        (
            "mistralai/Ministral-3-3B-Instruct-2512-BF16",
            "Q4_K_M",
            "default",
            "DocExtract-EU-M_3B_Q4_K_M.gguf",
        ),
        (
            "mistralai/Ministral-3-8B-Instruct-2512-BF16",
            "q8_0",
            "default",
            "DocExtract-EU-M_8B_Q8_0.gguf",
        ),
        (
            "Qwen/Qwen3-4B",
            "Q4_K_M",
            "sota_extraction",
            "DocExtract-EU-Q_4B_Q4_K_M_SOTA.gguf",
        ),
        (
            "Qwen/Qwen3-8B",
            "IQ4_XS",
            "sota_compact",
            "DocExtract-EU-Q_8B_IQ4_XS_SOTA_COMPACT.gguf",
        ),
    ],
)
def test_build_gguf_filename(
    base_model: str, quant_type: str, recipe: str, expected: str
) -> None:
    assert build_gguf_filename(base_model, quant_type, recipe=recipe) == expected


def test_recipe_default_quant_and_work_dir(tmp_path: Path) -> None:
    assert (
        build_gguf_filename("Qwen/Qwen3-8B", None, recipe="sota_compact")
        == "DocExtract-EU-Q_8B_IQ4_XS_SOTA_COMPACT.gguf"
    )

    adapter_dir = tmp_path / "adapter"
    _write_adapter_config(adapter_dir, "Qwen/Qwen3-4B")
    sft_path = tmp_path / "train.jsonl"
    _write_sample_sft(sft_path)
    out_dir = tmp_path / "drive_outputs"
    work_dir = tmp_path / "local_scratch"
    out_gguf = out_dir / "export.gguf"

    result = export_lora_to_gguf(
        adapter_dir=adapter_dir,
        merged_dir=work_dir,
        output_gguf=out_gguf,
        llama_cpp_dir=tmp_path / "llama.cpp",
        quant_type=None,
        recipe="sota_compact",
        calibration_sft=sft_path,
        work_dir=work_dir,
        dry_run=True,
    )
    assert result["quant_type"] == "IQ4_XS"
    expected_unquant = str(work_dir / "export-bf16.gguf")
    assert result["unquantised_gguf"] == expected_unquant
    assert expected_unquant in result["commands"][0]
    assert result["commands"][2][-1] == "IQ4_XS"


@pytest.mark.parametrize(
    ("base_model", "expected"),
    [
        ("mistralai/Ministral-3-3B-Instruct-2512-BF16", "ministral3_3b"),
        ("mistralai/Ministral-3-8B-Instruct-2512-BF16", "ministral3_8b"),
        ("Qwen/Qwen3-4B", "qwen3_4b"),
        ("Qwen/Qwen3-8B", "qwen3_8b"),
    ],
)
def test_infer_sft_family(base_model: str, expected: str) -> None:
    assert infer_sft_family(base_model) == expected
