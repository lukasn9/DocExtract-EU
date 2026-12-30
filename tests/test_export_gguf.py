"""Tests for LoRA merge and GGUF export helper."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from docextract_eu.train.export_gguf import (
    build_gguf_commands,
    build_gguf_filename,
    export_lora_to_gguf,
    find_first_adapter,
    resolve_base_model,
)


def _write_adapter_config(adapter_dir: Path, base_model: str) -> None:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    payload = {"base_model_name_or_path": base_model, "r": 32}
    (adapter_dir / "adapter_config.json").write_text(json.dumps(payload), encoding="utf-8")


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
    ("base_model", "quant_type", "expected"),
    [
        (
            "mistralai/Ministral-3-3B-Instruct-2512-BF16",
            "Q4_K_M",
            "DocExtract-EU-M_3B_Q4_K_M.gguf",
        ),
        (
            "mistralai/Ministral-3-8B-Instruct-2512-BF16",
            "q8_0",
            "DocExtract-EU-M_8B_Q8_0.gguf",
        ),
        ("Qwen/Qwen3-4B", "Q4_K_M", "DocExtract-EU-Q_4B_Q4_K_M.gguf"),
        ("Qwen/Qwen3-8B", "Q8_0", "DocExtract-EU-Q_8B_Q8_0.gguf"),
    ],
)
def test_build_gguf_filename(base_model: str, quant_type: str, expected: str) -> None:
    assert build_gguf_filename(base_model, quant_type) == expected
