"""Tests for training YAML configs and SFT runner validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from docextract_eu.train.sft import (
    DEFAULT_TARGET_MODULES,
    TrainConfig,
    build_lora_kwargs,
    load_train_config,
    run_sft,
    validate_sft_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs" / "train"

STUDENT_CONFIGS = (
    "ministral3_3b.yaml",
    "ministral3_8b.yaml",
    "qwen3_4b.yaml",
    "qwen3_8b.yaml",
)
ALL_CONFIGS = (*STUDENT_CONFIGS, "qlora_t4.yaml")


@pytest.mark.parametrize("filename", ALL_CONFIGS)
def test_all_configs_load_and_validate(filename: str) -> None:
    cfg = load_train_config(CONFIG_DIR / filename)
    assert isinstance(cfg, TrainConfig)
    assert cfg.r == 32
    assert cfg.lora_alpha == 64
    assert cfg.lora_dropout == pytest.approx(0.05)
    assert tuple(cfg.target_modules) == DEFAULT_TARGET_MODULES
    assert cfg.num_train_epochs == 3
    assert cfg.lr_scheduler_type == "cosine"
    assert cfg.warmup_ratio == pytest.approx(0.05)
    assert cfg.seed == 42
    assert cfg.completion_only_loss is True


@pytest.mark.parametrize(
    ("filename", "expected_lr", "expected_model"),
    [
        ("ministral3_3b.yaml", 1.5e-4, "mistralai/Ministral-3-3B-Instruct-2512-BF16"),
        ("ministral3_8b.yaml", 1.0e-4, "mistralai/Ministral-3-8B-Instruct-2512-BF16"),
        ("qwen3_4b.yaml", 1.5e-4, "Qwen/Qwen3-4B"),
        ("qwen3_8b.yaml", 1.0e-4, "Qwen/Qwen3-8B"),
    ],
)
def test_student_config_hyperparameters(
    filename: str,
    expected_lr: float,
    expected_model: str,
) -> None:
    cfg = load_train_config(CONFIG_DIR / filename)
    assert cfg.model_name == expected_model
    assert cfg.max_seq_length == 8192
    assert cfg.bf16 is True
    assert cfg.fp16 is False
    assert cfg.load_in_4bit is False
    assert cfg.learning_rate == pytest.approx(expected_lr)


@pytest.mark.parametrize("filename", ("qwen3_4b.yaml", "qwen3_8b.yaml"))
def test_qwen3_configs_disable_thinking(filename: str) -> None:
    cfg = load_train_config(CONFIG_DIR / filename)
    assert cfg.chat_template_kwargs == {"enable_thinking": False}


def test_qlora_t4_enables_four_bit_mode() -> None:
    cfg = load_train_config(CONFIG_DIR / "qlora_t4.yaml")
    assert cfg.load_in_4bit is True
    assert cfg.bnb_4bit_quant_type == "nf4"
    assert cfg.bf16 is False
    assert cfg.fp16 is True
    assert cfg.max_seq_length == 4096
    assert cfg.per_device_train_batch_size == 1
    assert cfg.gradient_accumulation_steps == 8


def test_train_config_rejects_bf16_and_fp16_together() -> None:
    with pytest.raises(ValidationError):
        TrainConfig(
            model_name="Qwen/Qwen3-4B",
            target_family="qwen3_4b",
            output_dir="outputs/test",
            train_file="train.jsonl",
            val_file="val.jsonl",
            bf16=True,
            fp16=True,
        )


def test_build_lora_kwargs() -> None:
    cfg = load_train_config(CONFIG_DIR / "ministral3_3b.yaml")
    kwargs = build_lora_kwargs(cfg)
    assert kwargs == {
        "r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": list(DEFAULT_TARGET_MODULES),
    }


def _write_synthetic_sft(path: Path, count: int = 2) -> None:
    lines = []
    for idx in range(count):
        record = {
            "messages": [
                {"role": "system", "content": "Extract structured regulatory fields as JSON."},
                {"role": "user", "content": f"Article {idx + 1} text."},
                {"role": "assistant", "content": json.dumps({"article": idx + 1, "fields": []})},
            ]
        }
        lines.append(json.dumps(record, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_run_sft_dry_run_without_ml_imports(tmp_path: Path) -> None:
    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "val.jsonl"
    _write_synthetic_sft(train_path, count=3)
    _write_synthetic_sft(val_path, count=1)

    cfg = load_train_config(CONFIG_DIR / "qwen3_4b.yaml").model_copy(
        update={
            "train_file": str(train_path),
            "val_file": str(val_path),
            "output_dir": str(tmp_path / "out"),
        }
    )

    had_torch = "torch" in sys.modules
    had_transformers = "transformers" in sys.modules
    result = run_sft(cfg, dry_run=True)

    assert result["status"] == "dry_run_ok"
    assert result["train_validation"]["total_records"] == 3
    assert result["val_validation"]["total_records"] == 1
    assert result["chat_template_kwargs"] == {"enable_thinking": False}
    if not had_torch:
        assert "torch" not in sys.modules
    if not had_transformers:
        assert "transformers" not in sys.modules


def test_validate_sft_jsonl_rejects_invalid_assistant_json(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.jsonl"
    bad_record = {
        "messages": [
            {"role": "user", "content": "Extract fields."},
            {"role": "assistant", "content": "not valid json"},
        ]
    }
    bad_path.write_text(json.dumps(bad_record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="not valid JSON"):
        validate_sft_jsonl(bad_path)


def test_is_multimodal_mistral3_detection() -> None:
    from docextract_eu.train.sft import _is_multimodal_mistral3

    assert _is_multimodal_mistral3("mistralai/Ministral-3-3B-Instruct-2512-BF16", "ministral3_3b")
    assert _is_multimodal_mistral3("mistralai/Ministral-3-8B-Instruct-2512-BF16", "ministral3_8b")
    assert _is_multimodal_mistral3("custom/model", "custom", model_type="mistral3")
    assert not _is_multimodal_mistral3("Qwen/Qwen3-4B", "qwen3_4b")
    assert not _is_multimodal_mistral3("Qwen/Qwen3-8B", "qwen3_8b")


def test_build_sft_config_kwargs_maps_warmup_ratio_to_warmup_steps() -> None:
    from docextract_eu.train.sft import _build_sft_config_kwargs

    class DummySFTConfigV5:
        def __init__(
            self,
            output_dir: str,
            num_train_epochs: float,
            warmup_steps: float = 0,
            max_length: int = 1024,
            eval_strategy: str = "no",
            completion_only_loss: bool = False,
        ) -> None:
            self.output_dir = output_dir

    cfg = load_train_config(CONFIG_DIR / "ministral3_3b.yaml")
    kwargs, completion_only = _build_sft_config_kwargs(cfg, DummySFTConfigV5)

    assert "warmup_ratio" not in kwargs
    assert kwargs["warmup_steps"] == cfg.warmup_ratio
    assert kwargs["max_length"] == cfg.max_seq_length
    assert kwargs["eval_strategy"] == cfg.eval_strategy
    assert completion_only is True
    assert "learning_rate" not in kwargs


@pytest.mark.parametrize("filename", STUDENT_CONFIGS)
def test_student_configs_enable_sdpa_and_group_by_length(filename: str) -> None:
    from docextract_eu.train.sft import _build_sft_config_kwargs

    class DummySFTConfigWithPerf:
        def __init__(
            self,
            output_dir: str,
            group_by_length: bool = False,
            gradient_checkpointing_kwargs: dict[str, bool] | None = None,
        ) -> None:
            self.output_dir = output_dir

    cfg = load_train_config(CONFIG_DIR / filename)
    assert cfg.attn_implementation == "sdpa"
    assert cfg.group_by_length is True
    kwargs, _ = _build_sft_config_kwargs(cfg, DummySFTConfigWithPerf)
    assert kwargs["group_by_length"] is True
    assert kwargs["gradient_checkpointing_kwargs"] == {"use_reentrant": False}


def test_build_sft_config_kwargs_passes_step_checkpoints() -> None:
    from docextract_eu.train.sft import _build_sft_config_kwargs

    class DummySFTConfigSteps:
        def __init__(
            self,
            output_dir: str,
            save_strategy: str = "epoch",
            save_steps: float = 500,
            eval_strategy: str = "epoch",
            eval_steps: float = 500,
            save_total_limit: int = 2,
            load_best_model_at_end: bool = False,
            metric_for_best_model: str = "eval_loss",
            greater_is_better: bool = False,
        ) -> None:
            self.output_dir = output_dir

    cfg = load_train_config(CONFIG_DIR / "ministral3_3b.yaml").model_copy(
        update={
            "save_strategy": "steps",
            "save_steps": 30,
            "eval_strategy": "steps",
            "eval_steps": 30,
            "save_total_limit": 4,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
        }
    )
    kwargs, _ = _build_sft_config_kwargs(cfg, DummySFTConfigSteps)
    assert kwargs["save_strategy"] == "steps"
    assert kwargs["save_steps"] == 30
    assert kwargs["eval_strategy"] == "steps"
    assert kwargs["eval_steps"] == 30
    assert kwargs["save_total_limit"] == 4
    assert kwargs["load_best_model_at_end"] is True
    assert kwargs["metric_for_best_model"] == "eval_loss"
    assert kwargs["greater_is_better"] is False
