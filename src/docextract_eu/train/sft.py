"""LoRA and QLoRA supervised fine-tuning runner for DocExtract-EU."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

ALLOWED_ROLES: frozenset[str] = frozenset({"system", "user", "assistant"})


class TrainConfig(BaseModel):
    """Configuration contract for LoRA and QLoRA SFT training runs."""

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(min_length=1)
    target_family: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    train_file: str = Field(min_length=1)
    val_file: str = Field(min_length=1)

    max_seq_length: int = Field(default=8192, gt=0)
    bf16: bool = True
    fp16: bool = False
    load_in_4bit: bool = False
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16"

    r: int = Field(default=32, gt=0)
    lora_alpha: int = Field(default=64, gt=0)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    lora_bias: Literal["none", "all", "lora_only"] = "none"
    target_modules: list[str] = Field(
        default_factory=lambda: list(DEFAULT_TARGET_MODULES),
        min_length=1,
    )

    num_train_epochs: float = Field(default=3.0, gt=0)
    per_device_train_batch_size: int = Field(default=1, gt=0)
    per_device_eval_batch_size: int = Field(default=1, gt=0)
    gradient_accumulation_steps: int = Field(default=8, gt=0)
    gradient_checkpointing: bool = True
    learning_rate: float = Field(default=1.5e-4, gt=0)
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0)
    optim: str = "adamw_torch"
    logging_steps: int = Field(default=10, gt=0)
    eval_strategy: str = "epoch"
    eval_steps: float | int | None = Field(default=None, gt=0)
    save_strategy: str = "epoch"
    save_steps: float | int | None = Field(default=None, gt=0)
    save_total_limit: int = Field(default=2, gt=0)
    load_best_model_at_end: bool = False
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    seed: int = 42
    completion_only_loss: bool = True
    packing: bool = False
    group_by_length: bool = True
    attn_implementation: str = "sdpa"
    report_to: str = "none"
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_precision(self) -> TrainConfig:
        if self.bf16 and self.fp16:
            raise ValueError("bf16 and fp16 cannot both be enabled")
        return self


def load_train_config(path: Path) -> TrainConfig:
    """Load and validate a training configuration from a YAML file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Training config at {path} must be a YAML mapping")
    return TrainConfig.model_validate(raw)


def build_lora_kwargs(cfg: TrainConfig) -> dict[str, object]:
    """Build keyword arguments suitable for ``peft.LoraConfig``."""
    return {
        "r": cfg.r,
        "lora_alpha": cfg.lora_alpha,
        "lora_dropout": cfg.lora_dropout,
        "bias": cfg.lora_bias,
        "task_type": "CAUSAL_LM",
        "target_modules": list(cfg.target_modules),
    }


def _validate_messages(record: object, line_number: int, path: Path) -> None:
    if not isinstance(record, dict):
        raise ValueError(f"{path}:{line_number} must be a JSON object")
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{path}:{line_number} must contain a non-empty 'messages' list")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"{path}:{line_number} message {idx} must be an object")
        role = msg.get("role")
        content = msg.get("content")
        if role not in ALLOWED_ROLES:
            raise ValueError(f"{path}:{line_number} message {idx} has invalid role: {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"{path}:{line_number} message {idx} must have non-empty string content"
            )

    last_msg = messages[-1]
    if last_msg["role"] != "assistant":
        raise ValueError(f"{path}:{line_number} must end with an assistant message")
    try:
        parsed_content = json.loads(last_msg["content"])
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{path}:{line_number} final assistant message is not valid JSON: {exc}"
        ) from exc
    if not isinstance(parsed_content, dict):
        raise ValueError(f"{path}:{line_number} final assistant JSON must be an object")


def validate_sft_jsonl(path: Path, max_samples: int = 5) -> dict[str, int]:
    """Validate that SFT JSONL records contain valid messages ending with assistant JSON."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"SFT dataset file not found: {file_path}")

    total_records = 0
    checked_records = 0
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            total_records += 1
            if max_samples <= 0 or checked_records < max_samples:
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{file_path}:{line_number} is invalid JSON: {exc}") from exc
                _validate_messages(record, line_number, file_path)
                checked_records += 1

    if total_records == 0:
        raise ValueError(f"SFT dataset file is empty: {file_path}")

    return {
        "total_records": total_records,
        "checked_records": checked_records,
        "valid_records": checked_records,
        "assistant_json_records": checked_records,
    }


def _build_sft_config_kwargs(
    cfg: TrainConfig,
    sft_config_cls: Any,
) -> tuple[dict[str, Any], bool]:
    params = inspect.signature(sft_config_cls.__init__).parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {
        "output_dir": cfg.output_dir,
        "num_train_epochs": cfg.num_train_epochs,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "gradient_checkpointing": cfg.gradient_checkpointing,
        "learning_rate": cfg.learning_rate,
        "lr_scheduler_type": cfg.lr_scheduler_type,
        "weight_decay": cfg.weight_decay,
        "max_grad_norm": cfg.max_grad_norm,
        "optim": cfg.optim,
        "logging_steps": cfg.logging_steps,
        "save_strategy": cfg.save_strategy,
        "save_total_limit": cfg.save_total_limit,
        "bf16": cfg.bf16,
        "fp16": cfg.fp16,
        "seed": cfg.seed,
        "packing": cfg.packing,
        "group_by_length": cfg.group_by_length,
        "report_to": cfg.report_to,
    }
    if cfg.save_steps is not None:
        kwargs["save_steps"] = cfg.save_steps
    if cfg.eval_steps is not None:
        kwargs["eval_steps"] = cfg.eval_steps
    if cfg.load_best_model_at_end:
        kwargs["load_best_model_at_end"] = True
        kwargs["metric_for_best_model"] = cfg.metric_for_best_model
        kwargs["greater_is_better"] = cfg.greater_is_better
    if cfg.gradient_checkpointing and "gradient_checkpointing_kwargs" in params:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if "warmup_ratio" in params or has_var_kw:
        kwargs["warmup_ratio"] = cfg.warmup_ratio
    elif "warmup_steps" in params:
        kwargs["warmup_steps"] = cfg.warmup_ratio

    if "max_length" in params:
        kwargs["max_length"] = cfg.max_seq_length
    elif "max_seq_length" in params:
        kwargs["max_seq_length"] = cfg.max_seq_length

    if "eval_strategy" in params:
        kwargs["eval_strategy"] = cfg.eval_strategy
    elif "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = cfg.eval_strategy

    completion_only_enabled = False
    if cfg.completion_only_loss and "completion_only_loss" in params:
        kwargs["completion_only_loss"] = True
        completion_only_enabled = True

    if not has_var_kw:
        kwargs = {k: v for k, v in kwargs.items() if k in params}

    return kwargs, completion_only_enabled


def _format_dataset(
    dataset: Any,
    tokenizer: Any,
    chat_template_kwargs: dict[str, Any],
    completion_only_enabled: bool,
) -> Any:
    eos_token = tokenizer.eos_token or ""

    def _to_prompt_completion(example: dict[str, Any]) -> dict[str, str]:
        messages = example["messages"]
        prompt = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True,
            **chat_template_kwargs,
        )
        completion = f"{messages[-1]['content']}{eos_token}"
        return {"prompt": prompt, "completion": completion}

    def _to_text(example: dict[str, Any]) -> dict[str, str]:
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
            **chat_template_kwargs,
        )
        return {"text": text}

    mapper = _to_prompt_completion if completion_only_enabled else _to_text
    return dataset.map(mapper, remove_columns=dataset.column_names)


def _is_multimodal_mistral3(
    model_name: str,
    target_family: str,
    model_type: str | None = None,
) -> bool:
    if model_type == "mistral3":
        return True
    if target_family.lower().startswith("ministral3"):
        return True
    lowered = model_name.lower()
    return "ministral-3" in lowered or "ministral3" in lowered


def _select_model_loader(cfg: TrainConfig, auto_config: Any, transformers_mod: Any) -> Any:
    model_type = getattr(auto_config, "model_type", None)
    if _is_multimodal_mistral3(cfg.model_name, cfg.target_family, model_type):
        for attr in ("AutoModelForImageTextToText", "Mistral3ForConditionalGeneration"):
            loader = getattr(transformers_mod, attr, None)
            if loader is not None:
                return loader
    return transformers_mod.AutoModelForCausalLM


def run_sft(cfg: TrainConfig, dry_run: bool = False) -> dict[str, object]:
    """Validate config and datasets, then optionally run LoRA/QLoRA SFT training."""
    train_stats = validate_sft_jsonl(Path(cfg.train_file))
    val_stats = validate_sft_jsonl(Path(cfg.val_file))
    lora_kwargs = build_lora_kwargs(cfg)

    if dry_run:
        return {
            "status": "dry_run_ok",
            "model_name": cfg.model_name,
            "target_family": cfg.target_family,
            "output_dir": cfg.output_dir,
            "load_in_4bit": cfg.load_in_4bit,
            "bf16": cfg.bf16,
            "fp16": cfg.fp16,
            "max_seq_length": cfg.max_seq_length,
            "completion_only_loss": cfg.completion_only_loss,
            "chat_template_kwargs": dict(cfg.chat_template_kwargs),
            "lora_kwargs": lora_kwargs,
            "train_validation": train_stats,
            "val_validation": val_stats,
        }

    import torch
    import transformers
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    model_dtype = torch.bfloat16 if cfg.bf16 else (torch.float16 if cfg.fp16 else torch.float32)

    quantization_config = None
    if cfg.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=dtype_map[cfg.bnb_4bit_compute_dtype],
        )

    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    except Exception:
        processor = AutoProcessor.from_pretrained(cfg.model_name)
        tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "torch_dtype": model_dtype,
        "device_map": {"": 0} if torch.cuda.is_available() else "auto",
    }
    if cfg.attn_implementation:
        model_kwargs["attn_implementation"] = cfg.attn_implementation
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config

    auto_config = AutoConfig.from_pretrained(cfg.model_name)
    model_loader = _select_model_loader(cfg, auto_config, transformers)
    model = model_loader.from_pretrained(cfg.model_name, **model_kwargs)
    model.config.use_cache = False
    for param_name, param in model.named_parameters():
        if "vision" in param_name or "multi_modal_projector" in param_name:
            param.requires_grad = False

    raw_datasets = load_dataset(
        "json",
        data_files={"train": cfg.train_file, "validation": cfg.val_file},
    )

    sft_kwargs, completion_only_enabled = _build_sft_config_kwargs(cfg, SFTConfig)
    train_dataset = _format_dataset(
        raw_datasets["train"],
        tokenizer,
        cfg.chat_template_kwargs,
        completion_only_enabled,
    )
    eval_dataset = _format_dataset(
        raw_datasets["validation"],
        tokenizer,
        cfg.chat_template_kwargs,
        completion_only_enabled,
    )

    peft_config = LoraConfig(**lora_kwargs)
    sft_config = SFTConfig(**sft_kwargs)

    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_config,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "peft_config": peft_config,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    train_result = trainer.train()
    output_path = Path(cfg.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    metrics = getattr(train_result, "metrics", {}) or {}
    return {
        "status": "completed",
        "model_name": cfg.model_name,
        "target_family": cfg.target_family,
        "output_dir": str(output_path),
        "completion_only_loss_enabled": completion_only_enabled,
        "train_loss": metrics.get("train_loss"),
        "best_model_checkpoint": getattr(trainer.state, "best_model_checkpoint", None),
        "best_metric": getattr(trainer.state, "best_metric", None),
        "train_validation": train_stats,
        "val_validation": val_stats,
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for SFT training and dry-run validation."""
    parser = argparse.ArgumentParser(description="Run LoRA or QLoRA SFT training.")
    parser.add_argument("--config", type=Path, required=True, help="Path to training YAML config.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and datasets only.")
    parser.add_argument("--train-file", type=str, default=None, help="Override train JSONL path.")
    parser.add_argument(
        "--val-file", type=str, default=None, help="Override validation JSONL path."
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory.")
    args = parser.parse_args(argv)

    cfg = load_train_config(args.config)
    overrides: dict[str, str] = {}
    if args.train_file is not None:
        overrides["train_file"] = args.train_file
    if args.val_file is not None:
        overrides["val_file"] = args.val_file
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir
    if overrides:
        cfg = cfg.model_copy(update=overrides)

    summary = run_sft(cfg, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
