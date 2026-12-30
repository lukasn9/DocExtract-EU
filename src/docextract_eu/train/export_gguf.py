"""Merge a trained LoRA adapter into its base model and optionally export to GGUF."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from docextract_eu.train.sft import _is_multimodal_mistral3

_ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")
_SIZE_RE = re.compile(r"(?:^|[-_/])(\d+(?:\.\d+)?)b(?:$|[-_/])", re.IGNORECASE)


def build_gguf_filename(base_model: str, quant_type: str = "Q4_K_M") -> str:
    """Build a standardised DocExtract-EU GGUF filename from base model and quant type."""
    lowered = base_model.lower()
    if "ministral" in lowered or "mistral" in lowered:
        family = "M"
    elif "qwen" in lowered:
        family = "Q"
    else:
        family = "Model"

    size_match = _SIZE_RE.search(base_model)
    size = f"{size_match.group(1)}B" if size_match else "XB"
    quant = quant_type.strip().upper()
    return f"DocExtract-EU-{family}_{size}_{quant}.gguf"


def find_first_adapter(outputs_root: Path = Path("outputs")) -> Path:
    """Return the first populated LoRA adapter directory under outputs_root."""
    root = Path(outputs_root)
    if not root.exists():
        raise FileNotFoundError(f"Outputs directory not found: {root}")

    candidates = sorted(root.rglob("adapter_config.json"))
    for config_path in candidates:
        adapter_dir = config_path.parent
        if any((adapter_dir / name).is_file() for name in _ADAPTER_WEIGHT_FILES):
            return adapter_dir
    raise FileNotFoundError(
        f"No valid LoRA adapter (adapter_config.json + weights) found under {root}"
    )


def resolve_base_model(adapter_dir: Path, base_model: str | None = None) -> str:
    """Resolve the base Hugging Face model ID from an override or adapter_config.json."""
    if base_model is not None and base_model.strip():
        return base_model.strip()

    config_path = Path(adapter_dir) / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Adapter config not found: {config_path}")

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    resolved = raw.get("base_model_name_or_path")
    if not isinstance(resolved, str) or not resolved.strip():
        raise ValueError(f"Missing base_model_name_or_path in {config_path}")
    return resolved.strip()


def build_gguf_commands(
    merged_dir: Path,
    llama_cpp_dir: Path,
    output_gguf: Path,
    quant_type: str = "Q4_K_M",
    outtype: str = "bf16",
) -> tuple[list[str], list[str]]:
    """Build llama.cpp conversion and quantisation command lists."""
    merged_path = Path(merged_dir)
    cpp_path = Path(llama_cpp_dir)
    final_gguf = Path(output_gguf)
    unquantised_gguf = final_gguf.with_name(f"{final_gguf.stem}-{outtype}.gguf")

    convert_cmd = [
        sys.executable,
        str(cpp_path / "convert_hf_to_gguf.py"),
        str(merged_path),
        "--outfile",
        str(unquantised_gguf),
        "--outtype",
        outtype,
    ]
    quantize_cmd = [
        str(cpp_path / "build" / "bin" / "llama-quantize"),
        str(unquantised_gguf),
        str(final_gguf),
        quant_type,
    ]
    return convert_cmd, quantize_cmd


def _select_merge_loader(model_name: str, auto_config: Any, transformers_mod: Any) -> Any:
    model_type = getattr(auto_config, "model_type", None)
    if _is_multimodal_mistral3(model_name, "", model_type):
        for attr in ("AutoModelForImageTextToText", "Mistral3ForConditionalGeneration"):
            loader = getattr(transformers_mod, attr, None)
            if loader is not None:
                return loader
    return transformers_mod.AutoModelForCausalLM


def export_lora_to_gguf(
    adapter_dir: Path,
    merged_dir: Path,
    output_gguf: Path | None = None,
    *,
    base_model: str | None = None,
    llama_cpp_dir: Path | None = None,
    quant_type: str = "Q4_K_M",
    outtype: str = "bf16",
    dry_run: bool = False,
) -> dict[str, object]:
    """Merge a LoRA adapter on CPU in BF16 and optionally convert/quantise with llama.cpp."""
    adapter_path = Path(adapter_dir)
    config_path = adapter_path / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Adapter config not found: {config_path}")

    resolved_base = resolve_base_model(adapter_path, base_model=base_model)
    merged_path = Path(merged_dir)
    is_mistral3 = _is_multimodal_mistral3(resolved_base, "")

    commands: list[list[str]] = []
    if output_gguf is not None and llama_cpp_dir is not None:
        convert_cmd, quantize_cmd = build_gguf_commands(
            merged_dir=merged_path,
            llama_cpp_dir=llama_cpp_dir,
            output_gguf=output_gguf,
            quant_type=quant_type,
            outtype=outtype,
        )
        commands = [convert_cmd, quantize_cmd]

    if dry_run:
        return {
            "status": "dry_run_ok",
            "adapter_dir": str(adapter_path),
            "base_model": resolved_base,
            "is_multimodal_mistral3": is_mistral3,
            "merged_dir": str(merged_path),
            "output_gguf": str(output_gguf) if output_gguf is not None else None,
            "quant_type": quant_type,
            "outtype": outtype,
            "commands": commands,
        }

    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer

    auto_config = AutoConfig.from_pretrained(resolved_base)
    model_loader = _select_merge_loader(resolved_base, auto_config, transformers)
    base = model_loader.from_pretrained(
        resolved_base,
        dtype=torch.bfloat16,
        device_map="cpu",
    )
    model = PeftModel.from_pretrained(base, str(adapter_path))
    merged = model.merge_and_unload()
    merged_path.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_path), safe_serialization=True)

    try:
        tokenizer = AutoTokenizer.from_pretrained(resolved_base)
    except Exception:
        processor = AutoProcessor.from_pretrained(resolved_base)
        tokenizer = processor.tokenizer
    tokenizer.save_pretrained(str(merged_path))

    if output_gguf is not None and llama_cpp_dir is not None:
        Path(output_gguf).parent.mkdir(parents=True, exist_ok=True)
        for cmd in commands:
            subprocess.run(cmd, check=True)

    return {
        "status": "completed",
        "adapter_dir": str(adapter_path),
        "base_model": resolved_base,
        "is_multimodal_mistral3": is_mistral3,
        "merged_dir": str(merged_path),
        "output_gguf": str(output_gguf) if output_gguf is not None else None,
        "quant_type": quant_type,
        "outtype": outtype,
        "commands": commands,
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for merging a LoRA adapter and exporting GGUF."""
    parser = argparse.ArgumentParser(description="Merge LoRA adapter and export GGUF.")
    parser.add_argument("--adapter-dir", type=Path, required=True, help="Path to LoRA checkpoint.")
    parser.add_argument("--merged-dir", type=Path, required=True, help="Merged HF output dir.")
    parser.add_argument("--base-model", type=str, default=None, help="Override base model ID.")
    parser.add_argument("--output-gguf", type=Path, default=None, help="Final quantised GGUF path.")
    parser.add_argument(
        "--llama-cpp-dir", type=Path, default=None, help="Path to cloned llama.cpp repo."
    )
    parser.add_argument("--quant", type=str, default="Q4_K_M", help="GGUF quantisation type.")
    parser.add_argument("--outtype", type=str, default="bf16", help="Intermediate GGUF dtype.")
    parser.add_argument("--dry-run", action="store_true", help="Print export plan only.")
    args = parser.parse_args(argv)

    result = export_lora_to_gguf(
        adapter_dir=args.adapter_dir,
        merged_dir=args.merged_dir,
        output_gguf=args.output_gguf,
        base_model=args.base_model,
        llama_cpp_dir=args.llama_cpp_dir,
        quant_type=args.quant,
        outtype=args.outtype,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
