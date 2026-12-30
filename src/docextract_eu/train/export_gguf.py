"""Merge a trained LoRA adapter into its base model and export calibrated GGUF models."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docextract_eu.train.sft import _is_multimodal_mistral3

_ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")
_SIZE_RE = re.compile(r"(?:^|[-_/])(\d+(?:\.\d+)?)b(?:$|[-_/])", re.IGNORECASE)

_BUILTIN_GENERAL_CALIBRATION_BLOCKS: tuple[str, ...] = (
    (
        "General English technical prose: Modern distributed software systems rely on "
        "deterministic serialisation, bounded retry queues, and explicit schema versioning "
        "to preserve backwards compatibility across rolling upgrades."
    ),
    (
        "Algemeen Nederlands proza: Bij het ontwerp van betrouwbare overheidsdiensten zijn "
        "duidelijke bewaartermijnen, transparante besluitvorming en controleerbare verslaglegging "
        "essentieel voor burgers en toezichthouders."
    ),
    (
        "Structured JSON and code syntax: "
        '{"status": "ok", "count": 3, "items": [{"id": "a-1", "valid": true, "note": null}], '
        '"metrics": {"latency_ms": 42.5, "tokens_per_sec": 88.2}}'
    ),
    (
        "Quantitative reasoning: If a compliance audit inspects 128 records across four regional "
        "offices and identifies 16 exceptions, the exception rate is 12.5 percent, requiring "
        "remediation within 30 calendar days."
    ),
    (
        "Tweetalige samenvatting: Organizations operating across the European Economic Area must "
        "align internal governance procedures with both Union regulations and national "
        "uitvoeringswetten, terwijl zij duidelijke documentatie bijhouden."
    ),
)


@dataclass(frozen=True)
class QuantRecipe:
    """Named llama.cpp quantisation recipe combining imatrix and per-tensor overrides."""

    name: str
    filename_tag: str | None
    use_imatrix: bool
    output_tensor_type: str | None
    token_embedding_type: str | None
    tensor_types: tuple[tuple[str, str], ...]
    default_quant: str


QUANT_RECIPES: dict[str, QuantRecipe] = {
    "default": QuantRecipe(
        name="default",
        filename_tag=None,
        use_imatrix=False,
        output_tensor_type=None,
        token_embedding_type=None,
        tensor_types=(),
        default_quant="Q4_K_M",
    ),
    "sota_extraction": QuantRecipe(
        name="sota_extraction",
        filename_tag="SOTA",
        use_imatrix=True,
        output_tensor_type="Q8_0",
        token_embedding_type="Q8_0",
        tensor_types=(("attn_v", "q6_k"), ("ffn_down", "q6_k")),
        default_quant="Q4_K_M",
    ),
    "sota_compact": QuantRecipe(
        name="sota_compact",
        filename_tag="SOTA_COMPACT",
        use_imatrix=True,
        output_tensor_type="Q6_K",
        token_embedding_type="Q6_K",
        tensor_types=(("attn_v", "q5_k"), ("ffn_down", "q5_k")),
        default_quant="IQ4_XS",
    ),
}


def get_quant_recipe(recipe: str) -> QuantRecipe:
    """Return a validated QuantRecipe by name."""
    key = recipe.strip().lower()
    if key not in QUANT_RECIPES:
        valid = ", ".join(sorted(QUANT_RECIPES))
        raise ValueError(f"Unknown quantisation recipe {recipe!r}. Choose from: {valid}.")
    return QUANT_RECIPES[key]


def build_gguf_filename(
    base_model: str,
    quant_type: str | None = None,
    recipe: str = "default",
) -> str:
    """Build a standardised DocExtract-EU GGUF filename from base model, quant type, and recipe."""
    recipe_spec = get_quant_recipe(recipe)
    resolved_quant = (quant_type or recipe_spec.default_quant).strip().upper()
    lowered = base_model.lower()
    if "ministral" in lowered or "mistral" in lowered:
        family = "M"
    elif "qwen" in lowered:
        family = "Q"
    else:
        family = "Model"

    size_match = _SIZE_RE.search(base_model)
    size = f"{size_match.group(1)}B" if size_match else "XB"
    if recipe_spec.filename_tag:
        return f"DocExtract-EU-{family}_{size}_{resolved_quant}_{recipe_spec.filename_tag}.gguf"
    return f"DocExtract-EU-{family}_{size}_{resolved_quant}.gguf"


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


def infer_sft_family(base_model: str) -> str | None:
    """Infer the DocExtract-EU SFT directory family name from a Hugging Face model ID."""
    lowered = base_model.lower()
    size_match = _SIZE_RE.search(base_model)
    if not size_match:
        return None
    size = size_match.group(1)
    if "ministral" in lowered:
        return f"ministral3_{size}b"
    if "qwen3" in lowered or "qwen" in lowered:
        return f"qwen3_{size}b"
    return None


def _interleave_by_language(
    records: list[dict[str, Any]], max_records: int
) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        lang = str(record.get("language") or "unknown").strip().lower()
        buckets[lang].append(record)

    ordered_langs = sorted(buckets.keys())
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < max_records:
        added_this_round = False
        for lang in ordered_langs:
            lang_records = buckets[lang]
            if idx < len(lang_records):
                selected.append(lang_records[idx])
                added_this_round = True
                if len(selected) >= max_records:
                    break
        if not added_this_round:
            break
        idx += 1
    return selected


def build_imatrix_calibration_text(
    sft_files: Path | list[Path],
    output_path: Path,
    *,
    general_text_path: Path | None = None,
    max_records: int = 120,
    include_system_prompt_every: int = 20,
    include_builtin_general_mix: bool = True,
) -> dict[str, object]:
    """Build a balanced EN/NL domain + general plain-text corpus for llama-imatrix."""
    paths = [sft_files] if isinstance(sft_files, Path) else [Path(p) for p in sft_files]
    raw_records: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"SFT calibration source not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    raw_records.append(json.loads(stripped))

    if not raw_records:
        raise ValueError("No SFT records found for imatrix calibration.")

    selected = _interleave_by_language(raw_records, max_records=max(1, max_records))
    lang_counts: Counter[str] = Counter()

    general_blocks: list[str] = []
    if general_text_path is not None:
        general_path = Path(general_text_path)
        if not general_path.is_file():
            raise FileNotFoundError(f"General calibration text not found: {general_path}")
        text = general_path.read_text(encoding="utf-8").strip()
        general_blocks = [blk.strip() for blk in text.split("\n\n") if blk.strip()]
    elif include_builtin_general_mix:
        general_blocks = list(_BUILTIN_GENERAL_CALIBRATION_BLOCKS)

    output_blocks: list[str] = []
    general_used = 0
    for idx, record in enumerate(selected):
        lang = str(record.get("language") or "unknown").strip().lower()
        lang_counts[lang] += 1
        messages = record.get("messages") or []
        parts: list[str] = []
        for msg in messages:
            role = str(msg.get("role") or "")
            content = str(msg.get("content") or "").strip()
            if not content:
                continue
            if role == "system":
                if include_system_prompt_every > 0 and idx % include_system_prompt_every == 0:
                    parts.append(content)
            else:
                parts.append(content)
        if parts:
            output_blocks.append("\n\n".join(parts))

        if general_blocks:
            output_blocks.append(general_blocks[idx % len(general_blocks)])
            general_used += 1

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = "\n\n".join(output_blocks) + "\n"
    out_path.write_text(rendered, encoding="utf-8")

    return {
        "output_path": str(out_path),
        "domain_records": len(selected),
        "language_counts": dict(sorted(lang_counts.items())),
        "general_blocks": general_used,
        "total_chars": len(rendered),
    }


def build_imatrix_command(
    unquantised_gguf: Path,
    llama_cpp_dir: Path,
    calibration_file: Path,
    imatrix_path: Path,
    *,
    chunks: int = 100,
    ctx_size: int = 512,
    n_gpu_layers: int | None = None,
) -> list[str]:
    """Build the llama-imatrix command to compute per-tensor importance weights."""
    cmd = [
        str(Path(llama_cpp_dir) / "build" / "bin" / "llama-imatrix"),
        "-m",
        str(Path(unquantised_gguf)),
        "-f",
        str(Path(calibration_file)),
        "-o",
        str(Path(imatrix_path)),
        "--chunks",
        str(chunks),
        "-c",
        str(ctx_size),
    ]
    if n_gpu_layers is not None:
        cmd.extend(["-ngl", str(n_gpu_layers)])
    return cmd


def _resolve_unquantised_gguf_path(
    final_gguf: Path,
    outtype: str,
    work_dir: Path | None = None,
) -> Path:
    filename = f"{final_gguf.stem}-{outtype}.gguf"
    if work_dir is not None:
        return Path(work_dir) / filename
    return final_gguf.with_name(filename)


def build_gguf_commands(
    merged_dir: Path,
    llama_cpp_dir: Path,
    output_gguf: Path,
    quant_type: str | None = None,
    outtype: str = "bf16",
    *,
    recipe: str = "default",
    imatrix_path: Path | None = None,
    work_dir: Path | None = None,
) -> tuple[list[str], list[str]]:
    """Build llama.cpp conversion and quantisation command lists."""
    recipe_spec = get_quant_recipe(recipe)
    resolved_quant = (quant_type or recipe_spec.default_quant).strip().upper()
    merged_path = Path(merged_dir)
    cpp_path = Path(llama_cpp_dir)
    final_gguf = Path(output_gguf)
    unquantised_gguf = _resolve_unquantised_gguf_path(final_gguf, outtype, work_dir=work_dir)

    convert_cmd = [
        sys.executable,
        str(cpp_path / "convert_hf_to_gguf.py"),
        str(merged_path),
        "--outfile",
        str(unquantised_gguf),
        "--outtype",
        outtype,
    ]

    quantize_cmd = [str(cpp_path / "build" / "bin" / "llama-quantize")]
    if imatrix_path is not None:
        quantize_cmd.extend(["--imatrix", str(Path(imatrix_path))])
    if recipe_spec.output_tensor_type is not None:
        quantize_cmd.extend(["--output-tensor-type", recipe_spec.output_tensor_type])
    if recipe_spec.token_embedding_type is not None:
        quantize_cmd.extend(["--token-embedding-type", recipe_spec.token_embedding_type])
    for tensor_pattern, tensor_quant in recipe_spec.tensor_types:
        quantize_cmd.extend(["--tensor-type", f"{tensor_pattern}={tensor_quant}"])

    quantize_cmd.extend([str(unquantised_gguf), str(final_gguf), resolved_quant])
    return convert_cmd, quantize_cmd


def build_llama_server_command(
    gguf_path: Path,
    llama_cpp_dir: Path | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx_size: int = 8192,
    kv_cache_type: str = "q8_0",
    spec_type: str = "ngram-map-k4v",
    spec_draft_max: int = 12,
    temperature: float = 0.1,
    n_gpu_layers: int | None = 99,
) -> list[str]:
    """Build an optimised llama-server command for structured extraction on laptops and GPUs."""
    server_bin = (
        str(Path(llama_cpp_dir) / "build" / "bin" / "llama-server")
        if llama_cpp_dir is not None
        else "llama-server"
    )
    cmd = [
        server_bin,
        "-m",
        str(Path(gguf_path)),
        "--host",
        host,
        "--port",
        str(port),
        "--ctx-size",
        str(ctx_size),
        "--cache-type-k",
        kv_cache_type,
        "--cache-type-v",
        kv_cache_type,
        "--flash-attn",
        "on",
        "--temp",
        str(temperature),
    ]
    if spec_type:
        cmd.extend(["--spec-type", spec_type, "--spec-draft-n-max", str(spec_draft_max)])
    if n_gpu_layers is not None:
        cmd.extend(["-ngl", str(n_gpu_layers)])
    return cmd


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
    quant_type: str | None = None,
    outtype: str = "bf16",
    recipe: str = "default",
    calibration_sft: Path | None = None,
    calibration_file: Path | None = None,
    general_text_path: Path | None = None,
    imatrix_path: Path | None = None,
    imatrix_chunks: int = 100,
    imatrix_ctx_size: int = 512,
    n_gpu_layers: int | None = None,
    work_dir: Path | None = None,
    keep_unquantised: bool = False,
    dry_run: bool = False,
) -> dict[str, object]:
    """Merge a LoRA adapter on CPU in BF16 and optionally convert/quantise with llama.cpp."""
    recipe_spec = get_quant_recipe(recipe)
    resolved_quant = (quant_type or recipe_spec.default_quant).strip().upper()
    adapter_path = Path(adapter_dir)
    config_path = adapter_path / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Adapter config not found: {config_path}")

    resolved_base = resolve_base_model(adapter_path, base_model=base_model)
    merged_path = Path(merged_dir)
    is_mistral3 = _is_multimodal_mistral3(resolved_base, "")

    use_imatrix = recipe_spec.use_imatrix or imatrix_path is not None
    resolved_imatrix_path: Path | None = None
    resolved_calibration_file: Path | None = (
        Path(calibration_file) if calibration_file is not None else None
    )
    need_imatrix_generation = False
    unquantised_gguf: Path | None = None

    commands: list[list[str]] = []
    recommended_server_cmd: list[str] | None = None
    if output_gguf is not None and llama_cpp_dir is not None:
        final_gguf = Path(output_gguf)
        unquantised_gguf = _resolve_unquantised_gguf_path(final_gguf, outtype, work_dir=work_dir)

        if use_imatrix:
            resolved_imatrix_path = (
                Path(imatrix_path)
                if imatrix_path is not None
                else final_gguf.with_suffix(".imatrix.gguf")
            )
            if not resolved_imatrix_path.is_file():
                if resolved_calibration_file is None and calibration_sft is not None:
                    resolved_calibration_file = final_gguf.with_suffix(".imatrix_calib.txt")
                if resolved_calibration_file is None:
                    raise ValueError(
                        f"Recipe {recipe_spec.name!r} requires an imatrix. Provide "
                        "--calibration-sft, --calibration-file, or an existing --imatrix-path."
                    )
                need_imatrix_generation = True

        convert_cmd, quantize_cmd = build_gguf_commands(
            merged_dir=merged_path,
            llama_cpp_dir=llama_cpp_dir,
            output_gguf=final_gguf,
            quant_type=resolved_quant,
            outtype=outtype,
            recipe=recipe_spec.name,
            imatrix_path=resolved_imatrix_path,
            work_dir=work_dir,
        )
        commands.append(convert_cmd)
        if need_imatrix_generation and resolved_calibration_file is not None:
            assert resolved_imatrix_path is not None
            commands.append(
                build_imatrix_command(
                    unquantised_gguf=unquantised_gguf,
                    llama_cpp_dir=llama_cpp_dir,
                    calibration_file=resolved_calibration_file,
                    imatrix_path=resolved_imatrix_path,
                    chunks=imatrix_chunks,
                    ctx_size=imatrix_ctx_size,
                    n_gpu_layers=n_gpu_layers,
                )
            )
        commands.append(quantize_cmd)
        recommended_server_cmd = build_llama_server_command(
            gguf_path=final_gguf,
            llama_cpp_dir=llama_cpp_dir,
        )

    if dry_run:
        return {
            "status": "dry_run_ok",
            "adapter_dir": str(adapter_path),
            "base_model": resolved_base,
            "is_multimodal_mistral3": is_mistral3,
            "merged_dir": str(merged_path),
            "output_gguf": str(output_gguf) if output_gguf is not None else None,
            "unquantised_gguf": str(unquantised_gguf) if unquantised_gguf is not None else None,
            "quant_type": resolved_quant,
            "recipe": recipe_spec.name,
            "outtype": outtype,
            "imatrix_path": (
                str(resolved_imatrix_path) if resolved_imatrix_path is not None else None
            ),
            "calibration_file": (
                str(resolved_calibration_file) if resolved_calibration_file is not None else None
            ),
            "commands": commands,
            "recommended_server_command": recommended_server_cmd,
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

    calibration_summary: dict[str, object] | None = None
    if (
        need_imatrix_generation
        and calibration_sft is not None
        and resolved_calibration_file is not None
        and calibration_file is None
    ):
        calibration_summary = build_imatrix_calibration_text(
            sft_files=calibration_sft,
            output_path=resolved_calibration_file,
            general_text_path=general_text_path,
        )

    if output_gguf is not None and llama_cpp_dir is not None:
        final_gguf = Path(output_gguf)
        final_gguf.parent.mkdir(parents=True, exist_ok=True)
        if work_dir is not None:
            Path(work_dir).mkdir(parents=True, exist_ok=True)
        for cmd in commands:
            subprocess.run(cmd, check=True)
        if (
            not keep_unquantised
            and unquantised_gguf is not None
            and unquantised_gguf.is_file()
            and unquantised_gguf != final_gguf
        ):
            unquantised_gguf.unlink()

    return {
        "status": "completed",
        "adapter_dir": str(adapter_path),
        "base_model": resolved_base,
        "is_multimodal_mistral3": is_mistral3,
        "merged_dir": str(merged_path),
        "output_gguf": str(output_gguf) if output_gguf is not None else None,
        "unquantised_gguf": str(unquantised_gguf) if unquantised_gguf is not None else None,
        "quant_type": resolved_quant,
        "recipe": recipe_spec.name,
        "outtype": outtype,
        "imatrix_path": str(resolved_imatrix_path) if resolved_imatrix_path is not None else None,
        "calibration_file": (
            str(resolved_calibration_file) if resolved_calibration_file is not None else None
        ),
        "calibration_summary": calibration_summary,
        "commands": commands,
        "recommended_server_command": recommended_server_cmd,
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
    parser.add_argument(
        "--quant",
        type=str,
        default=None,
        help="GGUF quantisation type (defaults to the recipe's default_quant).",
    )
    parser.add_argument(
        "--recipe",
        type=str,
        default="default",
        choices=sorted(QUANT_RECIPES),
        help="Quantisation recipe (default, sota_extraction, sota_compact).",
    )
    parser.add_argument("--outtype", type=str, default="bf16", help="Intermediate GGUF dtype.")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional scratch directory for the intermediate unquantised GGUF.",
    )
    parser.add_argument(
        "--keep-unquantised",
        action="store_true",
        help="Retain the intermediate unquantised GGUF after quantisation completes.",
    )
    parser.add_argument(
        "--calibration-sft",
        type=Path,
        default=None,
        help="SFT JSONL file used to build a balanced EN/NL imatrix calibration corpus.",
    )
    parser.add_argument(
        "--calibration-file",
        type=Path,
        default=None,
        help="Pre-built plain-text calibration file for llama-imatrix.",
    )
    parser.add_argument(
        "--general-text",
        type=Path,
        default=None,
        help="Optional general prose/code text file mixed into the imatrix corpus.",
    )
    parser.add_argument(
        "--imatrix-path",
        type=Path,
        default=None,
        help="Output or pre-computed imatrix GGUF path.",
    )
    parser.add_argument(
        "--imatrix-chunks",
        type=int,
        default=100,
        help="Maximum calibration chunks processed by llama-imatrix.",
    )
    parser.add_argument(
        "--imatrix-ctx-size",
        type=int,
        default=512,
        help="Context window size passed to llama-imatrix (-c).",
    )
    parser.add_argument(
        "--n-gpu-layers",
        type=int,
        default=None,
        help="Optional GPU layer offload count passed to llama-imatrix (-ngl).",
    )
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
        recipe=args.recipe,
        calibration_sft=args.calibration_sft,
        calibration_file=args.calibration_file,
        general_text_path=args.general_text,
        imatrix_path=args.imatrix_path,
        imatrix_chunks=args.imatrix_chunks,
        imatrix_ctx_size=args.imatrix_ctx_size,
        n_gpu_layers=args.n_gpu_layers,
        work_dir=args.work_dir,
        keep_unquantised=args.keep_unquantised,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
