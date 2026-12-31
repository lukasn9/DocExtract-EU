"""Command-line entry point for DocExtract-EU workflows."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated

import typer

from docextract_eu.benchmark.review_cli import review_app

app = typer.Typer(
    name="docextract",
    help="Tools for DocExtract-EU corpus ingestion, benchmarking, fine-tuning, and evaluation.",
    no_args_is_help=True,
)
app.add_typer(review_app, name="benchmark")


def load_dotenv_file(path: Path = Path(".env")) -> None:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


@app.callback()
def _init_env() -> None:
    load_dotenv_file()


@app.command()
def version() -> None:
    """Print the installed package version."""
    from docextract_eu import __version__

    typer.echo(__version__)


def _format_chunk_summary(chunks: list[object]) -> str:
    from collections import Counter

    by_type = Counter(c.doc_type for c in chunks)  # type: ignore[attr-defined]
    by_lang = Counter(c.language for c in chunks)  # type: ignore[attr-defined]
    families = len({c.doc_family_id for c in chunks})  # type: ignore[attr-defined]
    return (
        f"families={families} langs={dict(sorted(by_lang.items()))} "
        f"doc_types={dict(sorted(by_type.items()))}"
    )


@app.command()
def ingest(
    output_path: Annotated[Path, typer.Argument(help="Output JSONL for DocumentChunk records.")],
    sources: str = typer.Option(
        "all",
        help=(
            "Comma-separated sources to fetch: all, eurlex, eurlex_drafts, "
            "overheid, edpb, ap, ai_office, nl_drafts."
        ),
    ),
    min_tokens: int = typer.Option(400, help="Minimum target chunk size in approximate tokens."),
    max_tokens: int = typer.Option(5000, help="Maximum target chunk size in approximate tokens."),
    max_chunks_per_doc: int = typer.Option(
        40, help="Max chunks per document via positional sampling (0 for uncapped)."
    ),
    skip_errors: bool = typer.Option(
        True, help="Warn and continue if a single document fails to fetch or parse."
    ),
    limit: int | None = typer.Option(None, help="Optional max number of documents to fetch."),
) -> None:
    """Fetch public EU/NL regulatory texts and chunk them into JSONL."""
    from docextract_eu.dataset.splits import cap_chunks_per_document
    from docextract_eu.ingest.ai_office import AI_OFFICE_SOURCES, fetch_ai_office_document
    from docextract_eu.ingest.ap_nl import AP_SEED_SOURCES, fetch_ap_document
    from docextract_eu.ingest.base import save_jsonl
    from docextract_eu.ingest.chunker import chunk_document
    from docextract_eu.ingest.edpb import EDPB_SEED_SOURCES, fetch_edpb_document
    from docextract_eu.ingest.eurlex import (
        EURLEX_DRAFT_SOURCES,
        EURLEX_SOURCES,
        fetch_eurlex_document,
    )
    from docextract_eu.ingest.nl_drafts import NL_DRAFT_SOURCES, fetch_nl_draft_document
    from docextract_eu.ingest.overheid import OVERHEID_SOURCES, fetch_overheid_document
    from docextract_eu.schema import DocumentChunk

    registry = {
        "eurlex": (EURLEX_SOURCES, fetch_eurlex_document),
        "eurlex_drafts": (EURLEX_DRAFT_SOURCES, fetch_eurlex_document),
        "overheid": (OVERHEID_SOURCES, fetch_overheid_document),
        "edpb": (EDPB_SEED_SOURCES, fetch_edpb_document),
        "ap": (AP_SEED_SOURCES, fetch_ap_document),
        "ai_office": (AI_OFFICE_SOURCES, fetch_ai_office_document),
        "nl_drafts": (NL_DRAFT_SOURCES, fetch_nl_draft_document),
    }

    selected = {part.strip().lower() for part in sources.split(",") if part.strip()}
    if "all" in selected:
        ordered_keys = list(registry.keys())
    else:
        ordered_keys = [key for key in registry if key in selected]

    descriptors = []
    for key in ordered_keys:
        source_list, fetcher = registry[key]
        descriptors.extend((desc, fetcher) for desc in source_list)

    if not descriptors:
        valid = ", ".join(["all", *registry.keys()])
        raise typer.BadParameter(f"No valid sources selected. Choose from: {valid}.")
    if limit is not None:
        descriptors = descriptors[:limit]

    all_chunks: list[DocumentChunk] = []
    ok_docs = 0
    failed_docs = 0
    for desc, fetcher in descriptors:
        try:
            doc = fetcher(desc)
            doc_chunks = chunk_document(doc, min_tokens=min_tokens, max_tokens=max_tokens)
            all_chunks.extend(doc_chunks)
            ok_docs += 1
            typer.echo(
                f"ok doc={desc.doc_id} lang={desc.language} type={desc.doc_type} "
                f"chunks={len(doc_chunks)}",
                err=True,
            )
        except Exception as exc:
            failed_docs += 1
            if not skip_errors:
                raise
            typer.echo(f"warn doc={desc.doc_id} failed: {exc}", err=True)

    capped_chunks = cap_chunks_per_document(all_chunks, max_per_doc=max_chunks_per_doc)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_jsonl(capped_chunks, output_path)
    typer.echo(
        f"documents_ok={ok_docs} documents_failed={failed_docs} "
        f"chunks_raw={len(all_chunks)} chunks={len(capped_chunks)} "
        f"{_format_chunk_summary(capped_chunks)} output={output_path}"
    )


@app.command(name="format-sft")
def format_sft(
    distil_path: Annotated[
        Path, typer.Argument(help="JSONL output produced by docextract distil.")
    ],
    output_dir: Annotated[Path, typer.Argument(help="Root directory for SFT JSONL files.")],
    split_name: str = typer.Option("train", help="Split filename stem (e.g. train or val)."),
    family: str = typer.Option("all", help="Target family name or 'all' for all four students."),
) -> None:
    """Convert verified distillation records into chat SFT JSONL per model family."""
    from docextract_eu.dataset.format_sft import MODEL_FAMILIES, write_sft_jsonl
    from docextract_eu.schema import DocumentChunk, ExtractionResult

    if family == "all":
        families = list(MODEL_FAMILIES.keys())
    elif family in MODEL_FAMILIES:
        families = [family]
    else:
        valid = ", ".join(["all", *MODEL_FAMILIES.keys()])
        raise typer.BadParameter(f"Unknown family {family!r}. Expected one of: {valid}.")

    pairs: list[tuple[DocumentChunk, ExtractionResult]] = []
    with distil_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            chunk = DocumentChunk.model_validate(record["chunk"])
            result = ExtractionResult.model_validate(record["result"])
            pairs.append((chunk, result))

    for target_family in families:
        target_path = output_dir / target_family / f"{split_name}.jsonl"
        count = write_sft_jsonl(pairs, target_path, target_family=target_family)
        typer.echo(f"family={target_family} records={count} output={target_path}")


@app.command()
def split(
    chunks_path: Annotated[Path, typer.Argument(help="JSONL file of DocumentChunk records.")],
    output_dir: Annotated[
        Path, typer.Argument(help="Directory for train, val, and benchmark JSONL.")
    ],
    seed: int = typer.Option(42, help="Deterministic shuffle seed."),
) -> None:
    """Split chunks by document family and run leakage checks."""
    from docextract_eu.dataset.splits import assign_splits, verify_no_leakage
    from docextract_eu.ingest.base import load_jsonl, save_jsonl
    from docextract_eu.schema import DocumentChunk

    chunks = load_jsonl(DocumentChunk, chunks_path)
    assignment = assign_splits(chunks, seed=seed)
    report = verify_no_leakage(assignment.train, assignment.benchmark)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_jsonl(assignment.train, output_dir / "train.jsonl")
    save_jsonl(assignment.val, output_dir / "val.jsonl")
    save_jsonl(assignment.benchmark, output_dir / "benchmark.jsonl")
    typer.echo(
        f"train={len(assignment.train)} val={len(assignment.val)} "
        f"benchmark={len(assignment.benchmark)} leakage_passed={report.passed}\n"
        f"  train: {_format_chunk_summary(assignment.train)}\n"
        f"  val: {_format_chunk_summary(assignment.val)}\n"
        f"  benchmark: {_format_chunk_summary(assignment.benchmark)}"
    )


@app.command()
def distil(
    chunks_path: Annotated[Path, typer.Argument(help="JSONL file of DocumentChunk records.")],
    output_path: Annotated[Path, typer.Argument(help="Output JSONL for verified extractions.")],
    cache_path: Annotated[Path, typer.Argument(help="Persistent teacher response cache JSONL.")],
    provider: str = typer.Option(
        "deepseek", help="Teacher provider: deepseek, openrouter, openai, or anthropic."
    ),
    model: str | None = typer.Option(None, help="Optional teacher model ID override."),
    max_cost_usd: float = typer.Option(2.0, help="Hard USD spending cap for this run."),
    request_delay: float = typer.Option(
        0.0, help="Delay in seconds between API calls (useful for free routes)."
    ),
    concurrency: int = typer.Option(
        1, min=1, max=20, help="Concurrent API requests (1 to 20)."
    ),
    limit: int | None = typer.Option(None, help="Optional maximum number of chunks to process."),
    strict_model_cache: bool = typer.Option(
        False,
        "--strict-model-cache",
        help="Only reuse cached answers from the exact same model ID.",
    ),
    dry_run: bool = typer.Option(True, help="Estimate cost without making API calls."),
) -> None:
    """Distil structured extraction targets with quote verification and a cost cap."""
    import httpx

    from docextract_eu.dataset.distil import DistilStats, distil_chunks
    from docextract_eu.ingest.base import load_jsonl
    from docextract_eu.schema import DocumentChunk

    chunks = load_jsonl(DocumentChunk, chunks_path)
    if limit is not None:
        chunks = chunks[:limit]

    def _report_progress(done: int, total: int, current_stats: DistilStats) -> None:
        ok_count = current_stats.passed_first_try + current_stats.passed_after_retry
        typer.echo(
            f"[{done}/{total}] ok={ok_count} "
            f"cached={current_stats.cached} rejected={current_stats.rejected} "
            f"cost=${current_stats.estimated_cost_usd:.4f}",
            err=True,
        )

    try:
        pairs, stats = distil_chunks(
            chunks=chunks,
            provider=provider,
            model=model,
            cache_path=cache_path,
            max_cost_usd=max_cost_usd,
            request_delay_s=request_delay,
            concurrency=concurrency,
            cache_any_model=not strict_model_cache,
            on_progress=None if dry_run else _report_progress,
            dry_run=dry_run,
        )
    except KeyboardInterrupt as exc:
        typer.echo(
            f"\nInterrupted. Completed chunks remain cached in {cache_path}.",
            err=True,
        )
        raise typer.Exit(code=130) from exc
    except httpx.HTTPStatusError as exc:
        body = exc.response.text.strip()[:400]
        typer.echo(
            f"HTTP {exc.response.status_code} from teacher API: {body or exc}\n"
            f"Completed chunks remain cached in {cache_path}. "
            "Try re-running later with --request-delay, switching to another model, "
            "or using --provider deepseek.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    if not dry_run and pairs:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for chunk, result in pairs:
                payload = {
                    "chunk_id": chunk.chunk_id,
                    "chunk": chunk.model_dump(mode="json"),
                    "result": result.model_dump(mode="json"),
                }
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    typer.echo(stats.model_dump_json(indent=2))


@app.command()
def train(
    config: Annotated[Path, typer.Argument(help="Path to a YAML training config.")],
    dry_run: bool = typer.Option(False, help="Validate config and dataset without training."),
) -> None:
    """Run LoRA or QLoRA fine-tuning from a YAML config."""
    from docextract_eu.train.sft import load_train_config, run_sft

    cfg = load_train_config(config)
    summary = run_sft(cfg, dry_run=dry_run)
    typer.echo(json.dumps(summary, indent=2))


@app.command(name="export-gguf")
def export_gguf(
    adapter_dir: Annotated[Path, typer.Argument(help="Path to trained LoRA adapter directory.")],
    merged_dir: Annotated[Path, typer.Argument(help="Output directory for merged BF16 weights.")],
    output_gguf: Annotated[
        Path | None, typer.Option(help="Final quantised GGUF output path.")
    ] = None,
    llama_cpp_dir: Annotated[
        Path | None, typer.Option(help="Path to local llama.cpp checkout.")
    ] = None,
    base_model: str | None = typer.Option(None, help="Optional base Hugging Face model override."),
    quant: str | None = typer.Option(
        None,
        help="Base GGUF quantisation type (defaults to the recipe's default_quant).",
    ),
    recipe: str = typer.Option(
        "sota_extraction",
        help="Quantisation recipe: sota_extraction, sota_compact, or default.",
    ),
    outtype: str = typer.Option("bf16", help="Intermediate unquantised GGUF dtype."),
    work_dir: Annotated[
        Path | None,
        typer.Option(help="Optional scratch directory for the intermediate unquantised GGUF."),
    ] = None,
    keep_unquantised: bool = typer.Option(
        False, help="Retain the intermediate unquantised GGUF after quantisation."
    ),
    calibration_sft: Annotated[
        Path | None,
        typer.Option(
            help="SFT JSONL file used to build a balanced EN/NL imatrix calibration corpus."
        ),
    ] = None,
    calibration_file: Annotated[
        Path | None,
        typer.Option(help="Pre-built plain-text calibration file for llama-imatrix."),
    ] = None,
    general_text: Annotated[
        Path | None,
        typer.Option(
            help="Optional general prose/code file mixed into the imatrix calibration corpus."
        ),
    ] = None,
    imatrix_path: Annotated[
        Path | None,
        typer.Option(help="Output or pre-computed imatrix GGUF path."),
    ] = None,
    imatrix_chunks: int = typer.Option(100, help="Max calibration chunks for llama-imatrix."),
    imatrix_ctx_size: int = typer.Option(512, help="Context window for llama-imatrix (-c)."),
    n_gpu_layers: int | None = typer.Option(
        None, help="Optional GPU layers passed to llama-imatrix (-ngl)."
    ),
    dry_run: bool = typer.Option(False, help="Print export and server commands without executing."),
) -> None:
    """Merge a LoRA adapter in BF16 and export an imatrix mixed-precision GGUF."""
    from docextract_eu.train.export_gguf import export_lora_to_gguf

    summary = export_lora_to_gguf(
        adapter_dir=adapter_dir,
        merged_dir=merged_dir,
        output_gguf=output_gguf,
        base_model=base_model,
        llama_cpp_dir=llama_cpp_dir,
        quant_type=quant,
        outtype=outtype,
        recipe=recipe,
        calibration_sft=calibration_sft,
        calibration_file=calibration_file,
        general_text_path=general_text,
        imatrix_path=imatrix_path,
        imatrix_chunks=imatrix_chunks,
        imatrix_ctx_size=imatrix_ctx_size,
        n_gpu_layers=n_gpu_layers,
        work_dir=work_dir,
        keep_unquantised=keep_unquantised,
        dry_run=dry_run,
    )
    typer.echo(json.dumps(summary, indent=2, ensure_ascii=False))


@app.command()
def report(
    metrics_dir: Annotated[Path, typer.Argument(help="Directory of EvaluationMetrics JSON files.")],
    output_dir: Annotated[Path, typer.Argument(help="Directory for Markdown, LaTeX, and plots.")],
    no_plots: bool = typer.Option(False, help="Skip matplotlib chart generation."),
) -> None:
    """Generate leaderboard Markdown, LaTeX tables, and optional charts."""
    from docextract_eu.analysis.report import generate_report_bundle
    from docextract_eu.eval.metrics import EvaluationMetrics

    metrics: list[EvaluationMetrics] = []
    for path in sorted(metrics_dir.glob("*.json")):
        metrics.append(EvaluationMetrics.model_validate_json(path.read_text(encoding="utf-8")))
    written = generate_report_bundle(metrics, output_dir, make_plots=not no_plots)
    for name, path in written.items():
        typer.echo(f"{name}: {path}")


if __name__ == "__main__":
    app()
