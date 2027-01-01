"""Command-line entry point for DocExtract-EU workflows."""

from __future__ import annotations

import json
import os
import re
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
            on_retry=None if dry_run else (lambda msg: typer.echo(msg, err=True)),
            dry_run=dry_run,
        )
    except KeyboardInterrupt as exc:
        typer.echo(
            f"\nInterrupted. Completed chunks remain cached in {cache_path}.",
            err=True,
        )
        raise typer.Exit(code=130) from exc
    except httpx.TimeoutException as exc:
        typer.echo(
            f"Timeout calling teacher API: {exc}\n"
            f"Completed chunks remain cached in {cache_path}. "
            "Try re-running with lower --concurrency, switching to another model, "
            "or using --provider deepseek.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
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


@app.command(name="prompt")
def export_prompt(
    benchmark_path: Annotated[
        Path, typer.Argument(help="Path to BenchmarkItem JSONL file.")
    ],
    item: str | None = typer.Option(
        None, "--item", help="Specific item_id to print or copy."
    ),
    size: int | None = typer.Option(
        None, "--size", "-n", min=1, help="Optional stratified subset size (e.g. 10 or 50)."
    ),
    output_dir: Annotated[
        Path | None, typer.Option("--output-dir", "-o", help="Write one prompt file per item.")
    ] = None,
    copy: bool = typer.Option(False, "--copy", help="Copy the selected prompt to clipboard."),
    split_system: bool = typer.Option(
        False,
        "--split-system",
        help="Omit the system prompt from per-item text (saved in system_prompt.txt).",
    ),
) -> None:
    """Export copy-paste prompts for running benchmarks in web chat interfaces."""
    from docextract_eu.benchmark.curate import select_mini_subset
    from docextract_eu.benchmark.manifest import load_benchmark_items
    from docextract_eu.eval.manual import (
        copy_text_to_clipboard,
        export_prompts_to_dir,
        format_chat_prompt,
    )

    items = load_benchmark_items(benchmark_path)
    if not items:
        typer.echo(f"No benchmark items found in {benchmark_path}.")
        return
    if size is not None and size < len(items):
        items = select_mini_subset(items, size=size)

    include_system = not split_system
    if output_dir is not None:
        written = export_prompts_to_dir(items, output_dir, include_system=include_system)
        typer.echo(f"items={len(items)} files={len(written)} output={output_dir}")
        return

    target = items[0]
    if item is not None:
        matches = [entry for entry in items if entry.item_id == item]
        if not matches:
            raise typer.BadParameter(f"Item {item!r} not found in {benchmark_path}.")
        target = matches[0]
    elif not copy:
        typer.echo(
            f"# Showing first item ({target.item_id}). "
            "Use --item <id> or --output-dir <dir> for others.\n",
            err=True,
        )

    prompt_text = format_chat_prompt(target, include_system=include_system)
    if copy:
        copy_text_to_clipboard(prompt_text)
        typer.echo(f"Copied prompt for {target.item_id} ({len(prompt_text)} chars) to clipboard.")
    else:
        typer.echo(prompt_text)


@app.command(name="import-responses")
def import_responses(
    benchmark_path: Annotated[
        Path, typer.Argument(help="Path to BenchmarkItem JSONL file.")
    ],
    responses_path: Annotated[
        Path,
        typer.Argument(
            help="Directory of <item_id>.txt/.json files or JSONL of {item_id, raw_output}."
        ),
    ],
    model_name: Annotated[
        str, typer.Option("--model-name", "-m", help="Label for this model run.")
    ],
    output_dir: Annotated[
        Path, typer.Option("--output-dir", "-o", help="Directory for EvaluationMetrics JSON.")
    ] = Path("runs/eval/metrics"),
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="Directory for prediction cache JSONL.")
    ] = Path("runs/eval/cache"),
) -> None:
    """Import manually pasted chat replies, cache them, and score against a benchmark."""
    from docextract_eu.benchmark.manifest import load_benchmark_items
    from docextract_eu.eval.manual import (
        load_manual_responses,
        save_manual_predictions_to_cache,
    )
    from docextract_eu.eval.metrics import score_predictions

    items = load_benchmark_items(benchmark_path)
    records = load_manual_responses(items, responses_path, model_name=model_name)
    if not records:
        typer.echo(f"No matching responses found in {responses_path}.")
        raise typer.Exit(code=1)

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{model_name}.jsonl"
    save_manual_predictions_to_cache(items, records, model_name=model_name, cache_path=cache_file)

    metrics = score_predictions(items=items, predictions=records, model_name=model_name)
    metrics_path = output_dir / f"{model_name}.json"
    metrics_path.write_text(metrics.model_dump_json(indent=2) + "\n", encoding="utf-8")
    typer.echo(
        f"model={model_name} matched={len(records)}/{len(items)} "
        f"parse={metrics.json_parse_rate * 100:.1f}% "
        f"schema={metrics.schema_valid_rate * 100:.1f}% "
        f"field_f1={metrics.field_f1:.3f} "
        f"grounding={metrics.quote_grounding_rate * 100:.1f}% "
        f"output={metrics_path}"
    )


def _next_eval_run_dir(runs_root: Path = Path("runs")) -> Path:
    """Return the next unused eval directory under runs_root (eval, eval2, eval3, ...)."""
    first = runs_root / "eval"
    existing_indices: list[int] = []
    if runs_root.is_dir():
        for child in runs_root.iterdir():
            if not child.is_dir():
                continue
            match = re.fullmatch(r"eval(\d+)", child.name)
            if match:
                existing_indices.append(int(match.group(1)))
    if (
        not existing_indices
        and not (first / "metrics").exists()
        and not (first / "report").exists()
    ):
        return first
    next_index = max(existing_indices, default=1) + 1
    return runs_root / f"eval{next_index}"


@app.command(name="eval")
def evaluate(
    benchmark_path: Annotated[
        Path, typer.Argument(help="Path to BenchmarkItem JSONL file (public or private).")
    ],
    config: Annotated[
        Path, typer.Option("--config", "-c", help="YAML file listing provider/model_id entries.")
    ] = Path("configs/eval/models.yaml"),
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            "-o",
            help=(
                "Directory for EvaluationMetrics JSON files. "
                "Defaults to runs/eval/metrics, then runs/eval2/metrics, runs/eval3/metrics, ..."
            ),
        ),
    ] = None,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="Directory for per-model prediction cache JSONLs.")
    ] = Path("runs/eval/cache"),
    report_dir: Annotated[
        Path | None,
        typer.Option("--report-dir", help="Directory for generated tables and charts."),
    ] = None,
    models: str | None = typer.Option(
        None, help="Optional comma-separated model names or labels to run from config."
    ),
    size: int | None = typer.Option(
        None, "--size", "-n", min=1, help="Optional stratified subset size (e.g. 10 or 50)."
    ),
    checkpoints: str = typer.Option(
        "5,10,25,50,75,100",
        help="Comma-separated problem counts at which to emit intermediate graphs.",
    ),
    concurrency: int = typer.Option(4, min=1, max=20, help="Concurrent API requests per model."),
    no_plots: bool = typer.Option(False, help="Skip matplotlib chart generation."),
    dry_run: bool = typer.Option(
        False, help="Estimate input tokens and cost per model without making API calls."
    ),
) -> None:
    """Evaluate configured models with checkpoint graphs at 5/10/25/50/75/100 items."""
    from docextract_eu.analysis.report import generate_report_bundle
    from docextract_eu.benchmark.curate import select_mini_subset
    from docextract_eu.benchmark.manifest import load_benchmark_items
    from docextract_eu.eval.metrics import EvaluationMetrics, score_predictions
    from docextract_eu.eval.runners import load_model_specs, run_benchmark

    items = load_benchmark_items(benchmark_path)
    if size is not None and size < len(items):
        items = select_mini_subset(items, size=size)
    specs = load_model_specs(config)
    if models:
        selected = {part.strip() for part in models.split(",") if part.strip()}
        specs = [
            spec
            for spec in specs
            if spec.name in selected or (spec.label and spec.label in selected)
        ]

    if not specs:
        typer.echo(f"No models configured or matched in {config}.")
        return

    if dry_run:
        total_input_tokens = sum(item.chunk.approx_tokens + 600 for item in items)
        est_output_tokens = len(items) * 550
        for spec in specs:
            est_cost = (
                (total_input_tokens / 1_000_000.0) * spec.input_cost_per_1m
                + (est_output_tokens / 1_000_000.0) * spec.output_cost_per_1m
            )
            typer.echo(
                f"dry-run model={spec.display_name} ({spec.name}) provider={spec.provider} "
                f"items={len(items)} est_in={total_input_tokens} "
                f"est_out={est_output_tokens} est_cost=${est_cost:.4f}"
            )
        return

    parsed_checkpoints = sorted(
        {
            int(part.strip())
            for part in checkpoints.split(",")
            if part.strip().isdigit() and 0 < int(part.strip()) <= len(items)
        }
    )
    if items and (not parsed_checkpoints or parsed_checkpoints[-1] != len(items)):
        parsed_checkpoints.append(len(items))

    resolved_output_dir = (
        output_dir if output_dir is not None else _next_eval_run_dir(Path("runs")) / "metrics"
    )
    resolved_report_dir = (
        report_dir if report_dir is not None else resolved_output_dir.parent / "report"
    )
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not no_plots:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            typer.echo(
                "warn: matplotlib is not installed; skipping PNG charts. "
                'Install with: pip install -e ".[eval]"',
                err=True,
            )
            no_plots = True
    typer.echo(
        f"run_dir={resolved_output_dir.parent} metrics_dir={resolved_output_dir} "
        f"report_dir={resolved_report_dir} cache_dir={cache_dir}"
    )
    checkpoint_history: dict[int, list[EvaluationMetrics]] = {}

    def _run_spec_for_wave(
        spec: object,
        sub_items: list[object],
        cp: int,
        cp_metrics_dir: Path,
    ) -> EvaluationMetrics:
        cache_file = cache_dir / f"{spec.name}.jsonl"  # type: ignore[attr-defined]
        preds = run_benchmark(
            items=sub_items,  # type: ignore[arg-type]
            spec=spec,  # type: ignore[arg-type]
            cache_path=cache_file,
            concurrency=concurrency,
            on_progress=lambda done, total, name=spec.display_name: typer.echo(  # type: ignore[attr-defined]
                f"[{name}] {done}/{total}", err=True
            ),
        )
        metrics = score_predictions(
            items=sub_items,  # type: ignore[arg-type]
            predictions=preds,
            model_name=spec.name,  # type: ignore[attr-defined]
            label=spec.label,  # type: ignore[attr-defined]
        )
        (cp_metrics_dir / f"{spec.name}.json").write_text(  # type: ignore[attr-defined]
            metrics.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        (resolved_output_dir / f"{spec.name}.json").write_text(  # type: ignore[attr-defined]
            metrics.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        error_messages = [p.error for p in preds if p.error]
        typer.echo(
            f"checkpoint={cp} model={metrics.display_name} "
            f"parse={metrics.json_parse_rate * 100:.1f}% "
            f"schema={metrics.schema_valid_rate * 100:.1f}% "
            f"field_f1={metrics.field_f1:.3f} "
            f"cost_ok=${metrics.cost_per_successful_task_usd:.5f} "
            f"mean_s={metrics.mean_latency_s:.2f}"
            + (f" errors={len(error_messages)}" if error_messages else "")
        )
        if error_messages:
            typer.echo(f"  sample_error[{metrics.display_name}]: {error_messages[0]}", err=True)
        return metrics

    for cp in parsed_checkpoints:
        sub_items = items[:cp]
        cp_metrics_dir = resolved_output_dir / "checkpoints" / f"at_{cp}" / "metrics"
        cp_report_dir = resolved_output_dir / "checkpoints" / f"at_{cp}" / "report"
        cp_metrics_dir.mkdir(parents=True, exist_ok=True)
        wave_metrics: list[EvaluationMetrics] = []

        if len(specs) == 1:
            try:
                wave_metrics.append(_run_spec_for_wave(specs[0], sub_items, cp, cp_metrics_dir))
            except KeyboardInterrupt as exc:
                cache_file = cache_dir / f"{specs[0].name}.jsonl"
                typer.echo(
                    f"\nInterrupted during {specs[0].display_name}. "
                    f"Completed predictions remain cached in {cache_file}.",
                    err=True,
                )
                raise typer.Exit(code=130) from exc
        else:
            from concurrent.futures import ThreadPoolExecutor

            executor = ThreadPoolExecutor(max_workers=len(specs))
            try:
                futures = [
                    executor.submit(_run_spec_for_wave, spec, sub_items, cp, cp_metrics_dir)
                    for spec in specs
                ]
                for future in futures:
                    wave_metrics.append(future.result())
            except KeyboardInterrupt as exc:
                executor.shutdown(wait=False, cancel_futures=True)
                typer.echo(
                    "\nInterrupted during parallel eval. "
                    f"Completed predictions remain cached in {cache_dir}.",
                    err=True,
                )
                raise typer.Exit(code=130) from exc
            else:
                executor.shutdown(wait=True)

        checkpoint_history[cp] = wave_metrics
        cp_artefacts = generate_report_bundle(
            wave_metrics,
            cp_report_dir,
            make_plots=not no_plots,
            extended_plots=True,
            checkpoint_history=checkpoint_history,
        )
        generate_report_bundle(
            wave_metrics,
            resolved_report_dir,
            make_plots=not no_plots,
            extended_plots=True,
            checkpoint_history=checkpoint_history,
        )
        n_charts = sum(1 for key in cp_artefacts if key.endswith("_png"))
        typer.echo(
            f"checkpoint_report={cp_report_dir} latest_report={resolved_report_dir} "
            f"charts={n_charts}"
        )


@app.command()
def judge(
    benchmark_path: Annotated[
        Path, typer.Argument(help="Path to BenchmarkItem JSONL file.")
    ],
    cache_dir: Annotated[
        Path, typer.Argument(help="Directory of per-model prediction cache JSONLs.")
    ],
    output_dir: Annotated[
        Path, typer.Argument(help="Directory for judge scores, blind map, and audit sheet.")
    ],
    judge_model: str = typer.Option("gemini-2.5-flash", help="Gemini model ID for judging."),
    audit_fraction: float = typer.Option(0.25, help="Fraction sampled for human audit sheet."),
    seed: int = typer.Option(42, help="Deterministic seed for blind labels and audit sampling."),
    dry_run: bool = typer.Option(False, help="Preview pairs to judge without calling Gemini."),
) -> None:
    """Run blind Gemini-as-a-judge scoring and export a human audit sheet."""
    from docextract_eu.benchmark.manifest import load_benchmark_items
    from docextract_eu.eval.gemini_judge import assign_blind_labels, judge_prediction
    from docextract_eu.eval.human_audit import sample_audit_sheet
    from docextract_eu.eval.runners import load_cache

    items = load_benchmark_items(benchmark_path)
    items_by_id = {item.item_id: item for item in items}
    cache_files = sorted(cache_dir.glob("*.jsonl"))
    model_names = [path.stem for path in cache_files]
    blind_map = assign_blind_labels(model_names, seed=seed)

    pairs: list[tuple[str, str, str, str]] = []
    for path in cache_files:
        model_name = path.stem
        anon_label = blind_map[model_name]
        records = load_cache(path)
        for record in records.values():
            if record.error is None and record.item_id in items_by_id:
                pairs.append((record.item_id, model_name, anon_label, record.raw_output))

    output_dir.mkdir(parents=True, exist_ok=True)
    blind_map_path = output_dir / "blind_map.json"
    blind_map_path.write_text(json.dumps(blind_map, indent=2) + "\n", encoding="utf-8")

    if dry_run:
        typer.echo(
            f"dry-run judge_model={judge_model} models={len(model_names)} pairs={len(pairs)}"
        )
        return

    scores = []
    for item_id, _model_name, anon_label, raw_output in pairs:
        score = judge_prediction(
            item=items_by_id[item_id],
            pred_json=raw_output,
            anon_label=anon_label,
            model_id=judge_model,
        )
        scores.append(score)

    scores_path = output_dir / "judge_scores.jsonl"
    with scores_path.open("w", encoding="utf-8") as handle:
        for score in scores:
            handle.write(score.model_dump_json() + "\n")

    audit_sheet = sample_audit_sheet(scores, fraction=audit_fraction, seed=seed)
    audit_path = output_dir / "human_audit_sheet.jsonl"
    with audit_path.open("w", encoding="utf-8") as handle:
        for entry in audit_sheet:
            handle.write(entry.model_dump_json() + "\n")

    typer.echo(f"judge_scores={scores_path} blind_map={blind_map_path} audit_sheet={audit_path}")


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
    written = generate_report_bundle(
        metrics, output_dir, make_plots=not no_plots, extended_plots=True
    )
    for name, path in written.items():
        typer.echo(f"{name}: {path}")


if __name__ == "__main__":
    app()
