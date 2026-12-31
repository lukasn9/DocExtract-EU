"""Interactive CLI and workflow commands for benchmark curation, review, and export."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from docextract_eu.benchmark.curate import (
    MAX_BENCHMARK_TOKENS,
    MIN_BENCHMARK_TOKENS,
    build_benchmark_items,
    curate_benchmark_chunks,
    freeze_benchmark,
)
from docextract_eu.benchmark.kaggle_export import export_kaggle_bundles
from docextract_eu.benchmark.manifest import load_benchmark_items, save_benchmark_items
from docextract_eu.benchmark.sources import fetch_benchmark_only_chunks
from docextract_eu.dataset.verify import VerificationReport, verify_extraction
from docextract_eu.ingest.base import load_jsonl, save_jsonl
from docextract_eu.schema import BenchmarkItem, Difficulty, DocumentChunk, ExtractionResult

review_app = typer.Typer(help="Curate, verify, freeze, and export held-out benchmarks.")
_console = Console()
_VALID_DIFFICULTIES: tuple[Difficulty, ...] = ("easy", "medium", "hard")


def sign_off_item(
    item: BenchmarkItem,
    reviewer: str,
    notes: str = "",
    min_quote_score: float = 0.92,
) -> BenchmarkItem:
    """Verify a benchmark item and return a copy stamped with reviewer sign-off metadata."""
    cleaned_reviewer = reviewer.strip()
    if not cleaned_reviewer:
        raise ValueError("Reviewer name must not be empty.")

    report = verify_extraction(
        item.gold,
        item.chunk.text,
        min_quote_score=min_quote_score,
        expected_language=item.chunk.language,
    )
    if not report.passed:
        detail = "; ".join(report.errors)
        raise ValueError(f"Verification failed for {item.item_id}: {detail}")

    return item.model_copy(
        update={
            "verified_by": cleaned_reviewer,
            "verified_at": datetime.now(UTC).isoformat(),
            "notes": notes if notes else item.notes,
        }
    )


def _render_verification(report: VerificationReport) -> Panel:
    """Format a VerificationReport as a Rich panel for interactive review."""
    status = "[green]PASS[/green]" if report.passed else "[red]FAIL[/red]"
    lines = [f"Status: {status}"]
    if report.quote_scores:
        scores = ", ".join(f"{score:.3f}" for score in report.quote_scores)
        lines.append(f"Quote scores: {scores}")
    if report.article_checks:
        checks = ", ".join("ok" if ok else "missing" for ok in report.article_checks)
        lines.append(f"Article checks: {checks}")
    if report.recital_checks:
        checks = ", ".join("ok" if ok else "missing" for ok in report.recital_checks)
        lines.append(f"Recital checks: {checks}")
    if report.errors:
        lines.append("Errors:")
        lines.extend(f"  - {error}" for error in report.errors)
    return Panel("\n".join(lines), title="Verification")


def _print_breakdown_table(
    title: str,
    label: str,
    items: list[BenchmarkItem],
    getter: callable,
) -> None:
    counts = Counter(getter(item) for item in items)
    verified = Counter(
        getter(item) for item in items if item.verified_by and item.verified_at
    )
    table = Table(title=title)
    table.add_column(label)
    table.add_column("Total", justify="right")
    table.add_column("Verified", justify="right")
    for key in sorted(counts):
        table.add_row(str(key), str(counts[key]), str(verified[key]))
    _console.print(table)


def _edit_gold_in_editor(gold: ExtractionResult) -> ExtractionResult:
    editor = os.environ.get("EDITOR") or os.environ.get("VISUAL") or "nano"
    editor_cmd = shlex.split(editor)
    with tempfile.NamedTemporaryFile(
        mode="w+", suffix=".json", encoding="utf-8", delete=False
    ) as handle:
        tmp_path = Path(handle.name)
        handle.write(gold.model_dump_json(indent=2) + "\n")
    try:
        subprocess.run([*editor_cmd, str(tmp_path)], check=True)
        updated_text = tmp_path.read_text(encoding="utf-8")
        return ExtractionResult.model_validate_json(updated_text)
    finally:
        tmp_path.unlink(missing_ok=True)


@review_app.command()
def summary(
    items_path: Annotated[
        Path, typer.Argument(help="Path to benchmark items JSONL file.")
    ],
) -> None:
    """Print Rich summary tables by language, doc_type, split, difficulty, and length."""
    items = load_benchmark_items(items_path)

    total = len(items)
    verified = sum(1 for item in items if item.verified_by and item.verified_at)
    unverified = total - verified
    negative_cases = sum(1 for item in items if item.is_negative_case)

    status_table = Table(title="Verification Status")
    status_table.add_column("Metric")
    status_table.add_column("Count", justify="right")
    status_table.add_row("Total items", str(total))
    status_table.add_row("Verified", str(verified))
    status_table.add_row("Unverified", str(unverified))
    status_table.add_row("Negative cases", str(negative_cases))
    _console.print(status_table)

    _print_breakdown_table("By Split", "Split", items, lambda item: item.split)
    _print_breakdown_table("By Language", "Language", items, lambda item: item.chunk.language)
    _print_breakdown_table("By Difficulty", "Difficulty", items, lambda item: item.difficulty)
    _print_breakdown_table("By Length Bucket", "Length", items, lambda item: item.length_bucket)
    _print_breakdown_table("By Document Type", "Doc Type", items, lambda item: item.chunk.doc_type)


@review_app.command()
def review(
    items_path: Annotated[
        Path, typer.Argument(help="Path to benchmark items JSONL file.")
    ],
    reviewer: Annotated[
        str, typer.Option("--reviewer", "-r", help="Reviewer identifier.")
    ],
    output_path: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Destination JSONL path; defaults to overwriting items_path.",
        ),
    ] = None,
) -> None:
    """Interactively review, edit, and verify benchmark items."""
    items = load_benchmark_items(items_path)
    target_path = output_path or items_path
    approved_count = 0

    pending_indices = [
        idx for idx, item in enumerate(items) if not (item.verified_by and item.verified_at)
    ]
    if not pending_indices:
        _console.print("All benchmark items are already verified.")
        return

    for position, idx in enumerate(pending_indices, start=1):
        item = items[idx]
        while True:
            report = verify_extraction(
                item.gold,
                item.chunk.text,
                expected_language=item.chunk.language,
            )
            header = (
                f"Item {position}/{len(pending_indices)}: {item.item_id} "
                f"(split={item.split}, {item.chunk.doc_type}, {item.chunk.language}, "
                f"difficulty={item.difficulty}, length={item.length_bucket}, "
                f"negative={item.is_negative_case})"
            )
            _console.rule(header)
            chunk_title = f"Chunk: {item.chunk.section_heading or item.chunk.title}"
            _console.print(Panel(item.chunk.text, title=chunk_title))
            _console.print(Panel(item.gold.model_dump_json(indent=2), title="Gold Extraction"))
            _console.print(_render_verification(report))

            choice = (
                typer.prompt("Action [a=approve, e=edit, m=meta, s=skip, q=quit]", default="s")
                .strip()
                .lower()
            )
            if choice in {"q", "quit"}:
                if approved_count > 0:
                    save_benchmark_items(items, target_path)
                    _console.print(
                        f"Saved {approved_count} newly verified item(s) to {target_path}."
                    )
                else:
                    _console.print("No items approved; output file left unchanged.")
                return
            if choice in {"s", "skip"}:
                break
            if choice in {"m", "meta"}:
                raw_diff = (
                    typer.prompt(
                        "Difficulty [easy/medium/hard]",
                        default=item.difficulty,
                    )
                    .strip()
                    .lower()
                )
                if raw_diff not in _VALID_DIFFICULTIES:
                    _console.print(f"[red]Invalid difficulty:[/red] {raw_diff}")
                    continue
                is_neg = typer.confirm(
                    "Is negative/abstention case?", default=item.is_negative_case
                )
                item = item.model_copy(
                    update={"difficulty": raw_diff, "is_negative_case": is_neg}
                )
                items[idx] = item
                continue
            if choice in {"e", "edit"}:
                try:
                    updated_gold = _edit_gold_in_editor(item.gold)
                except Exception as exc:
                    _console.print(f"[red]Invalid edited JSON:[/red] {exc}")
                    continue
                item = item.model_copy(
                    update={
                        "gold": updated_gold,
                        "is_negative_case": len(updated_gold.fields) == 0,
                    }
                )
                items[idx] = item
                continue
            if choice in {"a", "approve"}:
                notes = typer.prompt("Notes (optional)", default="", show_default=False)
                try:
                    items[idx] = sign_off_item(item, reviewer=reviewer, notes=notes)
                except ValueError as exc:
                    _console.print(f"[red]Cannot approve:[/red] {exc}")
                    continue
                approved_count += 1
                _console.print(f"[green]Approved[/green] {item.item_id}.")
                break

    if approved_count > 0:
        save_benchmark_items(items, target_path)
        _console.print(f"Saved {approved_count} newly verified item(s) to {target_path}.")
    else:
        _console.print("No items approved; output file left unchanged.")


@review_app.command()
def curate(
    output_dir: Annotated[
        Path, typer.Argument(help="Output directory for candidate benchmark pools and items.")
    ],
    train_path: Annotated[
        Path, typer.Option("--train", help="Training chunks JSONL for leakage checks.")
    ] = Path("data/splits_v2/train.jsonl"),
    val_path: Annotated[
        Path, typer.Option("--val", help="Validation chunks JSONL for leakage checks.")
    ] = Path("data/splits_v2/val.jsonl"),
    existing_benchmark: Annotated[
        Path | None,
        typer.Option(
            "--existing-benchmark",
            help="Optional existing held-out benchmark chunks JSONL.",
        ),
    ] = Path("data/splits_v2/benchmark.jsonl"),
    public_size: int = typer.Option(50, help="Target item count for the public split."),
    private_size: int = typer.Option(50, help="Target item count for the private split."),
    min_tokens: int = typer.Option(
        MIN_BENCHMARK_TOKENS, help="Minimum chunk size in approx tokens."
    ),
    max_tokens: int = typer.Option(
        MAX_BENCHMARK_TOKENS, help="Maximum chunk size in approx tokens."
    ),
    max_chunks_per_doc: int = typer.Option(
        40, help="Max chunks fetched per benchmark-only document."
    ),
    seed: int = typer.Option(42, help="Deterministic shuffle seed."),
    skip_fetch: bool = typer.Option(False, help="Skip fetching benchmark-only web sources."),
    draft_gold: bool = typer.Option(False, help="Draft initial gold JSON via distil_chunks."),
    provider: str = typer.Option("deepseek", help="Teacher provider when --draft-gold is enabled."),
    model: str | None = typer.Option(None, help="Optional teacher model ID override."),
    cache_path: Annotated[
        Path, typer.Option("--cache", help="Teacher cache JSONL path.")
    ] = Path("data/cache.jsonl"),
    max_cost_usd: float = typer.Option(2.0, help="Hard USD cap per split when drafting gold."),
    concurrency: int = typer.Option(4, min=1, max=20, help="Concurrent teacher API calls."),
    dry_run: bool = typer.Option(True, help="Estimate cost without API calls when drafting gold."),
) -> None:
    """Assemble leak-free public and private benchmark candidate pools."""
    pool_chunks: list[DocumentChunk] = []
    if existing_benchmark is not None and existing_benchmark.is_file():
        pool_chunks.extend(load_jsonl(DocumentChunk, existing_benchmark))

    if not skip_fetch:
        fetched, fetch_stats = fetch_benchmark_only_chunks(
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            max_chunks_per_doc=max_chunks_per_doc,
            skip_errors=True,
        )
        pool_chunks.extend(fetched)
        typer.echo(f"fetch_stats={json.dumps(fetch_stats)}")

    train_chunks = load_jsonl(DocumentChunk, train_path) if train_path.is_file() else []
    val_chunks = load_jsonl(DocumentChunk, val_path) if val_path.is_file() else []

    public_chunks, private_chunks, summary_data = curate_benchmark_chunks(
        pool_chunks=pool_chunks,
        train_chunks=train_chunks,
        val_chunks=val_chunks,
        public_size=public_size,
        private_size=private_size,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    save_jsonl(public_chunks, output_dir / "public_chunks.jsonl")
    save_jsonl(private_chunks, output_dir / "private_chunks.jsonl")
    typer.echo(json.dumps(summary_data, indent=2))

    if not draft_gold:
        return

    import httpx

    from docextract_eu.dataset.distil import DistilStats, distil_chunks

    for split_name, prefix, chunks in (
        ("public", "pub", public_chunks),
        ("private", "priv", private_chunks),
    ):
        def _report_progress(
            done: int,
            total: int,
            current_stats: DistilStats,
            label: str = split_name,
        ) -> None:
            ok_count = current_stats.passed_first_try + current_stats.passed_after_retry
            typer.echo(
                f"[{label} {done}/{total}] ok={ok_count} "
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
                concurrency=concurrency,
                on_progress=None if dry_run else _report_progress,
                on_retry=None if dry_run else (lambda msg: typer.echo(msg, err=True)),
                dry_run=dry_run,
            )
        except KeyboardInterrupt as exc:
            typer.echo(
                f"\nInterrupted during {split_name} drafting. "
                f"Completed chunks remain cached in {cache_path}.",
                err=True,
            )
            raise typer.Exit(code=130) from exc
        except httpx.HTTPStatusError as exc:
            body = exc.response.text.strip()[:400]
            typer.echo(
                f"HTTP {exc.response.status_code} from teacher API: {body or exc}\n"
                f"Completed chunks remain cached in {cache_path}.",
                err=True,
            )
            raise typer.Exit(code=1) from exc
        typer.echo(f"{split_name}_draft_stats={stats.model_dump_json()}")
        if not dry_run and pairs:
            items = build_benchmark_items(pairs, split=split_name, id_prefix=prefix)  # type: ignore[arg-type]
            save_benchmark_items(items, output_dir / f"{split_name}_candidates.jsonl")


@review_app.command()
def freeze(
    public_items_path: Annotated[
        Path, typer.Argument(help="Verified public BenchmarkItem JSONL.")
    ],
    private_items_path: Annotated[
        Path, typer.Argument(help="Verified private BenchmarkItem JSONL.")
    ],
    public_dir: Annotated[
        Path, typer.Option("--public-dir", help="Repo directory for frozen public split.")
    ] = Path("benchmarks/v1"),
    private_dir: Annotated[
        Path, typer.Option("--private-dir", help="Gitignored directory for frozen private split.")
    ] = Path("data/benchmarks/v1"),
    train_path: Annotated[
        Path | None, typer.Option("--train", help="Optional training chunks JSONL for check.")
    ] = Path("data/splits_v2/train.jsonl"),
    val_path: Annotated[
        Path | None, typer.Option("--val", help="Optional validation chunks JSONL for check.")
    ] = Path("data/splits_v2/val.jsonl"),
    version: str = typer.Option("v1", help="Benchmark version label."),
    mini_size: int = typer.Option(10, help="Stratified mini public subset size (0 to skip)."),
    allow_unverified: bool = typer.Option(
        False, help="Allow freezing items without manual reviewer sign-off."
    ),
) -> None:
    """Validate disjointness and write frozen public/private benchmark artefacts."""
    public_items = load_benchmark_items(public_items_path)
    private_items = load_benchmark_items(private_items_path)
    train_chunks = (
        load_jsonl(DocumentChunk, train_path) if train_path and train_path.is_file() else None
    )
    val_chunks = (
        load_jsonl(DocumentChunk, val_path) if val_path and val_path.is_file() else None
    )

    written = freeze_benchmark(
        public_items=public_items,
        private_items=private_items,
        public_dir=public_dir,
        private_dir=private_dir,
        train_chunks=train_chunks,
        val_chunks=val_chunks,
        version=version,
        require_verified=not allow_unverified,
        mini_size=mini_size,
    )
    for name, path in written.items():
        typer.echo(f"{name}: {path}")


@review_app.command(name="export-kaggle")
def export_kaggle(
    public_items_path: Annotated[
        Path, typer.Argument(help="Frozen public BenchmarkItem JSONL.")
    ],
    private_items_path: Annotated[
        Path, typer.Argument(help="Frozen private BenchmarkItem JSONL.")
    ],
    kaggle_username: Annotated[
        str, typer.Option("--username", help="Your Kaggle username slug.")
    ],
    output_root: Annotated[
        Path, typer.Option("--output-dir", help="Destination directory for Kaggle bundles.")
    ] = Path("data/kaggle"),
    version: str = typer.Option("v1", help="Benchmark version label."),
) -> None:
    """Export public dataset, private dataset, and model card bundles for Kaggle."""
    written = export_kaggle_bundles(
        public_items_path=public_items_path,
        private_items_path=private_items_path,
        output_root=output_root,
        kaggle_username=kaggle_username,
        version=version,
    )
    for name, path in written.items():
        typer.echo(f"{name}: {path}")
