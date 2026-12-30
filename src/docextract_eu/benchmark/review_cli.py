"""Interactive CLI and sign-off helper for manual benchmark verification."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from docextract_eu.benchmark.manifest import load_benchmark_items, save_benchmark_items
from docextract_eu.dataset.verify import VerificationReport, verify_extraction
from docextract_eu.schema import BenchmarkItem

review_app = typer.Typer(help="Manually verify held-out benchmark items.")
_console = Console()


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


@review_app.command()
def summary(
    items_path: Annotated[
        Path, typer.Argument(help="Path to benchmark items JSONL file.")
    ],
) -> None:
    """Print a Rich summary table by language, doc_type, and verification status."""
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

    lang_counts = Counter(item.chunk.language for item in items)
    lang_verified = Counter(
        item.chunk.language for item in items if item.verified_by and item.verified_at
    )
    lang_table = Table(title="By Language")
    lang_table.add_column("Language")
    lang_table.add_column("Total", justify="right")
    lang_table.add_column("Verified", justify="right")
    for language in sorted(lang_counts):
        lang_table.add_row(language, str(lang_counts[language]), str(lang_verified[language]))
    _console.print(lang_table)

    type_counts = Counter(item.chunk.doc_type for item in items)
    type_verified = Counter(
        item.chunk.doc_type for item in items if item.verified_by and item.verified_at
    )
    type_table = Table(title="By Document Type")
    type_table.add_column("Doc Type")
    type_table.add_column("Total", justify="right")
    type_table.add_column("Verified", justify="right")
    for doc_type in sorted(type_counts):
        type_table.add_row(doc_type, str(type_counts[doc_type]), str(type_verified[doc_type]))
    _console.print(type_table)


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
    """Interactively review unverified benchmark items with live verification checks."""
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
        report = verify_extraction(
            item.gold,
            item.chunk.text,
            expected_language=item.chunk.language,
        )
        header = (
            f"Item {position}/{len(pending_indices)}: {item.item_id} "
            f"({item.chunk.doc_type}, {item.chunk.language}, "
            f"negative={item.is_negative_case})"
        )
        _console.rule(header)
        chunk_title = f"Chunk: {item.chunk.section_heading or item.chunk.title}"
        _console.print(Panel(item.chunk.text, title=chunk_title))
        _console.print(Panel(item.gold.model_dump_json(indent=2), title="Gold Extraction"))
        _console.print(_render_verification(report))

        choice = typer.prompt("Action [a=approve, s=skip, q=quit]", default="s").strip().lower()
        if choice in {"q", "quit"}:
            break
        if choice in {"a", "approve"}:
            notes = typer.prompt("Notes (optional)", default="", show_default=False)
            try:
                items[idx] = sign_off_item(item, reviewer=reviewer, notes=notes)
            except ValueError as exc:
                _console.print(f"[red]Cannot approve:[/red] {exc}")
                continue
            approved_count += 1
            _console.print(f"[green]Approved[/green] {item.item_id}.")

    if approved_count > 0:
        save_benchmark_items(items, target_path)
        _console.print(f"Saved {approved_count} newly verified item(s) to {target_path}.")
    else:
        _console.print("No items approved; output file left unchanged.")
