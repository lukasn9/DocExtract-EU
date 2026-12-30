"""Command-line entry point for DocExtract-EU workflows."""

from __future__ import annotations

import typer

app = typer.Typer(
    name="docextract",
    help="Tools for DocExtract-EU corpus ingestion, benchmarking, fine-tuning, and evaluation.",
    no_args_is_help=True,
)


@app.command()
def version() -> None:
    """Print the installed package version."""
    from docextract_eu import __version__

    typer.echo(__version__)


if __name__ == "__main__":
    app()
