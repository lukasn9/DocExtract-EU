"""Markdown leaderboard, LaTeX booktabs table, and chart generation for evaluation runs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from docextract_eu.eval.metrics import EvaluationMetrics

__all__ = [
    "generate_report_bundle",
    "render_breakdown_markdown",
    "render_latex_table",
    "render_markdown_leaderboard",
]

_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_LATEX_ESCAPE_RE = re.compile("|".join(re.escape(k) for k in _LATEX_ESCAPES))


def _sort_results(results: list[EvaluationMetrics]) -> list[EvaluationMetrics]:
    return sorted(results, key=lambda item: (-item.field_f1, item.model_name))


def _escape_latex(text: str) -> str:
    return _LATEX_ESCAPE_RE.sub(lambda match: _LATEX_ESCAPES[match.group(0)], text)


def _language_f1(metrics: EvaluationMetrics, language: str) -> float | None:
    lang_metrics = metrics.by_language.get(language)
    if lang_metrics is None or "field_f1" not in lang_metrics:
        return None
    return float(lang_metrics["field_f1"])


def _format_score(value: float | None, missing: str) -> str:
    if value is None:
        return missing
    return f"{value:.3f}"


def render_markdown_leaderboard(results: list[EvaluationMetrics]) -> str:
    """Render evaluation metrics as a Markdown table sorted by field F1 descending."""
    header = (
        "| Model | Parse% | Schema% | Field F1 | Quote Ground% | EN F1 | NL F1 | Cost/1k |"
    )
    separator = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, separator]

    for item in _sort_results(results):
        en_f1 = _format_score(_language_f1(item, "en"), "-")
        nl_f1 = _format_score(_language_f1(item, "nl"), "-")
        row = (
            f"| {item.model_name} "
            f"| {item.json_parse_rate * 100:.1f}% "
            f"| {item.schema_valid_rate * 100:.1f}% "
            f"| {item.field_f1:.3f} "
            f"| {item.quote_grounding_rate * 100:.1f}% "
            f"| {en_f1} "
            f"| {nl_f1} "
            f"| ${item.cost_per_1k_usd:.2f} |"
        )
        lines.append(row)

    return "\n".join(lines) + "\n"


def render_latex_table(
    results: list[EvaluationMetrics],
    caption: str = "Evaluation results on the DocExtract-EU benchmark sorted by field F1.",
    label: str = "tab:results",
) -> str:
    """Render evaluation metrics as a LaTeX booktabs table with escaped model names."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Model & Parse\% & Schema\% & Field F1 & Quote Ground\% & EN F1 & NL F1 & Cost/1k \\",
        r"\midrule",
    ]

    for item in _sort_results(results):
        model_label = _escape_latex(item.model_name)
        en_f1 = _format_score(_language_f1(item, "en"), "--")
        nl_f1 = _format_score(_language_f1(item, "nl"), "--")
        row = (
            f"{model_label} "
            rf"& {item.json_parse_rate * 100:.1f}\% "
            rf"& {item.schema_valid_rate * 100:.1f}\% "
            f"& {item.field_f1:.3f} "
            rf"& {item.quote_grounding_rate * 100:.1f}\% "
            f"& {en_f1} "
            f"& {nl_f1} "
            rf"& \${item.cost_per_1k_usd:.2f} \\"
        )
        lines.append(row)

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"


def _import_pyplot() -> Any | None:
    try:
        import matplotlib

        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


def _plot_en_nl_comparison(
    plt: Any,
    sorted_results: list[EvaluationMetrics],
    output_path: Path,
) -> None:
    labels = [item.model_name for item in sorted_results]
    en_values = [_language_f1(item, "en") or 0.0 for item in sorted_results]
    nl_values = [_language_f1(item, "nl") or 0.0 for item in sorted_results]
    positions = list(range(len(sorted_results)))
    width = 0.36

    fig, ax = plt.subplots(figsize=(max(6.0, len(labels) * 1.4), 4.2))
    ax.bar([pos - width / 2 for pos in positions], en_values, width=width, label="EN F1")
    ax.bar([pos + width / 2 for pos in positions], nl_values, width=width, label="NL F1")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Field F1")
    ax.set_title("English vs Dutch Field F1 by Model")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_grounding_vs_f1(
    plt: Any,
    sorted_results: list[EvaluationMetrics],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    grounding = [item.quote_grounding_rate for item in sorted_results]
    field_f1 = [item.field_f1 for item in sorted_results]

    ax.scatter(grounding, field_f1, s=60)
    for item in sorted_results:
        ax.annotate(
            item.model_name,
            (item.quote_grounding_rate, item.field_f1),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )

    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Quote Grounding Rate")
    ax.set_ylabel("Field F1")
    ax.set_title("Quote Grounding Rate vs Field F1")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def render_breakdown_markdown(
    results: list[EvaluationMetrics],
    dimension: Literal["difficulty", "length_bucket"],
) -> str:
    """Render a Markdown table showing Field F1 broken down by difficulty or length bucket."""
    attr = "by_difficulty" if dimension == "difficulty" else "by_length_bucket"
    keys = sorted({key for item in results for key in getattr(item, attr)})
    if not keys:
        return ""
    header = "| Model | " + " | ".join(keys) + " |"
    separator = "| --- | " + " | ".join("---:" for _ in keys) + " |"
    lines = [header, separator]
    for item in _sort_results(results):
        groups = getattr(item, attr)
        cells = [
            (
                f"{float(groups[key]['field_f1']):.3f}"
                if key in groups and "field_f1" in groups[key]
                else "-"
            )
            for key in keys
        ]
        lines.append(f"| {item.model_name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def generate_report_bundle(
    results: list[EvaluationMetrics],
    output_dir: Path,
    make_plots: bool = True,
) -> dict[str, Path]:
    """Write Markdown leaderboard, LaTeX table, and optional plots to output_dir."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    sorted_results = _sort_results(results)

    leaderboard_path = target_dir / "leaderboard.md"
    leaderboard_path.write_text(render_markdown_leaderboard(sorted_results), encoding="utf-8")

    latex_path = target_dir / "results_table.tex"
    latex_path.write_text(render_latex_table(sorted_results), encoding="utf-8")

    artefacts: dict[str, Path] = {
        "leaderboard_md": leaderboard_path,
        "results_table_tex": latex_path,
    }

    diff_md = render_breakdown_markdown(sorted_results, "difficulty")
    if diff_md:
        diff_path = target_dir / "difficulty_breakdown.md"
        diff_path.write_text(diff_md, encoding="utf-8")
        artefacts["difficulty_breakdown_md"] = diff_path

    len_md = render_breakdown_markdown(sorted_results, "length_bucket")
    if len_md:
        len_path = target_dir / "length_breakdown.md"
        len_path.write_text(len_md, encoding="utf-8")
        artefacts["length_breakdown_md"] = len_path

    if make_plots and sorted_results:
        plt = _import_pyplot()
        if plt is not None:
            en_nl_path = target_dir / "en_nl_comparison.png"
            grounding_path = target_dir / "grounding_vs_f1.png"
            _plot_en_nl_comparison(plt, sorted_results, en_nl_path)
            _plot_grounding_vs_f1(plt, sorted_results, grounding_path)
            artefacts["en_nl_comparison_png"] = en_nl_path
            artefacts["grounding_vs_f1_png"] = grounding_path

    return artefacts
