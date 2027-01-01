"""Markdown leaderboard, LaTeX booktabs table, and chart generation for evaluation runs."""

from __future__ import annotations

import re
import warnings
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
    return sorted(results, key=lambda item: (-item.field_f1, item.display_name))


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
            f"| {item.display_name} "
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


def render_efficiency_markdown(results: list[EvaluationMetrics]) -> str:
    """Render cost-per-task and latency summary metrics as a Markdown table."""
    header = (
        "| Model | Successful | Meta Acc% | Cost/Task | Cost/Success | Mean s | P50 s | P95 s |"
    )
    separator = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, separator]
    for item in _sort_results(results):
        row = (
            f"| {item.display_name} "
            f"| {item.n_successful}/{item.n_items} "
            f"| {item.mean_metadata_accuracy * 100:.1f}% "
            f"| ${item.mean_cost_per_task_usd:.5f} "
            f"| ${item.cost_per_successful_task_usd:.5f} "
            f"| {item.mean_latency_s:.2f} "
            f"| {item.p50_latency_s:.2f} "
            f"| {item.p95_latency_s:.2f} |"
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
        model_label = _escape_latex(item.display_name)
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
        lines.append(f"| {item.display_name} | " + " | ".join(cells) + " |")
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
    labels = [item.display_name for item in sorted_results]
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
            item.display_name,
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


def _plot_accuracy_overview(
    plt: Any,
    sorted_results: list[EvaluationMetrics],
    output_path: Path,
) -> None:
    labels = [item.display_name for item in sorted_results]
    positions = list(range(len(sorted_results)))
    width = 0.2
    series = [
        ("Field F1", [item.field_f1 for item in sorted_results]),
        ("Schema Valid", [item.schema_valid_rate for item in sorted_results]),
        ("Quote Grounding", [item.quote_grounding_rate for item in sorted_results]),
        ("Metadata Acc", [item.mean_metadata_accuracy for item in sorted_results]),
    ]

    fig, ax = plt.subplots(figsize=(max(7.0, len(labels) * 1.8), 4.6))
    for idx, (series_label, values) in enumerate(series):
        offset = (idx - 1.5) * width
        ax.bar([pos + offset for pos in positions], values, width=width, label=series_label)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Accuracy Overview by Model")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_cost_per_task(
    plt: Any,
    sorted_results: list[EvaluationMetrics],
    output_path: Path,
) -> None:
    labels = [item.display_name for item in sorted_results]
    positions = list(range(len(sorted_results)))
    width = 0.36
    cost_success = [item.cost_per_successful_task_usd * 100.0 for item in sorted_results]
    cost_mean = [item.mean_cost_per_task_usd * 100.0 for item in sorted_results]

    fig, ax = plt.subplots(figsize=(max(6.2, len(labels) * 1.5), 4.2))
    ax.bar(
        [pos - width / 2 for pos in positions],
        cost_success,
        width=width,
        label="Cost / successful task (cents)",
    )
    ax.bar(
        [pos + width / 2 for pos in positions],
        cost_mean,
        width=width,
        label="Mean cost / task (cents)",
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("USD cents per task")
    ax.set_title("Cost per Task by Model")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_cost_vs_accuracy(
    plt: Any,
    sorted_results: list[EvaluationMetrics],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    xs = [item.cost_per_successful_task_usd * 100.0 for item in sorted_results]
    ys = [item.field_f1 for item in sorted_results]
    ax.scatter(xs, ys, s=70)
    for item, x, y in zip(sorted_results, xs, ys, strict=True):
        ax.annotate(
            item.display_name, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8
        )
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Cost per Successful Task (USD cents)")
    ax.set_ylabel("Field F1")
    ax.set_title("Cost per Successful Task vs Field F1")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_latency_comparison(
    plt: Any,
    sorted_results: list[EvaluationMetrics],
    output_path: Path,
) -> None:
    labels = [item.display_name for item in sorted_results]
    positions = list(range(len(sorted_results)))
    width = 0.26
    mean_s = [item.mean_latency_s for item in sorted_results]
    p50_s = [item.p50_latency_s for item in sorted_results]
    p95_s = [item.p95_latency_s for item in sorted_results]

    fig, ax = plt.subplots(figsize=(max(6.4, len(labels) * 1.5), 4.2))
    ax.bar([pos - width for pos in positions], mean_s, width=width, label="Mean (s)")
    ax.bar(positions, p50_s, width=width, label="P50 (s)")
    ax.bar([pos + width for pos in positions], p95_s, width=width, label="P95 (s)")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Latency (seconds)")
    ax.set_title("Response Time per Task by Model")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_latency_vs_accuracy(
    plt: Any,
    sorted_results: list[EvaluationMetrics],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    xs = [item.mean_latency_s for item in sorted_results]
    ys = [item.field_f1 for item in sorted_results]
    ax.scatter(xs, ys, s=70)
    for item, x, y in zip(sorted_results, xs, ys, strict=True):
        ax.annotate(
            item.display_name, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8
        )
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Mean Latency per Task (seconds)")
    ax.set_ylabel("Field F1")
    ax.set_title("Latency vs Field F1")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_difficulty_and_length(
    plt: Any,
    sorted_results: list[EvaluationMetrics],
    output_path: Path,
) -> bool:
    diff_keys = sorted({k for item in sorted_results for k in item.by_difficulty})
    len_keys = sorted({k for item in sorted_results for k in item.by_length_bucket})
    if not diff_keys and not len_keys:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(max(9.0, len(sorted_results) * 2.2), 4.4))
    labels = [item.display_name for item in sorted_results]
    positions = list(range(len(sorted_results)))

    for ax, keys, attr, title in (
        (axes[0], diff_keys, "by_difficulty", "Field F1 by Difficulty"),
        (axes[1], len_keys, "by_length_bucket", "Field F1 by Document Length"),
    ):
        if keys:
            width = 0.72 / max(1, len(keys))
            for idx, key in enumerate(keys):
                offset = (idx - (len(keys) - 1) / 2.0) * width
                vals = [
                    float(getattr(item, attr).get(key, {}).get("field_f1", 0.0))
                    for item in sorted_results
                ]
                ax.bar([pos + offset for pos in positions], vals, width=width, label=key)
            ax.set_xticks(positions)
            ax.set_xticklabels(labels, rotation=20, ha="right")
            ax.set_ylim(0.0, 1.05)
            ax.set_ylabel("Field F1")
            ax.legend(fontsize=8)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
        else:
            ax.set_axis_off()
        ax.set_title(title)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def _plot_progress_over_checkpoints(
    plt: Any,
    checkpoint_history: dict[int, list[EvaluationMetrics]],
    output_path: Path,
) -> bool:
    checkpoints = sorted(checkpoint_history.keys())
    if len(checkpoints) < 2:
        return False

    model_ids = sorted(
        {item.model_name for items in checkpoint_history.values() for item in items}
    )
    display_by_id = {
        item.model_name: item.display_name
        for items in checkpoint_history.values()
        for item in items
    }

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6))
    panels = [
        (axes[0][0], "Field F1", lambda m: m.field_f1, (0.0, 1.05)),
        (axes[0][1], "Schema Valid Rate", lambda m: m.schema_valid_rate, (0.0, 1.05)),
        (
            axes[1][0],
            "Cost / Successful Task (USD cents)",
            lambda m: m.cost_per_successful_task_usd * 100.0,
            None,
        ),
        (axes[1][1], "Mean Latency (s)", lambda m: m.mean_latency_s, None),
    ]

    for model_id in model_ids:
        xs: list[int] = []
        series_map: dict[str, list[float]] = {title: [] for _, title, _, _ in panels}
        for cp in checkpoints:
            match = next((m for m in checkpoint_history[cp] if m.model_name == model_id), None)
            if match is None:
                continue
            xs.append(cp)
            for _, title, getter, _ in panels:
                series_map[title].append(getter(match))
        if not xs:
            continue
        label = display_by_id[model_id]
        for ax, title, _, _ in panels:
            ax.plot(xs, series_map[title], marker="o", label=label)

    for ax, title, _, ylim in panels:
        ax.set_title(title)
        ax.set_xlabel("Problems Completed")
        ax.set_xticks(checkpoints)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def generate_report_bundle(
    results: list[EvaluationMetrics],
    output_dir: Path,
    make_plots: bool = True,
    *,
    extended_plots: bool = False,
    checkpoint_history: dict[int, list[EvaluationMetrics]] | None = None,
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

    if extended_plots:
        efficiency_path = target_dir / "efficiency.md"
        efficiency_path.write_text(render_efficiency_markdown(sorted_results), encoding="utf-8")
        artefacts["efficiency_md"] = efficiency_path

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
        if plt is None:
            warnings.warn(
                "matplotlib is not installed; skipping chart generation. "
                'Install with: pip install -e ".[eval]"',
                stacklevel=2,
            )
        else:
            en_nl_path = target_dir / "en_nl_comparison.png"
            grounding_path = target_dir / "grounding_vs_f1.png"
            _plot_en_nl_comparison(plt, sorted_results, en_nl_path)
            _plot_grounding_vs_f1(plt, sorted_results, grounding_path)
            artefacts["en_nl_comparison_png"] = en_nl_path
            artefacts["grounding_vs_f1_png"] = grounding_path

            if extended_plots:
                acc_path = target_dir / "accuracy_overview.png"
                cost_path = target_dir / "cost_per_task.png"
                cost_acc_path = target_dir / "cost_vs_accuracy.png"
                lat_path = target_dir / "latency_comparison.png"
                lat_acc_path = target_dir / "latency_vs_accuracy.png"
                _plot_accuracy_overview(plt, sorted_results, acc_path)
                _plot_cost_per_task(plt, sorted_results, cost_path)
                _plot_cost_vs_accuracy(plt, sorted_results, cost_acc_path)
                _plot_latency_comparison(plt, sorted_results, lat_path)
                _plot_latency_vs_accuracy(plt, sorted_results, lat_acc_path)
                artefacts.update(
                    {
                        "accuracy_overview_png": acc_path,
                        "cost_per_task_png": cost_path,
                        "cost_vs_accuracy_png": cost_acc_path,
                        "latency_comparison_png": lat_path,
                        "latency_vs_accuracy_png": lat_acc_path,
                    }
                )
                diff_len_path = target_dir / "difficulty_and_length.png"
                if _plot_difficulty_and_length(plt, sorted_results, diff_len_path):
                    artefacts["difficulty_and_length_png"] = diff_len_path

                if checkpoint_history:
                    progress_path = target_dir / "progress_over_checkpoints.png"
                    if _plot_progress_over_checkpoints(plt, checkpoint_history, progress_path):
                        artefacts["progress_over_checkpoints_png"] = progress_path

    return artefacts
