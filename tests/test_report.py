"""Tests for Markdown, LaTeX, and chart report generation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from docextract_eu.analysis import report
from docextract_eu.analysis.report import (
    generate_report_bundle,
    render_latex_table,
    render_markdown_leaderboard,
)
from docextract_eu.eval.metrics import EvaluationMetrics


def _make_metrics(
    model_name: str,
    field_f1: float,
    parse_rate: float = 0.95,
    schema_rate: float = 0.90,
    grounding_rate: float = 0.88,
    en_f1: float | None = 0.80,
    nl_f1: float | None = 0.72,
    cost_per_1k_usd: float = 1.50,
) -> EvaluationMetrics:
    by_language: dict[str, dict[str, float]] = {}
    if en_f1 is not None:
        by_language["en"] = {"field_f1": en_f1}
    if nl_f1 is not None:
        by_language["nl"] = {"field_f1": nl_f1}

    return EvaluationMetrics(
        model_name=model_name,
        n_items=20,
        json_parse_rate=parse_rate,
        schema_valid_rate=schema_rate,
        metadata_accuracy={
            "doc_type": 0.9,
            "language": 1.0,
            "effective_date": 0.75,
            "applicability_status": 0.8,
        },
        field_precision=field_f1,
        field_recall=field_f1,
        field_f1=field_f1,
        obligation_type_accuracy=0.85,
        status_accuracy=0.82,
        human_review_f1=0.70,
        quote_grounding_rate=grounding_rate,
        article_f1=0.78,
        recital_f1=0.65,
        by_language=by_language,
        by_doc_type={},
        mean_latency_s=1.2,
        mean_output_tokens=320.0,
        cost_per_1k_usd=cost_per_1k_usd,
    )


def test_render_markdown_leaderboard_sorts_and_has_all_columns() -> None:
    results = [
        _make_metrics("model_low", field_f1=0.612, cost_per_1k_usd=0.40),
        _make_metrics(
            "model_high",
            field_f1=0.894,
            parse_rate=1.0,
            schema_rate=0.98,
            grounding_rate=0.96,
            en_f1=0.910,
            nl_f1=0.875,
            cost_per_1k_usd=2.15,
        ),
        _make_metrics("model_mid", field_f1=0.750, nl_f1=None, cost_per_1k_usd=0.95),
    ]

    output = render_markdown_leaderboard(results)
    lines = output.strip().splitlines()

    expected_columns = [
        "Model",
        "Parse%",
        "Schema%",
        "Field F1",
        "Quote Ground%",
        "EN F1",
        "NL F1",
        "Cost/1k",
    ]
    for column in expected_columns:
        assert column in lines[0]

    assert len(lines) == 5
    assert "model_high" in lines[2]
    assert "100.0%" in lines[2]
    assert "98.0%" in lines[2]
    assert "0.894" in lines[2]
    assert "96.0%" in lines[2]
    assert "0.910" in lines[2]
    assert "0.875" in lines[2]
    assert "$2.15" in lines[2]
    assert "model_mid" in lines[3]
    assert "| - |" in lines[3]
    assert "model_low" in lines[4]


def test_render_latex_table_booktabs_and_escaped_underscores() -> None:
    results = [
        _make_metrics("qwen2.5_7b_base", field_f1=0.550, nl_f1=None, cost_per_1k_usd=0.10),
        _make_metrics("qwen2.5_7b_ft_v2", field_f1=0.840, cost_per_1k_usd=0.25),
    ]

    output = render_latex_table(
        results,
        caption="Comparison of extraction models.",
        label="tab:custom",
    )

    assert r"\toprule" in output
    assert r"\midrule" in output
    assert r"\bottomrule" in output
    assert r"\caption{Comparison of extraction models.}" in output
    assert r"\label{tab:custom}" in output
    assert r"qwen2.5\_7b\_ft\_v2" in output
    assert r"qwen2.5\_7b\_base" in output
    assert r"\$0.25" in output
    assert "--" in output
    assert output.index(r"qwen2.5\_7b\_ft\_v2") < output.index(r"qwen2.5\_7b\_base")


def test_generate_report_bundle_writes_tables_without_matplotlib(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(report, "_import_pyplot", lambda: None)
    results = [
        _make_metrics("alpha_model", field_f1=0.72),
        _make_metrics("beta_model", field_f1=0.83),
    ]

    bundle = generate_report_bundle(results, tmp_path / "reports", make_plots=True)

    assert set(bundle.keys()) == {"leaderboard_md", "results_table_tex"}
    assert bundle["leaderboard_md"] == tmp_path / "reports" / "leaderboard.md"
    assert bundle["results_table_tex"] == tmp_path / "reports" / "results_table.tex"
    assert bundle["leaderboard_md"].exists()
    assert bundle["results_table_tex"].exists()
    assert "beta_model" in bundle["leaderboard_md"].read_text(encoding="utf-8")
    assert r"beta\_model" in bundle["results_table_tex"].read_text(encoding="utf-8")
    assert not (tmp_path / "reports" / "en_nl_comparison.png").exists()
    assert not (tmp_path / "reports" / "grounding_vs_f1.png").exists()


def test_generate_report_bundle_generates_plots_when_pyplot_available(
    tmp_path: Path,
    monkeypatch,
) -> None:
    saved_paths: list[Path] = []
    fake_fig = MagicMock()
    fake_ax = MagicMock()

    def fake_savefig(path: Path, **_kwargs) -> None:
        saved_paths.append(Path(path))
        Path(path).write_bytes(b"png")

    fake_fig.savefig.side_effect = fake_savefig
    fake_plt = MagicMock()
    fake_plt.subplots.return_value = (fake_fig, fake_ax)
    monkeypatch.setattr(report, "_import_pyplot", lambda: fake_plt)

    results = [
        _make_metrics("alpha_model", field_f1=0.72),
        _make_metrics("beta_model", field_f1=0.83),
    ]

    bundle = generate_report_bundle(results, tmp_path / "reports", make_plots=True)

    assert set(bundle.keys()) == {
        "leaderboard_md",
        "results_table_tex",
        "en_nl_comparison_png",
        "grounding_vs_f1_png",
    }
    for path in bundle.values():
        assert path.exists()
    assert saved_paths == [
        tmp_path / "reports" / "en_nl_comparison.png",
        tmp_path / "reports" / "grounding_vs_f1.png",
    ]
    assert fake_plt.close.call_count == 2


def test_generate_report_bundle_make_plots_false(tmp_path: Path, monkeypatch) -> None:
    fake_import = MagicMock()
    monkeypatch.setattr(report, "_import_pyplot", fake_import)

    results = [_make_metrics("only_model", field_f1=0.65)]
    bundle = generate_report_bundle(results, tmp_path / "reports", make_plots=False)

    assert set(bundle.keys()) == {"leaderboard_md", "results_table_tex"}
    fake_import.assert_not_called()
