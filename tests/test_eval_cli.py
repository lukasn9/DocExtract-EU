"""Unit tests for eval model config loading, retries, concurrency, and stratified metrics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from docextract_eu.analysis.report import (
    generate_report_bundle,
    render_breakdown_markdown,
    render_markdown_leaderboard,
)
from docextract_eu.benchmark.manifest import save_benchmark_items
from docextract_eu.cli import app
from docextract_eu.eval.metrics import score_predictions
from docextract_eu.eval.runners import (
    ModelSpec,
    PredictionRecord,
    load_model_specs,
    run_anthropic,
    run_benchmark,
)
from docextract_eu.schema import (
    BenchmarkItem,
    DocumentChunk,
    DocumentMetadata,
    ExtractionResult,
    Summary,
)


def _item(
    item_id: str,
    difficulty: str = "easy",
    length_bucket: str = "short",
    is_negative_case: bool = False,
) -> BenchmarkItem:
    text = f"Sample clause for {item_id}."
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    chunk = DocumentChunk(
        chunk_id=f"c-{item_id}",
        doc_id="doc-1",
        doc_family_id="fam-1",
        title="Doc",
        doc_type="regulation",
        language="en",
        section_heading="Art. 1",
        text=text,
        char_count=len(text),
        approx_tokens=600,
        sha256=digest,
    )
    gold = ExtractionResult(
        document=DocumentMetadata(
            title="Doc",
            doc_type="regulation",
            language="en",
            effective_date=None,
            applicability_status="in_force",
        ),
        fields=[],
        summary=Summary(executive_bullets=["Summary."]),
    )
    return BenchmarkItem(
        item_id=item_id,
        chunk=chunk,
        gold=gold,
        difficulty=difficulty,  # type: ignore[arg-type]
        length_bucket=length_bucket,  # type: ignore[arg-type]
        is_negative_case=is_negative_case,
    )


def test_populated_models_yaml_loads_with_labels(tmp_path: Path) -> None:
    specs = load_model_specs(Path("configs/eval/models.yaml"))
    assert len(specs) >= 1
    assert all(s.display_name for s in specs)
    assert all(s.model_id for s in specs)

    empty_cfg = tmp_path / "empty.yaml"
    empty_cfg.write_text("models: []\n", encoding="utf-8")
    assert load_model_specs(empty_cfg) == []


def test_load_model_specs_expands_shorthand_providers(tmp_path: Path) -> None:
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "models:\n"
        "  - provider: openrouter\n"
        "    model_id: anthropic/claude-sonnet-4\n"
        "  - provider: anthropic\n"
        "    model_id: claude-3-5-haiku-latest\n"
        "  - provider: local_server\n"
        "    model_id: DocExtract-EU-M_8B_Q4_K_M\n",
        encoding="utf-8",
    )
    specs = load_model_specs(cfg)
    assert len(specs) == 3
    assert specs[0].provider == "openai_compat"
    assert specs[0].base_url == "https://openrouter.ai/api/v1"
    assert specs[0].api_key_env == "OPENROUTER_API_KEY"
    assert specs[0].name == "anthropic-claude-sonnet-4"
    assert specs[0].max_tokens == 8192
    assert specs[1].provider == "anthropic"
    assert specs[1].api_key_env == "ANTHROPIC_API_KEY"
    assert specs[2].provider == "openai_compat"
    assert specs[2].base_url == "http://localhost:1234/v1"
    assert specs[2].api_key_env is None


def test_run_anthropic_retries_without_temperature_on_400() -> None:
    item = _item("t1")
    seen_bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_bodies.append(body)
        if len(seen_bodies) == 1:
            return httpx.Response(
                400,
                json={"error": {"message": "`temperature` is deprecated for this model."}},
            )
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "{}"}],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    spec = ModelSpec(name="anth", provider="anthropic", model_id="claude-next")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        record = run_anthropic(item, spec, client=client, api_key="k")

    assert record.error is None
    assert len(seen_bodies) == 2
    assert "temperature" in seen_bodies[0]
    assert "temperature" not in seen_bodies[1]


def test_run_benchmark_concurrent_preserves_order(tmp_path: Path) -> None:
    items = [_item(f"i-{idx}") for idx in range(4)]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        content = body["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content[:12]}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            },
        )

    spec = ModelSpec(name="par", provider="openai_compat", model_id="m")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        records = run_benchmark(
            items,
            spec,
            cache_path=tmp_path / "cache.jsonl",
            client=client,
            api_key="k",
            concurrency=3,
        )

    assert [r.item_id for r in records] == [f"i-{idx}" for idx in range(4)]


def test_metrics_stratify_by_difficulty_length_and_abstention() -> None:
    item_easy = _item("e1", difficulty="easy", length_bucket="short", is_negative_case=False)
    item_hard = _item("h1", difficulty="hard", length_bucket="long", is_negative_case=True)

    valid_empty = item_easy.gold.model_dump_json()
    preds = [
        PredictionRecord(
            item_id="e1",
            model_name="m",
            raw_output=valid_empty,
            latency_s=0.1,
            input_tokens=10,
            output_tokens=10,
            cost_usd=0.0,
        ),
        PredictionRecord(
            item_id="h1",
            model_name="m",
            raw_output=valid_empty,
            latency_s=0.2,
            input_tokens=10,
            output_tokens=10,
            cost_usd=0.0,
        ),
    ]

    metrics = score_predictions([item_easy, item_hard], preds, model_name="m")
    assert set(metrics.by_difficulty.keys()) == {"easy", "hard"}
    assert set(metrics.by_length_bucket.keys()) == {"long", "short"}
    assert metrics.abstention_accuracy == pytest.approx(1.0)

    md = render_breakdown_markdown([metrics], "difficulty")
    assert "| easy | hard |" in md
    assert "| m |" in md


def test_metrics_cost_per_success_latency_and_labels(tmp_path: Path) -> None:
    item_ok = _item("ok1", difficulty="easy", length_bucket="short")
    item_bad = _item("bad1", difficulty="hard", length_bucket="long")
    valid_json = item_ok.gold.model_dump_json()

    preds = [
        PredictionRecord(
            item_id="ok1",
            model_name="m-raw",
            raw_output=valid_json,
            latency_s=1.0,
            input_tokens=100,
            output_tokens=50,
            cost_usd=0.02,
        ),
        PredictionRecord(
            item_id="bad1",
            model_name="m-raw",
            raw_output="not json",
            latency_s=5.0,
            input_tokens=100,
            output_tokens=50,
            cost_usd=0.04,
        ),
    ]
    metrics = score_predictions(
        [item_ok, item_bad],
        preds,
        model_name="m-raw",
        label="My Custom Model",
    )
    assert metrics.display_name == "My Custom Model"
    assert metrics.n_successful == 1
    assert metrics.mean_cost_per_task_usd == pytest.approx(0.03)
    assert metrics.cost_per_successful_task_usd == pytest.approx(0.06)
    assert metrics.p50_latency_s == pytest.approx(3.0)
    assert metrics.p95_latency_s == pytest.approx(4.8)
    assert metrics.mean_metadata_accuracy == pytest.approx(0.5)
    assert "My Custom Model" in render_markdown_leaderboard([metrics])

    report_out = generate_report_bundle(
        [metrics],
        tmp_path / "ext_report",
        make_plots=True,
        extended_plots=True,
        checkpoint_history={1: [metrics], 2: [metrics]},
    )
    assert report_out["efficiency_md"].is_file()
    if "accuracy_overview_png" in report_out:
        for key in (
            "accuracy_overview_png",
            "cost_per_task_png",
            "cost_vs_accuracy_png",
            "latency_comparison_png",
            "latency_vs_accuracy_png",
            "difficulty_and_length_png",
            "progress_over_checkpoints_png",
        ):
            assert report_out[key].is_file()


def test_eval_cli_emits_checkpoint_reports(tmp_path: Path, monkeypatch) -> None:
    items = [
        _item(
            f"i-{idx}",
            difficulty=("easy", "medium", "hard")[idx % 3],
            length_bucket=("short", "medium", "long")[idx % 3],
        )
        for idx in range(6)
    ]
    bench_path = tmp_path / "bench.jsonl"
    save_benchmark_items(items, bench_path)

    cfg_path = tmp_path / "models.yaml"
    cfg_path.write_text(
        "models:\n"
        "  - provider: openai\n"
        "    model_id: fake-model\n"
        "    label: Fake Label\n",
        encoding="utf-8",
    )

    def fake_run_benchmark(items, spec, cache_path=None, concurrency=1, on_progress=None):
        return [
            PredictionRecord(
                item_id=item.item_id,
                model_name=spec.name,
                raw_output=item.gold.model_dump_json(),
                latency_s=0.5,
                input_tokens=100,
                output_tokens=50,
                cost_usd=0.01,
            )
            for item in items
        ]

    monkeypatch.setattr("docextract_eu.eval.runners.run_benchmark", fake_run_benchmark)
    metrics_dir = tmp_path / "metrics"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "eval",
            str(bench_path),
            "--config",
            str(cfg_path),
            "--output-dir",
            str(metrics_dir),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--checkpoints",
            "2,5",
        ],
    )
    assert result.exit_code == 0, result.output
    for cp in (2, 5, 6):
        assert (metrics_dir / "checkpoints" / f"at_{cp}" / "report" / "leaderboard.md").is_file()
        assert (metrics_dir / "checkpoints" / f"at_{cp}" / "report" / "efficiency.md").is_file()
    assert "Fake Label" in (tmp_path / "report" / "leaderboard.md").read_text(encoding="utf-8")

    sized_res = runner.invoke(
        app,
        [
            "eval",
            str(bench_path),
            "--config",
            str(cfg_path),
            "--output-dir",
            str(tmp_path / "sized_metrics"),
            "--cache-dir",
            str(tmp_path / "sized_cache"),
            "--size",
            "2",
            "--no-plots",
        ],
    )
    assert sized_res.exit_code == 0, sized_res.output
    sized_metrics = json.loads(
        (tmp_path / "sized_metrics" / "fake-model.json").read_text(encoding="utf-8")
    )
    assert sized_metrics["n_items"] == 2


def test_strip_markdown_fences_removes_trailing_eos_tokens() -> None:
    from docextract_eu.eval.metrics import strip_markdown_fences

    assert strip_markdown_fences('{"ok": true}</s>') == '{"ok": true}'
    assert strip_markdown_fences('```json\n{"ok": true}\n```<|im_end|>') == '{"ok": true}'
    assert strip_markdown_fences('{"ok": true}<|eot_id|><|endoftext|>') == '{"ok": true}'


def test_is_local_url_detects_lan_and_localhost() -> None:
    from docextract_eu.eval.runners import _is_local_url

    assert _is_local_url("http://192.168.1.150:1234/v1") is True
    assert _is_local_url("http://localhost:1234/v1") is True
    assert _is_local_url("https://openrouter.ai/api/v1") is False


def test_eval_cli_auto_increments_eval_run_dirs_and_reuses_cache(
    tmp_path: Path, monkeypatch
) -> None:
    from docextract_eu.cli import _next_eval_run_dir

    runs_root = tmp_path / "runs"
    assert _next_eval_run_dir(runs_root) == runs_root / "eval"

    # A cache-only runs/eval directory should still be used for the first run.
    (runs_root / "eval" / "cache").mkdir(parents=True)
    assert _next_eval_run_dir(runs_root) == runs_root / "eval"

    items = [_item("i-0"), _item("i-1")]
    bench_path = tmp_path / "bench.jsonl"
    save_benchmark_items(items, bench_path)

    cfg_path = tmp_path / "models.yaml"
    cfg_path.write_text(
        "models:\n"
        "  - provider: openai\n"
        "    model_id: fake-model\n",
        encoding="utf-8",
    )

    seen_cache_paths: list[Path] = []

    def fake_run_benchmark(items, spec, cache_path=None, concurrency=1, on_progress=None):
        seen_cache_paths.append(Path(cache_path))
        return [
            PredictionRecord(
                item_id=item.item_id,
                model_name=spec.name,
                raw_output=item.gold.model_dump_json(),
                latency_s=0.1,
                input_tokens=10,
                output_tokens=10,
                cost_usd=0.0,
            )
            for item in items
        ]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("docextract_eu.eval.runners.run_benchmark", fake_run_benchmark)
    runner = CliRunner()

    for expected_dir in ("eval", "eval2", "eval3"):
        res = runner.invoke(
            app,
            [
                "eval",
                str(bench_path),
                "--config",
                str(cfg_path),
                "--no-plots",
            ],
        )
        assert res.exit_code == 0, res.output
        assert (runs_root / expected_dir / "metrics" / "fake-model.json").is_file()
        assert (runs_root / expected_dir / "report" / "leaderboard.md").is_file()

    assert seen_cache_paths
    assert all(path == Path("runs/eval/cache/fake-model.jsonl") for path in seen_cache_paths)


def test_openai_compat_forwards_enable_thinking_and_updates_cache_key() -> None:
    from docextract_eu.eval.runners import cache_key, run_openai_compat

    item = _item("think-1")
    seen_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    spec_or = ModelSpec(
        name="or-model",
        provider="openai_compat",
        model_id="deepseek/deepseek-v4.1-flash-1214",
        base_url="https://openrouter.ai/api/v1",
        enable_thinking=False,
    )
    spec_local = ModelSpec(
        name="local-model",
        provider="openai_compat",
        model_id="local-qwen",
        base_url="http://localhost:1234/v1",
        enable_thinking=False,
    )
    spec_default = spec_or.model_copy(update={"enable_thinking": None})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        run_openai_compat(item, spec_or, client=client, api_key="k")
        run_openai_compat(item, spec_local, client=client, api_key="k")

    assert seen_payloads[0]["reasoning"] == {"enabled": False}
    assert "chat_template_kwargs" not in seen_payloads[0]
    assert seen_payloads[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning" not in seen_payloads[1]
    assert cache_key(spec_or, item) != cache_key(spec_default, item)


def test_openai_compat_pins_openrouter_provider_and_updates_cache_key() -> None:
    from docextract_eu.eval.runners import cache_key, run_openai_compat

    item = _item("or-prov-1")
    seen_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    spec_pinned = ModelSpec(
        name="or-ds",
        provider="openai_compat",
        model_id="deepseek/deepseek-v4.1-flash-1214",
        base_url="https://openrouter.ai/api/v1",
        openrouter_provider="deepseek",
    )
    spec_unpinned = spec_pinned.model_copy(update={"openrouter_provider": None})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        run_openai_compat(item, spec_pinned, client=client, api_key="k")
        run_openai_compat(item, spec_unpinned, client=client, api_key="k")

    assert seen_payloads[0]["provider"] == {"order": ["deepseek"], "allow_fallbacks": False}
    assert "provider" not in seen_payloads[1]
    assert cache_key(spec_pinned, item) != cache_key(spec_unpinned, item)


def test_run_benchmark_respects_spec_concurrency_for_local_url(tmp_path: Path) -> None:
    import threading

    items = [_item(f"loc-{idx}") for idx in range(2)]
    barrier = threading.Barrier(2, timeout=2.0)

    def handler(request: httpx.Request) -> httpx.Response:
        barrier.wait()
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    spec = ModelSpec(
        name="local-vllm",
        provider="openai_compat",
        model_id="m",
        base_url="http://127.0.0.1:8000/v1",
        concurrency=2,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        records = run_benchmark(
            items,
            spec,
            cache_path=tmp_path / "cache.jsonl",
            client=client,
            concurrency=1,
        )
    assert len(records) == 2
    assert all(r.error is None for r in records)


def test_eval_cli_runs_multiple_models_concurrently(tmp_path: Path, monkeypatch) -> None:
    import threading
    import time

    items = [_item("m-0"), _item("m-1")]
    bench_path = tmp_path / "bench.jsonl"
    save_benchmark_items(items, bench_path)

    cfg_path = tmp_path / "models.yaml"
    cfg_path.write_text(
        "models:\n"
        "  - provider: openai\n"
        "    model_id: model-a\n"
        "    label: Model A\n"
        "  - provider: local_server\n"
        "    model_id: model-b\n"
        "    label: Model B\n",
        encoding="utf-8",
    )

    barrier = threading.Barrier(2, timeout=2.0)

    def fake_run_benchmark(items, spec, cache_path=None, concurrency=1, on_progress=None):
        barrier.wait()
        time.sleep(0.01)
        return [
            PredictionRecord(
                item_id=item.item_id,
                model_name=spec.name,
                raw_output=item.gold.model_dump_json(),
                latency_s=0.1,
                input_tokens=10,
                output_tokens=10,
                cost_usd=0.0,
            )
            for item in items
        ]

    monkeypatch.setattr("docextract_eu.eval.runners.run_benchmark", fake_run_benchmark)
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "eval",
            str(bench_path),
            "--config",
            str(cfg_path),
            "--output-dir",
            str(tmp_path / "metrics"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--no-plots",
        ],
    )
    assert res.exit_code == 0, res.output
    leaderboard = (tmp_path / "report" / "leaderboard.md").read_text(encoding="utf-8")
    assert "Model A" in leaderboard
    assert "Model B" in leaderboard
