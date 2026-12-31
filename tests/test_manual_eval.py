"""Unit tests for 10/50/100 benchmark sizing and manual chat-UI prompt/response tools."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from typer.testing import CliRunner

from docextract_eu.benchmark.curate import freeze_benchmark, select_mini_subset
from docextract_eu.benchmark.manifest import save_benchmark_items
from docextract_eu.cli import app
from docextract_eu.eval.manual import (
    export_prompts_to_dir,
    format_chat_prompt,
    load_manual_responses,
    save_manual_predictions_to_cache,
)
from docextract_eu.eval.runners import load_cache
from docextract_eu.schema import (
    BenchmarkItem,
    DocumentChunk,
    DocumentMetadata,
    ExtractionResult,
    Summary,
)


def _item(
    item_id: str,
    family_id: str,
    lang: str = "en",
    difficulty: str = "medium",
    length_bucket: str = "medium",
    is_negative_case: bool = False,
    split: str = "public",
) -> BenchmarkItem:
    text = f"Article 1 Clause text for {item_id} ({lang})."
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    chunk = DocumentChunk(
        chunk_id=f"c-{item_id}",
        doc_id=f"d-{family_id}",
        doc_family_id=family_id,
        title=f"Title {family_id}",
        doc_type="regulation",
        language=lang,  # type: ignore[arg-type]
        section_heading="Article 1",
        text=text,
        char_count=len(text),
        approx_tokens=600,
        sha256=digest,
    )
    gold = ExtractionResult(
        document=DocumentMetadata(
            title=f"Title {family_id}",
            doc_type="regulation",
            language=lang,  # type: ignore[arg-type]
            effective_date=None,
            applicability_status="in_force",
        ),
        fields=[],
        summary=Summary(executive_bullets=["Summary bullet."]),
    )
    return BenchmarkItem(
        item_id=item_id,
        chunk=chunk,
        gold=gold,
        split=split,  # type: ignore[arg-type]
        difficulty=difficulty,  # type: ignore[arg-type]
        length_bucket=length_bucket,  # type: ignore[arg-type]
        is_negative_case=is_negative_case,
        verified_by="lukasn",
        verified_at="2026-12-31T00:00:00+00:00",
    )


def test_select_mini_subset_balanced_and_includes_negative() -> None:
    items = [
        _item(
            f"pub-{i:03d}",
            f"fam-{i}",
            lang="en" if i % 2 == 0 else "nl",
            difficulty=("easy", "medium", "hard")[i % 3],
            length_bucket=("short", "medium", "long")[i % 3],
            is_negative_case=(i == 11),
        )
        for i in range(1, 21)
    ]
    mini_a = select_mini_subset(items, size=10, seed=42)
    mini_b = select_mini_subset(items, size=10, seed=42)
    assert len(mini_a) == 10
    assert [i.item_id for i in mini_a] == [i.item_id for i in mini_b]
    assert any(i.is_negative_case for i in mini_a)
    en_count = sum(1 for i in mini_a if i.chunk.language == "en")
    assert 4 <= en_count <= 6


def test_freeze_benchmark_writes_mini_and_full_splits(tmp_path: Path) -> None:
    pub_items = [
        _item(f"pub-{i:03d}", f"pub_fam_{i}", lang="en" if i % 2 == 0 else "nl", split="public")
        for i in range(1, 13)
    ]
    priv_items = [
        _item(f"priv-{i:03d}", f"priv_fam_{i}", lang="nl", split="private")
        for i in range(1, 6)
    ]
    written = freeze_benchmark(
        public_items=pub_items,
        private_items=priv_items,
        public_dir=tmp_path / "public",
        private_dir=tmp_path / "private",
        mini_size=10,
    )
    assert written["public_mini_jsonl"].name == "public_mini10.jsonl"
    mini_lines = written["public_mini_jsonl"].read_text(encoding="utf-8").splitlines()
    assert len(mini_lines) == 10
    assert written["full_jsonl"].name == "full_17.jsonl"
    full_lines = written["full_jsonl"].read_text(encoding="utf-8").splitlines()
    assert len(full_lines) == 17


def test_format_and_export_prompts_and_load_manual_responses(tmp_path: Path) -> None:
    items = [_item("pub-001", "fam-1"), _item("pub-002", "fam-2", lang="nl")]
    combined = format_chat_prompt(items[0], include_system=True)
    user_only = format_chat_prompt(items[0], include_system=False)
    assert "---" in combined
    assert len(combined) > len(user_only)

    prompts_dir = tmp_path / "prompts"
    written = export_prompts_to_dir(items, prompts_dir, include_system=True)
    assert written["system_prompt"].is_file()
    assert written["pub-001"].is_file()
    assert written["readme"].is_file()

    resp_dir = tmp_path / "responses"
    resp_dir.mkdir()
    (resp_dir / "pub-001.json").write_text(items[0].gold.model_dump_json(), encoding="utf-8")
    (resp_dir / "pub-002.txt").write_text(items[1].gold.model_dump_json(), encoding="utf-8")
    records_dir = load_manual_responses(items, resp_dir, model_name="claude-web")
    assert len(records_dir) == 2

    resp_jsonl = tmp_path / "responses.jsonl"
    resp_jsonl.write_text(
        json.dumps({"item_id": "pub-001", "raw_output": items[0].gold.model_dump_json()}) + "\n",
        encoding="utf-8",
    )
    records_jsonl = load_manual_responses(items, resp_jsonl, model_name="claude-web")
    assert len(records_jsonl) == 1

    cache_file = tmp_path / "cache.jsonl"
    saved = save_manual_predictions_to_cache(items, records_dir, "claude-web", cache_file)
    assert saved == 2
    assert len(load_cache(cache_file)) == 2


def test_cli_prompt_and_import_responses(tmp_path: Path) -> None:
    items = [_item("pub-001", "fam-1"), _item("pub-002", "fam-2", lang="nl")]
    bench_path = tmp_path / "public.jsonl"
    save_benchmark_items(items, bench_path)

    prompts_dir = tmp_path / "prompts"
    runner = CliRunner()
    res_prompt = runner.invoke(
        app,
        ["prompt", str(bench_path), "--output-dir", str(prompts_dir)],
    )
    assert res_prompt.exit_code == 0
    assert (prompts_dir / "pub-001.txt").is_file()
    assert (prompts_dir / "system_prompt.txt").is_file()

    resp_dir = tmp_path / "replies"
    resp_dir.mkdir()
    (resp_dir / "pub-001.json").write_text(items[0].gold.model_dump_json(), encoding="utf-8")
    (resp_dir / "pub-002.json").write_text(items[1].gold.model_dump_json(), encoding="utf-8")

    metrics_dir = tmp_path / "metrics"
    cache_dir = tmp_path / "cache"
    res_import = runner.invoke(
        app,
        [
            "import-responses",
            str(bench_path),
            str(resp_dir),
            "--model-name",
            "chat-ui-test",
            "--output-dir",
            str(metrics_dir),
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert res_import.exit_code == 0
    assert "matched=2/2" in res_import.output
    assert (metrics_dir / "chat-ui-test.json").is_file()
    assert (cache_dir / "chat-ui-test.jsonl").is_file()
