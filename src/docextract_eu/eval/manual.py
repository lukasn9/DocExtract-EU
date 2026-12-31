"""Manual chat-UI prompt export and response import helpers for non-API evaluation."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from docextract_eu.eval.runners import ModelSpec, PredictionRecord, append_cache, cache_key
from docextract_eu.prompts import PROMPT_VERSION, build_system_prompt, build_user_prompt
from docextract_eu.schema import BenchmarkItem

_RESPONSE_SUFFIXES = (".json", ".txt", ".md")


def format_chat_prompt(item: BenchmarkItem, include_system: bool = True) -> str:
    """Build a self-contained copy-paste prompt for chat web interfaces."""
    user_text = build_user_prompt(item.chunk)
    if not include_system:
        return user_text
    system_text = build_system_prompt()
    return f"{system_text}\n\n---\n\n{user_text}"


def export_prompts_to_dir(
    items: list[BenchmarkItem],
    output_dir: Path,
    include_system: bool = True,
) -> dict[str, Path]:
    """Write one copy-paste prompt file per benchmark item plus a standalone system prompt."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    system_path = output_dir / "system_prompt.txt"
    system_path.write_text(build_system_prompt() + "\n", encoding="utf-8")
    written["system_prompt"] = system_path

    checklist_lines: list[str] = []
    for item in items:
        item_path = output_dir / f"{item.item_id}.txt"
        item_path.write_text(
            format_chat_prompt(item, include_system=include_system) + "\n",
            encoding="utf-8",
        )
        written[item.item_id] = item_path
        checklist_lines.append(
            f"- [ ] `{item.item_id}.txt` ({item.chunk.language}, {item.difficulty}, "
            f"{item.length_bucket}, {item.chunk.approx_tokens} tok)"
        )

    readme_path = output_dir / "README.md"
    mode_note = (
        "Each item file already includes the system prompt."
        if include_system
        else "Paste `system_prompt.txt` into the chat interface's system prompt box first."
    )
    readme_text = (
        "# Manual Chat Evaluation Prompts\n\n"
        f"{mode_note}\n\n"
        "Save each model reply verbatim into a responses folder as `<item_id>.txt` "
        "or `<item_id>.json`, then score it with:\n\n"
        "```bash\n"
        "docextract import-responses <benchmark.jsonl> <responses_dir> --model-name <name>\n"
        "```\n\n"
        "## Items\n\n"
        + "\n".join(checklist_lines)
        + "\n"
    )
    readme_path.write_text(readme_text, encoding="utf-8")
    written["readme"] = readme_path
    return written


def copy_text_to_clipboard(text: str) -> None:
    """Copy text to the system clipboard using pbcopy, wl-copy, or xclip."""
    for cmd in (["pbcopy"], ["wl-copy"], ["xclip", "-selection", "clipboard"]):
        if shutil.which(cmd[0]) is not None:
            subprocess.run(cmd, input=text, text=True, check=True)
            return
    raise RuntimeError("No clipboard utility found (expected pbcopy, wl-copy, or xclip).")


def load_manual_responses(
    items: list[BenchmarkItem],
    responses_path: Path,
    model_name: str,
) -> list[PredictionRecord]:
    """Load manually saved chat responses from a directory or JSONL file."""
    valid_ids = {item.item_id for item in items}
    raw_by_id: dict[str, str] = {}

    if responses_path.is_dir():
        for item in items:
            for suffix in _RESPONSE_SUFFIXES:
                candidate = responses_path / f"{item.item_id}{suffix}"
                if candidate.is_file():
                    raw_by_id[item.item_id] = candidate.read_text(encoding="utf-8")
                    break
    elif responses_path.is_file():
        for line in responses_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            entry = json.loads(stripped)
            item_id = str(entry.get("item_id", "")).strip()
            if item_id in valid_ids:
                raw_by_id[item_id] = str(entry.get("raw_output", ""))
    else:
        raise FileNotFoundError(f"Responses path not found: {responses_path}")

    records: list[PredictionRecord] = []
    for item in items:
        if item.item_id not in raw_by_id:
            continue
        records.append(
            PredictionRecord(
                item_id=item.item_id,
                model_name=model_name,
                raw_output=raw_by_id[item.item_id],
                latency_s=0.0,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                error=None,
            )
        )
    return records


def save_manual_predictions_to_cache(
    items: list[BenchmarkItem],
    records: list[PredictionRecord],
    model_name: str,
    cache_path: Path,
) -> int:
    """Persist manual predictions in the standard eval cache format for judging and reporting."""
    items_by_id = {item.item_id: item for item in items}
    spec = ModelSpec(name=model_name, provider="openai_compat", model_id=model_name)
    written = 0
    for record in records:
        item = items_by_id.get(record.item_id)
        if item is None:
            continue
        key = cache_key(spec, item, PROMPT_VERSION)
        append_cache(cache_path, key, record)
        written += 1
    return written
