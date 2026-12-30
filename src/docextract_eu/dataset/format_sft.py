"""Format validated extraction pairs as chat SFT JSONL datasets."""

from __future__ import annotations

import json
from pathlib import Path

from docextract_eu.prompts import PROMPT_VERSION, build_messages
from docextract_eu.schema import DocumentChunk, ExtractionResult

MODEL_FAMILIES: dict[str, dict[str, object]] = {
    "ministral3_3b": {
        "model_id": "mistralai/Ministral-3-3B-Instruct-2512-BF16",
        "chat_template_kwargs": {},
    },
    "ministral3_8b": {
        "model_id": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "chat_template_kwargs": {},
    },
    "qwen3_4b": {
        "model_id": "Qwen/Qwen3-4B",
        "chat_template_kwargs": {"enable_thinking": False},
    },
    "qwen3_8b": {
        "model_id": "Qwen/Qwen3-8B",
        "chat_template_kwargs": {"enable_thinking": False},
    },
}


def _resolve_chat_template_kwargs(target_family: str) -> dict[str, object]:
    if target_family == "generic":
        return {}
    if target_family not in MODEL_FAMILIES:
        valid = ", ".join(["generic", *MODEL_FAMILIES.keys()])
        raise ValueError(f"Unknown target_family {target_family!r}. Expected one of: {valid}.")
    raw_kwargs = MODEL_FAMILIES[target_family].get("chat_template_kwargs", {})
    if not isinstance(raw_kwargs, dict):
        raise ValueError(f"Invalid chat_template_kwargs for target_family {target_family!r}.")
    return dict(raw_kwargs)


def format_sft_example(
    chunk: DocumentChunk,
    target: ExtractionResult,
    target_family: str = "generic",
    compact_json: bool = True,
) -> dict[str, object]:
    """Build a single chat-formatted SFT record with metadata for a chunk/target pair."""
    chat_template_kwargs = _resolve_chat_template_kwargs(target_family)
    assistant_content = json.dumps(
        target.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":") if compact_json else None,
    )
    messages = [*build_messages(chunk), {"role": "assistant", "content": assistant_content}]
    return {
        "messages": messages,
        "chunk_id": chunk.chunk_id,
        "doc_family_id": chunk.doc_family_id,
        "language": chunk.language,
        "doc_type": chunk.doc_type,
        "prompt_version": PROMPT_VERSION,
        "target_family": target_family,
        "chat_template_kwargs": chat_template_kwargs,
    }


def write_sft_jsonl(
    pairs: list[tuple[DocumentChunk, ExtractionResult]],
    output_path: Path,
    target_family: str = "generic",
    compact_json: bool = True,
) -> int:
    """Serialise chunk/target pairs as UTF-8 JSONL and return the number of records written."""
    _resolve_chat_template_kwargs(target_family)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for chunk, target in pairs:
            record = format_sft_example(
                chunk,
                target,
                target_family=target_family,
                compact_json=compact_json,
            )
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count
