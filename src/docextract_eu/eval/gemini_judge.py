"""Blind Gemini-as-a-judge scoring for regulatory extraction predictions."""

from __future__ import annotations

import json
import os
import random
from contextlib import nullcontext
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from docextract_eu.schema import BenchmarkItem

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_JUDGE_MODEL_ID = "gemini-2.5-flash"
DEFAULT_TIMEOUT_S = 120.0

_SCORE_DIMENSIONS = (
    "value_equivalence",
    "summary_faithfulness",
    "summary_completeness",
    "open_questions_usefulness",
)


class JudgeScore(BaseModel):
    """Structured rubric scores produced by the blind Gemini judge."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1)
    anon_label: str = Field(min_length=1)
    value_equivalence: int = Field(ge=1, le=5)
    summary_faithfulness: int = Field(ge=1, le=5)
    summary_completeness: int = Field(ge=1, le=5)
    open_questions_usefulness: int = Field(ge=1, le=5)
    rationale: str = Field(min_length=1)


def _index_to_suffix(index: int) -> str:
    chars: list[str] = []
    current = index
    while True:
        current, remainder = divmod(current, 26)
        chars.append(chr(ord("a") + remainder))
        if current == 0:
            break
        current -= 1
    return "".join(reversed(chars))


def assign_blind_labels(model_names: list[str], seed: int = 42) -> dict[str, str]:
    """Return a deterministic anonymised mapping from model names to blind labels."""
    unique_names = sorted(set(model_names))
    rng = random.Random(seed)
    rng.shuffle(unique_names)
    return {name: f"model_{_index_to_suffix(idx)}" for idx, name in enumerate(unique_names)}


def build_judge_prompt(item: BenchmarkItem, pred_json: str) -> str:
    """Build the blind evaluation rubric prompt comparing prediction JSON against gold."""
    gold_json = item.gold.model_dump_json(indent=2)
    return (
        "You are an impartial evaluator assessing structured EU and Dutch regulatory "
        "document extraction outputs.\n"
        "Compare the candidate prediction JSON against the source regulatory chunk "
        "and the verified gold reference JSON.\n"
        "Do not penalise harmless wording differences when legal meaning is equivalent. "
        "Do penalise fabricated claims, missed mandatory obligations, and unsupported quotes.\n\n"
        "Score each of the following 4 dimensions as an integer from 1 to 5:\n"
        "- value_equivalence (1-5): Semantic agreement of extracted fields, obligation types, "
        "statuses, and values with the gold reference "
        "(1 = wrong or missing, 5 = fully equivalent).\n"
        "- summary_faithfulness (1-5): Factual grounding of executive bullets in the source text "
        "(1 = contains hallucinations or legal errors, 5 = completely faithful and grounded).\n"
        "- summary_completeness (1-5): Coverage of the key rules, exceptions, and obligations from "
        "the source and gold summary (1 = misses core points, 5 = comprehensive coverage).\n"
        "- open_questions_usefulness (1-5): Practical value and accuracy of open questions for "
        "compliance review (1 = irrelevant or misleading, 5 = sharp and actionable; score 5 when "
        "both gold and prediction appropriately leave open questions empty).\n\n"
        "Respond with strict JSON only, containing exactly these keys:\n"
        '{\n'
        '  "value_equivalence": <int 1-5>,\n'
        '  "summary_faithfulness": <int 1-5>,\n'
        '  "summary_completeness": <int 1-5>,\n'
        '  "open_questions_usefulness": <int 1-5>,\n'
        '  "rationale": "<concise justification>"\n'
        '}\n\n'
        f"Source Metadata:\n"
        f"- title: {item.chunk.title}\n"
        f"- doc_type: {item.chunk.doc_type}\n"
        f"- language: {item.chunk.language}\n"
        f"- section_heading: {item.chunk.section_heading}\n\n"
        f"Source Chunk Text:\n{item.chunk.text}\n\n"
        f"Gold Reference JSON:\n{gold_json}\n\n"
        f"Candidate Prediction JSON:\n{pred_json}\n"
    )


def _response_schema() -> dict[str, Any]:
    properties: dict[str, Any] = {
        name: {"type": "INTEGER", "minimum": 1, "maximum": 5}
        for name in _SCORE_DIMENSIONS
    }
    properties["rationale"] = {"type": "STRING"}
    return {
        "type": "OBJECT",
        "properties": properties,
        "required": [*_SCORE_DIMENSIONS, "rationale"],
    }


def _client_context(client: httpx.Client | None) -> nullcontext[httpx.Client] | httpx.Client:
    if client is not None:
        return nullcontext(client)
    return httpx.Client(timeout=DEFAULT_TIMEOUT_S)


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return cleaned


def judge_prediction(
    item: BenchmarkItem,
    pred_json: str,
    anon_label: str,
    model_id: str = DEFAULT_JUDGE_MODEL_ID,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> JudgeScore:
    """Call the Gemini REST API to blindly score a candidate prediction JSON."""
    resolved_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
    url = f"{DEFAULT_GEMINI_BASE_URL}/models/{model_id}:generateContent"
    headers = {"Content-Type": "application/json"}
    params: dict[str, str] = {}
    if resolved_key:
        params["key"] = resolved_key

    payload: dict[str, object] = {
        "systemInstruction": {
            "parts": [
                {
                    "text": (
                        "You are a strict regulatory extraction judge. "
                        "Return only a single valid JSON object matching the requested schema."
                    )
                }
            ]
        },
        "contents": [{"role": "user", "parts": [{"text": build_judge_prompt(item, pred_json)}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": _response_schema(),
        },
    }

    with _client_context(client) as http_client:
        response = http_client.post(url, headers=headers, params=params, json=payload)
        response.raise_for_status()
        data = response.json()

    parts = data["candidates"][0]["content"].get("parts") or []
    raw_text = "".join(part.get("text", "") for part in parts if "text" in part)
    parsed = json.loads(_strip_json_fences(raw_text))
    if not isinstance(parsed, dict):
        raise ValueError("Gemini judge response must be a JSON object")

    return JudgeScore.model_validate(
        {
            "item_id": item.item_id,
            "anon_label": anon_label,
            "value_equivalence": parsed["value_equivalence"],
            "summary_faithfulness": parsed["summary_faithfulness"],
            "summary_completeness": parsed["summary_completeness"],
            "open_questions_usefulness": parsed["open_questions_usefulness"],
            "rationale": parsed["rationale"],
        }
    )
