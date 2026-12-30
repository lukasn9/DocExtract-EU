# DocExtract-EU

Tools, benchmark utilities, and fine-tuning configs for a family of small open-weight LLMs trained to extract structured fields and concise summaries from English and Dutch EU regulatory documents (GDPR, AI Act, EDPB guidelines, etc.).

## Student Models

| Family | Small | Medium | Licence |
| --- | --- | --- | --- |
| Ministral-3 | `mistralai/Ministral-3-3B-Instruct-2512-BF16` | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | Apache 2.0 |
| Qwen3 | `Qwen/Qwen3-4B` | `Qwen/Qwen3-8B` | Apache 2.0 |

For Dutch inputs (`language: "nl"`), `value`, `executive_bullets`, and `open_questions` are written in Dutch. Verbatim `quote` spans stay in the source language, and `field_name` keys and enums stay in English.

## Output Structure

```json
{
  "document": {
    "title": "EDPB Guidelines ... (example)",
    "doc_type": "edpb_guideline",
    "language": "en",
    "effective_date": null,
    "applicability_status": "draft_or_consultation"
  },
  "fields": [
    {
      "field_name": "dpia_required_trigger",
      "value": "Large-scale systematic monitoring of public areas",
      "obligation_type": "conditional",
      "status": "extracted",
      "evidence": {
        "article": "Art. 35(3)(c)",
        "recital": "Recital 91",
        "quote": "...systematic monitoring of a publicly accessible area on a large scale..."
      },
      "needs_human_review": false
    }
  ],
  "summary": {
    "executive_bullets": [
      "Clarifies DPIA thresholds for public-area monitoring; no standalone effective date is set in this text."
    ],
    "open_questions": [
      "Confirm Member State list of Art. 35(4) operations before updating internal SOPs."
    ]
  }
}
```

## Setup

Requires Python 3.11 or newer.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Optional:
- `[train]`: `torch`, `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `bitsandbytes`
- `[eval]`: `openai`, `anthropic`, `google-genai`, `scikit-learn`, `scipy`, `matplotlib`, `pandas`

## Workflow Commands

```bash
docextract ingest data/interim/chunks.jsonl
docextract split data/interim/chunks.jsonl data/splits/ --seed 42
docextract distil data/splits/train.jsonl data/interim/distil_train.jsonl data/cache.jsonl --dry-run
docextract format-sft data/interim/distil_train.jsonl data/processed/sft --split-name train
docextract benchmark summary benchmark/items.jsonl
docextract benchmark review benchmark/items.jsonl --reviewer "your-name"
docextract train configs/train/ministral3_3b.yaml --dry-run
docextract report runs/metrics/ runs/report/
```

## Training

Configs live under `configs/train/`:
- `ministral3_3b.yaml`, `ministral3_8b.yaml`, `qwen3_4b.yaml`, `qwen3_8b.yaml`: BF16 LoRA for Colab A100/L4/G4.
- `qlora_t4.yaml`: 4-bit NF4 QLoRA profile for Colab T4, Kaggle GPUs, or 16GB local GPUs.

For Colab or Kaggle runs, use `notebooks/training.ipynb`.

Evaluation baselines (base vs LoRA, `guided_json` ablation, larger open-weight models, and small commercial APIs) are defined in `configs/eval/baselines.yaml`.

## Licence

MIT
