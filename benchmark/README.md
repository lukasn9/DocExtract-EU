# Held-Out Benchmark

This directory stores the versioned, manually verified held-out benchmark artefacts used to evaluate DocExtract-EU extraction models.

## Structure

Each benchmark release consists of two paired files:

1. **Benchmark items (JSONL)**: one `BenchmarkItem` record per line, pairing a `DocumentChunk` with its gold `ExtractionResult`, negative-case flag (`is_negative_case`), optional reviewer notes, and sign-off fields (`verified_by`, `verified_at`).
2. **Benchmark manifest (JSON)**: a `BenchmarkManifest` summarising the release `version`, UTC creation timestamp, total `item_count`, stratified counts (`by_language`, `by_doc_type`), `negative_case_count`, and a compact `entries` list recording provenance (`item_id`, `doc_id`, `doc_family_id`, `doc_type`, `language`, `sha256`) and verification status.

Items are grouped by `doc_family_id` when dataset splits are assigned so bilingual variants (English and Dutch) remain in the same split and cannot leak between training and evaluation.

## Verification

Every candidate benchmark item must pass deterministic verification (`docextract_eu.dataset.verify.verify_extraction`) before a reviewer can sign it off:

- All `field_name` values must belong to the canonical regulatory taxonomy.
- Every evidence `quote` must match the source chunk text at or above the minimum fuzzy match score (default `0.92`).
- Any cited `article` or `recital` reference must be present in the source text using recognised English or Dutch keywords.
- The extracted `document.language` must match the chunk language.

## Manual Review Workflow

Use the review CLI (`docextract_eu.benchmark.review_cli.review_app`) to inspect and approve held-out items:

- **`summary`**: prints Rich tables showing verification progress alongside totals stratified by language and `doc_type`.
- **`review`**: steps through unverified items interactively, displaying the source chunk, gold JSON, and live verification output. Reviewers may approve (`a`), skip (`s`), or quit (`q`). Approval calls `sign_off_item`, which re-runs verification and stamps `verified_by` and a UTC ISO `verified_at` timestamp.

After review completes, rebuild the manifest with `build_manifest` and save both artefacts using `save_benchmark_items` and `save_manifest`.
