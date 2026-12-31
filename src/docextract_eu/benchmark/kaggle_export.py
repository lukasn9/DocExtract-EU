"""Export helpers for publishing DocExtract-EU benchmarks and models on Kaggle."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from docextract_eu.benchmark.curate import select_mini_subset
from docextract_eu.benchmark.manifest import (
    build_manifest,
    build_private_hash_commitment,
    load_benchmark_items,
    save_benchmark_items,
    save_manifest,
    save_private_hash_commitment,
)
from docextract_eu.schema import BenchmarkItem


def _write_optional_parquet(items: list[BenchmarkItem], target_path: Path) -> bool:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        return False

    rows = [
        {
            "item_id": item.item_id,
            "split": item.split,
            "difficulty": item.difficulty,
            "length_bucket": item.length_bucket,
            "doc_id": item.chunk.doc_id,
            "doc_family_id": item.chunk.doc_family_id,
            "doc_type": item.chunk.doc_type,
            "language": item.chunk.language,
            "title": item.chunk.title,
            "section_heading": item.chunk.section_heading,
            "approx_tokens": item.chunk.approx_tokens,
            "is_negative_case": item.is_negative_case,
            "text": item.chunk.text,
            "gold_json": item.gold.model_dump_json(),
            "sha256": item.chunk.sha256,
        }
        for item in items
    ]
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, target_path)
    return True


def _write_json(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export_kaggle_bundles(
    public_items_path: Path,
    private_items_path: Path,
    output_root: Path,
    kaggle_username: str,
    version: str = "v1",
) -> dict[str, Path]:
    """Build public dataset, private dataset, and model card bundles for Kaggle upload."""
    username = kaggle_username.strip()
    if not username:
        raise ValueError("kaggle_username must not be empty.")

    public_items = load_benchmark_items(public_items_path)
    private_items = load_benchmark_items(private_items_path)

    public_dir = output_root / "docextract-eu-benchmark-public"
    private_dir = output_root / "docextract-eu-benchmark-private"
    models_dir = output_root / "docextract-eu-models"
    public_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    public_jsonl = public_dir / "public.jsonl"
    shutil.copy2(public_items_path, public_jsonl)
    public_manifest_path = public_dir / "manifest_public.json"
    save_manifest(
        build_manifest(public_items, version=version, split="public"),
        public_manifest_path,
    )
    private_hashes_path = public_dir / "private_hashes.json"
    save_private_hash_commitment(
        build_private_hash_commitment(private_items, version=version),
        private_hashes_path,
    )
    public_meta_path = public_dir / "dataset-metadata.json"
    _write_json(
        {
            "title": f"DocExtract-EU Benchmark ({version}, Public Split)",
            "id": f"{username}/docextract-eu-benchmark",
            "isPrivate": False,
            "licenses": [{"name": "CC0-1.0"}],
            "description": (
                "Public split of the DocExtract-EU benchmark for structured extraction "
                "and summarisation of English and Dutch EU/NL regulatory documents."
            ),
        },
        public_meta_path,
    )
    public_readme_path = public_dir / "README.md"
    public_readme_path.write_text(
        f"# DocExtract-EU Benchmark ({version}, Public Split)\n\n"
        f"{len(public_items)} manually verified regulatory extraction items "
        "in English and Dutch.\n\n"
        "## Files\n\n"
        "- `public_mini10.jsonl`: Stratified 10-item subset for quick checks.\n"
        "- `public.jsonl`: Full public `BenchmarkItem` records.\n"
        "- `manifest_public.json`: Stratified composition counts and provenance.\n"
        "- `private_hashes.json`: Item IDs and SHA-256 hashes of the held-out private split.\n",
        encoding="utf-8",
    )

    artefacts: dict[str, Path] = {
        "public_dir": public_dir,
        "public_jsonl": public_jsonl,
        "public_manifest": public_manifest_path,
        "private_hashes": private_hashes_path,
        "public_metadata": public_meta_path,
        "public_readme": public_readme_path,
    }

    if public_items:
        mini_path = public_dir / "public_mini10.jsonl"
        save_benchmark_items(select_mini_subset(public_items, size=10), mini_path)
        artefacts["public_mini_jsonl"] = mini_path

    public_parquet = public_dir / "public.parquet"
    if _write_optional_parquet(public_items, public_parquet):
        artefacts["public_parquet"] = public_parquet

    private_jsonl = private_dir / "private.jsonl"
    shutil.copy2(private_items_path, private_jsonl)
    private_manifest_path = private_dir / "manifest_private.json"
    save_manifest(
        build_manifest(private_items, version=version, split="private"),
        private_manifest_path,
    )
    private_meta_path = private_dir / "dataset-metadata.json"
    _write_json(
        {
            "title": f"DocExtract-EU Benchmark ({version}, Private Split)",
            "id": f"{username}/docextract-eu-benchmark-private",
            "isPrivate": True,
            "licenses": [{"name": "CC0-1.0"}],
            "description": (
                "Held-out private split of the DocExtract-EU benchmark. "
                "Keep private to prevent benchmark contamination."
            ),
        },
        private_meta_path,
    )
    private_readme_path = private_dir / "README.md"
    private_readme_path.write_text(
        f"# DocExtract-EU Benchmark ({version}, Private Split)\n\n"
        f"{len(private_items)} held-out items kept private for uncontaminated evaluation.\n",
        encoding="utf-8",
    )

    artefacts.update(
        {
            "private_dir": private_dir,
            "private_jsonl": private_jsonl,
            "private_manifest": private_manifest_path,
            "private_metadata": private_meta_path,
            "private_readme": private_readme_path,
        }
    )

    model_meta_path = models_dir / "model-metadata.json"
    _write_json(
        {
            "ownerSlug": username,
            "title": "DocExtract-EU",
            "slug": "docextract-eu",
            "subtitle": "Small open-weight models for EU and Dutch regulatory extraction",
            "isPrivate": False,
            "description": (
                "Fine-tuned Ministral 3 (3B, 8B) and Qwen 3 (4B, 8B) models for structured "
                "JSON extraction and concise summarisation of English and Dutch regulatory texts."
            ),
            "publishTime": "",
            "provenanceSources": "EU Cellar, wetten.overheid.nl, EDPB, Autoriteit Persoonsgegevens",
        },
        model_meta_path,
    )
    model_readme_path = models_dir / "README.md"
    model_readme_path.write_text(
        "# DocExtract-EU Model Family\n\n"
        "Apache 2.0 fine-tuned models for structured extraction from English and Dutch "
        "EU/NL regulatory documents:\n\n"
        "- `DocExtract-EU-M_3B` (Ministral 3 3B)\n"
        "- `DocExtract-EU-M_8B` (Ministral 3 8B)\n"
        "- `DocExtract-EU-Q_4B` (Qwen 3 4B)\n"
        "- `DocExtract-EU-Q_8B` (Qwen 3 8B)\n\n"
        "Add your exported GGUF and LoRA artefacts to this directory before running "
        "`kaggle models instances create`.\n",
        encoding="utf-8",
    )

    artefacts.update(
        {
            "models_dir": models_dir,
            "model_metadata": model_meta_path,
            "model_readme": model_readme_path,
        }
    )
    return artefacts
