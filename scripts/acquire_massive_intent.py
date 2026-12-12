"""Acquire, pin, verify, and catalog the official AmazonScience/massive (ar-SA) dataset."""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.intent.progress import update_phase05_progress

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "intent" / "massive_ar_sa"
REPO_ID = "AmazonScience/massive"
MAIN_REVISION = "ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740"
PARQUET_REVISION = "ed58ac423a2f4121720918bf5301577edce4ffd3"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _extract_official_taxonomy(massive_py_path: Path) -> Dict[str, List[str]]:
    src = massive_py_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    scenarios: List[str] = []
    intents: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_SCENARIOS":
                    scenarios = list(ast.literal_eval(node.value))
                elif isinstance(target, ast.Name) and target.id == "_INTENTS":
                    intents = list(ast.literal_eval(node.value))
    if len(scenarios) != 18 or len(intents) != 60:
        raise RuntimeError(
            f"Unexpected taxonomy lengths from massive.py: scenarios={len(scenarios)}, intents={len(intents)}"
        )
    return {"scenarios": scenarios, "intents": intents}


def _copy_hf_file(filename: str, revision: str, dest: Path) -> Dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cached_path = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            repo_type="dataset",
            revision=revision,
        )
    )
    shutil.copy2(cached_path, dest)
    return {
        "filename": filename,
        "local_path": str(dest.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "source_url": f"https://huggingface.co/datasets/{REPO_ID}/resolve/{revision}/{filename}",
        "revision_sha": revision,
        "size_bytes": int(dest.stat().st_size),
        "sha256": _sha256_file(dest),
    }


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    update_phase05_progress(
        completed_tasks=["Environment check and pyarrow installation"],
        current_stage="Dataset Acquisition (AmazonScience/massive ar-SA)",
        remaining_tasks=[
            "Dataset engineering & leakage-safe verification",
            "Exploratory data analysis (EDA)",
            "Classical ML intent baselines",
            "GPU feasibility & AraBERT intent training",
            "Model comparison, dev benchmark & unknown-intent handling",
            "Module integration, combined 3-model resource benchmark, tests & docs",
        ],
        recovery_command=r". .\scripts\activate_env.ps1; python scripts\acquire_massive_intent.py",
        notes="Acquiring pinned AmazonScience/massive ar-SA Parquet artifacts directly without remote code execution.",
    )

    artifacts: List[Dict[str, Any]] = []
    for doc_name in ("LICENSE", "README.md", "massive.py"):
        artifacts.append(_copy_hf_file(doc_name, MAIN_REVISION, RAW_DIR / doc_name))

    split_records: Dict[str, Dict[str, Any]] = {}
    for split_name in ("train", "validation", "test"):
        rel = f"ar-SA/{split_name}/0000.parquet"
        dest = RAW_DIR / f"{split_name}.parquet"
        rec = _copy_hf_file(rel, PARQUET_REVISION, dest)
        # Inspect ONLY Parquet footer metadata + schema (never read test rows!)
        meta = pq.read_metadata(dest)
        schema = pq.read_schema(dest)
        rec["num_rows"] = int(meta.num_rows)
        rec["num_row_groups"] = int(meta.num_row_groups)
        rec["columns"] = [f"{field.name}: {field.type}" for field in schema]
        artifacts.append(rec)
        split_records[split_name] = {
            "num_rows": int(meta.num_rows),
            "sha256": rec["sha256"],
            "size_bytes": rec["size_bytes"],
            "local_path": rec["local_path"],
            "columns": rec["columns"],
        }

    taxonomy = _extract_official_taxonomy(RAW_DIR / "massive.py")
    total_rows = sum(v["num_rows"] for v in split_records.values())

    provenance = {
        "dataset_id": REPO_ID,
        "dataset_config": "ar-SA",
        "source_homepage": "https://github.com/alexa/massive",
        "huggingface_url": f"https://huggingface.co/datasets/{REPO_ID}",
        "main_revision_sha": MAIN_REVISION,
        "parquet_revision_sha": PARQUET_REVISION,
        "download_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "license": "CC-BY-4.0 (Creative Commons Attribution 4.0 International; Copyright Amazon.com Inc. or its affiliates)",
        "required_attribution": [
            "FitzGerald et al. (2022), MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages (arXiv:2204.08582)",
            "Bastianelli et al. (EMNLP 2020), SLURP: A Spoken Language Understanding Resource Package (DOI: 10.18653/v1/2020.emnlp-main.588)",
        ],
        "dialect_and_domain_note": (
            "The AmazonScience/massive ar-SA configuration contains Saudi-localized Modern Standard / Gulf Arabic voice-assistant utterances derived from English SLURP, NOT Egyptian Arabic or Franco-Arabic. Cross-dialect domain shift on Egyptian Arabic and Franco must be evaluated and reported explicitly."
        ),
        "verified_counts": {
            "train": split_records["train"]["num_rows"],
            "validation": split_records["validation"]["num_rows"],
            "test_locked": split_records["test"]["num_rows"],
            "total": total_rows,
            "num_intents": len(taxonomy["intents"]),
            "num_scenarios": len(taxonomy["scenarios"]),
            "published_reference_note": (
                "Published per-split counts (11,514 + 2,033 + 2,974) sum to 16,521; prompt reference total typo '19,521' verified locally as 16,521."
            ),
        },
        "splits": split_records,
        "official_scenarios": {str(i): name for i, name in enumerate(taxonomy["scenarios"])},
        "official_intents": {str(i): name for i, name in enumerate(taxonomy["intents"])},
        "test_rows_inspected": False,
        "files": artifacts,
    }
    (RAW_DIR / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")

    # Quick non-test schema check on train & validation only
    train_tbl = pq.read_table(RAW_DIR / "train.parquet", columns=["id", "locale", "partition", "scenario", "intent"])
    val_tbl = pq.read_table(RAW_DIR / "validation.parquet", columns=["id", "locale", "partition", "scenario", "intent"])
    unique_train_intents = sorted(set(train_tbl["intent"].to_pylist()))
    unique_val_intents = sorted(set(val_tbl["intent"].to_pylist()))
    print("VERIFIED COUNTS:", json.dumps(provenance["verified_counts"], indent=2))
    print("TRAIN UNIQUE INTENTS:", len(unique_train_intents), "| VAL UNIQUE INTENTS:", len(unique_val_intents))

    update_phase05_progress(
        completed_tasks=[
            "Environment check and pyarrow installation",
            "Acquired pinned AmazonScience/massive (ar-SA) raw Parquet & license files into data/raw/intent/massive_ar_sa/",
        ],
        current_stage="Dataset Engineering & Leakage Verification",
        remaining_tasks=[
            "Run dataset engineering, deduplication, leakage audit & split freeze",
            "Exploratory data analysis (EDA)",
            "Classical ML intent baselines",
            "GPU feasibility & AraBERT intent training",
            "Model comparison, dev benchmark & unknown-intent handling",
            "Module integration, combined 3-model resource benchmark, tests & docs",
        ],
        recovery_command=r". .\scripts\activate_env.ps1; python scripts\prepare_massive_intent.py",
        notes=f"MASSIVE ar-SA raw acquisition complete: train={split_records['train']['num_rows']}, val={split_records['validation']['num_rows']}, test(locked)={split_records['test']['num_rows']}, total={total_rows}, 60 intents, 18 scenarios.",
    )


if __name__ == "__main__":
    main()
