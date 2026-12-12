"""Prepare, clean, audit, and freeze leakage-safe train/validation/locked-test splits for MASSIVE ar-SA."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Set

import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.intent.preprocessing import (
    extract_intent_text_diagnostics,
    make_intent_dedup_keys,
    normalize_for_intent_arabert,
    normalize_for_intent_classical,
)
from src.intent.progress import update_phase05_progress
from src.intent.taxonomy import (
    ID_TO_INTENT,
    ID_TO_SCENARIO,
    INTENT_METADATA,
    MASSIVE_INTENTS,
    MASSIVE_SCENARIOS,
)

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "intent" / "massive_ar_sa"
PROC_DIR = PROJECT_ROOT / "data" / "processed" / "intent"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits" / "intent"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _enrich_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []
    for row in raw_df.itertuples(index=False):
        intent_id = int(row.intent)
        scenario_id = int(row.scenario)
        intent_name = ID_TO_INTENT[intent_id]
        scenario_name = ID_TO_SCENARIO[scenario_id]
        spec = INTENT_METADATA[intent_name]
        if spec.scenario != scenario_name or spec.scenario_id != scenario_id:
            raise ValueError(
                f"Scenario mismatch for intent={intent_name}: expected {spec.scenario}, got {scenario_name}"
            )
        utt = str(row.utt)
        keys = make_intent_dedup_keys(utt)
        diag = extract_intent_text_diagnostics(utt)
        records.append(
            {
                "id": str(row.id),
                "locale": str(row.locale),
                "partition": str(row.partition),
                "intent_id": intent_id,
                "intent": intent_name,
                "intent_english": spec.intent_english,
                "intent_arabic": spec.intent_arabic,
                "scenario_id": scenario_id,
                "scenario": scenario_name,
                "original_text": utt,
                "classical_text": normalize_for_intent_classical(utt),
                "arabert_text": normalize_for_intent_arabert(utt),
                "exact_norm_key": keys["exact_norm_key"],
                "intent_norm_key": keys["intent_norm_key"],
                "worker_id": str(row.worker_id),
                **diag,
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_parquet(RAW_DIR / "train.parquet")
    val_raw = pd.read_parquet(RAW_DIR / "validation.parquet")

    # Lock test.parquet cleanly via metadata + SHA256 copy only (never open test rows)
    raw_test_path = RAW_DIR / "test.parquet"
    locked_test_path = SPLITS_DIR / "test.parquet"
    shutil.copy2(raw_test_path, locked_test_path)
    test_meta = pq.read_metadata(locked_test_path)
    test_sha = _sha256_file(locked_test_path)
    assert test_sha == _sha256_file(raw_test_path)

    train_df = _enrich_dataframe(train_raw)
    val_df = _enrich_dataframe(val_raw)

    # Encoding/missing/empty integrity checks
    for name, df in (("train", train_df), ("validation", val_df)):
        if df["original_text"].isna().any():
            raise ValueError(f"Found missing utterances in {name}")
        if (df["original_text"].str.strip() == "").any():
            raise ValueError(f"Found empty utterances in {name}")
        if (df["arabert_text"].str.strip() == "").any():
            raise ValueError(f"Found empty preprocessed utterances in {name}")

    # Internal duplicate & label-conflict checks prior to train->val removal
    train_exact_dups = int(len(train_df) - train_df["exact_norm_key"].nunique())
    train_norm_dups = int(len(train_df) - train_df["intent_norm_key"].nunique())
    val_exact_dups = int(len(val_df) - val_df["exact_norm_key"].nunique())
    val_norm_dups = int(len(val_df) - val_df["intent_norm_key"].nunique())

    train_label_sets = train_df.groupby("intent_norm_key")["intent"].nunique()
    train_conflict_keys = set(train_label_sets[train_label_sets > 1].index)
    val_label_sets = val_df.groupby("intent_norm_key")["intent"].nunique()
    val_conflict_keys = set(val_label_sets[val_label_sets > 1].index)

    # Detect and remove training examples overlapping frozen official validation on normalized keys
    val_exact_keys: Set[str] = set(val_df["exact_norm_key"])
    val_intent_keys: Set[str] = set(val_df["intent_norm_key"])
    overlap_mask = train_df["exact_norm_key"].isin(val_exact_keys) | train_df["intent_norm_key"].isin(val_intent_keys)

    removed_overlap_df = train_df[overlap_mask].copy()
    removed_overlap_df["removal_reason"] = [
        "exact_and_norm_overlap_with_validation"
        if ex in val_exact_keys
        else "normalized_overlap_with_validation"
        for ex in removed_overlap_df["exact_norm_key"]
    ]
    clean_train_df = train_df[~overlap_mask].copy().reset_index(drop=True)

    # Deterministic dedup_group_id for group-aware CV inside cleaned train split
    unique_keys = sorted(clean_train_df["intent_norm_key"].unique().tolist())
    key_to_gid = {k: f"grp_{idx:05d}" for idx, k in enumerate(unique_keys)}
    clean_train_df["dedup_group_id"] = clean_train_df["intent_norm_key"].map(key_to_gid)

    # Zero cross-split leakage verification checks
    rem_exact_overlap = len(set(clean_train_df["exact_norm_key"]) & set(val_df["exact_norm_key"]))
    rem_norm_overlap = len(set(clean_train_df["intent_norm_key"]) & set(val_df["intent_norm_key"]))
    rem_id_overlap = len(set(clean_train_df["id"]) & set(val_df["id"]))
    assert rem_exact_overlap == 0 and rem_norm_overlap == 0 and rem_id_overlap == 0

    train_unique_intents = sorted(clean_train_df["intent_id"].unique().tolist())
    val_unique_intents = sorted(val_df["intent_id"].unique().tolist())
    missing_in_val = [ID_TO_INTENT[i] for i in range(60) if i not in val_unique_intents]
    if len(train_unique_intents) != 60:
        raise RuntimeError(f"Expected all 60 intents in cleaned train split, got {len(train_unique_intents)}")

    # Save processed artifacts
    clean_train_df.to_csv(PROC_DIR / "train_processed.csv", index=False, encoding="utf-8")
    val_df.to_csv(PROC_DIR / "validation_processed.csv", index=False, encoding="utf-8")
    removed_overlap_df[
        ["id", "intent_id", "intent", "scenario", "original_text", "intent_norm_key", "removal_reason"]
    ].to_csv(PROC_DIR / "removed_train_leakage_rows.csv", index=False, encoding="utf-8")

    train_split_path = SPLITS_DIR / "train.csv"
    val_split_path = SPLITS_DIR / "validation.csv"
    clean_train_df.to_csv(train_split_path, index=False, encoding="utf-8")
    val_df.to_csv(val_split_path, index=False, encoding="utf-8")

    # Export canonical label mapping
    label_mapping = {
        "num_intents": len(MASSIVE_INTENTS),
        "num_scenarios": len(MASSIVE_SCENARIOS),
        "id2intent": {str(i): name for i, name in enumerate(MASSIVE_INTENTS)},
        "intent2id": {name: i for i, name in enumerate(MASSIVE_INTENTS)},
        "id2scenario": {str(i): name for i, name in enumerate(MASSIVE_SCENARIOS)},
        "intents": {
            spec.intent: {
                "intent_id": spec.intent_id,
                "scenario_id": spec.scenario_id,
                "scenario": spec.scenario,
                "intent_english": spec.intent_english,
                "intent_arabic": spec.intent_arabic,
            }
            for spec in INTENT_METADATA.values()
        },
    }
    (PROC_DIR / "label_mapping.json").write_text(json.dumps(label_mapping, indent=2, ensure_ascii=False), encoding="utf-8")

    audit_summary = {
        "raw_counts": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test_locked": int(test_meta.num_rows),
        },
        "cleaned_counts": {
            "train": int(len(clean_train_df)),
            "validation": int(len(val_df)),
            "test_locked": int(test_meta.num_rows),
            "removed_train_validation_overlap_rows": int(len(removed_overlap_df)),
            "removed_unique_norm_texts": int(removed_overlap_df["intent_norm_key"].nunique()),
        },
        "duplicates_and_conflicts_raw": {
            "train_exact_norm_duplicates": train_exact_dups,
            "train_intent_norm_duplicates": train_norm_dups,
            "val_exact_norm_duplicates": val_exact_dups,
            "val_intent_norm_duplicates": val_norm_dups,
            "train_conflicting_norm_texts": len(train_conflict_keys),
            "train_conflicting_rows": int(train_df["intent_norm_key"].isin(train_conflict_keys).sum()),
            "val_conflicting_norm_texts": len(val_conflict_keys),
            "val_conflicting_rows": int(val_df["intent_norm_key"].isin(val_conflict_keys).sum()),
        },
        "leakage_checks_after_cleaning": {
            "train_vs_val_exact_norm_overlap": rem_exact_overlap,
            "train_vs_val_intent_norm_overlap": rem_norm_overlap,
            "train_vs_val_id_overlap": rem_id_overlap,
        },
        "class_coverage": {
            "train_unique_intents": len(train_unique_intents),
            "validation_unique_intents": len(val_unique_intents),
            "intents_absent_from_official_validation": missing_in_val,
        },
        "test_split_accessed_for_content": False,
    }
    (PROC_DIR / "dataset_audit.json").write_text(json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    split_manifest = {
        "dataset_id": "AmazonScience/massive",
        "config": "ar-SA",
        "official_split_preservation_note": (
            "Official validation split (2,033 rows) and locked test split (2,974 rows) preserved intact; "
            f"{len(removed_overlap_df)} training utterances overlapping validation on normalized keys were removed from train.csv to guarantee zero train->validation leakage."
        ),
        "test_split_locked": True,
        "test_rows_inspected": False,
        "files": {
            "train_csv": {
                "path": "data/splits/intent/train.csv",
                "num_rows": int(len(clean_train_df)),
                "sha256": _sha256_file(train_split_path),
            },
            "validation_csv": {
                "path": "data/splits/intent/validation.csv",
                "num_rows": int(len(val_df)),
                "sha256": _sha256_file(val_split_path),
            },
            "locked_test_parquet": {
                "path": "data/splits/intent/test.parquet",
                "num_rows": int(test_meta.num_rows),
                "sha256": test_sha,
            },
        },
    }
    (SPLITS_DIR / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("DATASET AUDIT COMPLETE:", json.dumps(audit_summary, indent=2, ensure_ascii=False))

    update_phase05_progress(
        completed_tasks=[
            "Environment check and pyarrow installation",
            "Acquired pinned AmazonScience/massive (ar-SA) raw Parquet & license files",
            f"Dataset engineering complete: {len(clean_train_df)} train (removed {len(removed_overlap_df)} val-overlapping rows), {len(val_df)} validation, {int(test_meta.num_rows)} test (locked), 0 train-val leakage",
        ],
        current_stage="Exploratory Data Analysis (EDA)",
        remaining_tasks=[
            "Run EDA scripts and generate charts/summaries",
            "Classical ML intent baselines",
            "GPU feasibility & AraBERT intent training",
            "Model comparison, dev benchmark & unknown-intent handling",
            "Module integration, combined 3-model resource benchmark, tests & docs",
        ],
        recovery_command=r". .\scripts\activate_env.ps1; python scripts\eda_massive_intent.py",
        notes=f"Official validation missing 1 class ({missing_in_val[0]}); train preserves all 60 classes.",
    )


if __name__ == "__main__":
    main()
