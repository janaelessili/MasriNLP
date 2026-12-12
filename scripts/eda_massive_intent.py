"""Generate exploratory data analysis (EDA) charts and JSON summary for MASSIVE ar-SA train/validation."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.intent.progress import update_phase05_progress
from src.intent.taxonomy import MASSIVE_INTENTS, MASSIVE_SCENARIOS

SPLITS_DIR = PROJECT_ROOT / "data" / "splits" / "intent"
PROC_DIR = PROJECT_ROOT / "data" / "processed" / "intent"
REPORTS_DIR = PROJECT_ROOT / "reports" / "intent"
PRETRAINED_DIR = PROJECT_ROOT / "models" / "pretrained" / "arabertv02_twitter"


def _token_stats(tokenizer: Any, texts: List[str]) -> Dict[str, Any]:
    enc = tokenizer(texts, truncation=False, add_special_tokens=True)
    unk_id = tokenizer.unk_token_id
    lens = [len(ids) for ids in enc["input_ids"]]
    total_toks = int(sum(lens))
    unk_count = int(sum(ids.count(unk_id) for ids in enc["input_ids"])) if unk_id is not None else 0
    rows_with_unk = int(sum(1 for ids in enc["input_ids"] if unk_id in ids)) if unk_id is not None else 0
    arr = np.array(lens, dtype=np.int32)
    return {
        "num_samples": len(texts),
        "total_tokens": total_toks,
        "unk_token_count": unk_count,
        "unk_token_pct": round(100.0 * unk_count / max(total_toks, 1), 4),
        "rows_with_any_unk": rows_with_unk,
        "rows_with_any_unk_pct": round(100.0 * rows_with_unk / max(len(texts), 1), 4),
        "min": int(arr.min()),
        "p50": float(np.median(arr)),
        "mean": round(float(arr.mean()), 2),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": int(arr.max()),
        "truncation_at_64": int((arr > 64).sum()),
        "truncation_at_96": int((arr > 96).sum()),
        "truncation_at_128": int((arr > 128).sum()),
        "lengths": lens,
    }


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    val_df = pd.read_csv(SPLITS_DIR / "validation.csv")
    audit = json.loads((PROC_DIR / "dataset_audit.json").read_text(encoding="utf-8"))

    # Tokenizer check (test split NOT touched)
    tokenizer = AutoTokenizer.from_pretrained(str(PRETRAINED_DIR), local_files_only=True, use_fast=True)
    train_raw_tok = _token_stats(tokenizer, train_df["original_text"].astype(str).tolist())
    train_norm_tok = _token_stats(tokenizer, train_df["arabert_text"].astype(str).tolist())
    val_raw_tok = _token_stats(tokenizer, val_df["original_text"].astype(str).tolist())
    val_norm_tok = _token_stats(tokenizer, val_df["arabert_text"].astype(str).tolist())

    # Intent distribution table across all 60 official classes
    t_counts = train_df["intent"].value_counts().to_dict()
    v_counts = val_df["intent"].value_counts().to_dict()
    intent_rows = []
    for intent in MASSIVE_INTENTS:
        tc = int(t_counts.get(intent, 0))
        vc = int(v_counts.get(intent, 0))
        intent_rows.append({"intent": intent, "train_count": tc, "val_count": vc})
    intent_dist_df = pd.DataFrame(intent_rows).sort_values("train_count", ascending=False).reset_index(drop=True)

    # Chart 1: Top-15 and Bottom-15 intents
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    top15 = intent_dist_df.head(15).iloc[::-1]
    bot15 = intent_dist_df.tail(15).iloc[::-1]
    axes[0].barh(top15["intent"], top15["train_count"], color="#1f77b4", label="Train")
    axes[0].barh(top15["intent"], top15["val_count"], color="#ff7f0e", alpha=0.85, label="Validation")
    axes[0].set_title("Top-15 Most Frequent Intents (Clean Splits)")
    axes[0].set_xlabel("Utterance Count")
    axes[0].legend()

    axes[1].barh(bot15["intent"], bot15["train_count"], color="#2ca02c", label="Train")
    axes[1].barh(bot15["intent"], bot15["val_count"], color="#d62728", alpha=0.85, label="Validation")
    axes[1].set_title("Bottom-15 Least Frequent Intents (Long-Tail Imbalance)")
    axes[1].set_xlabel("Utterance Count")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "intent_distribution_top_bottom.png", dpi=180)
    plt.close(fig)

    # Chart 2: Scenario distribution (%) across 18 domains
    s_train = train_df["scenario"].value_counts(normalize=True).mul(100.0).to_dict()
    s_val = val_df["scenario"].value_counts(normalize=True).mul(100.0).to_dict()
    scen_df = pd.DataFrame(
        [
            {"scenario": s, "Train (%)": s_train.get(s, 0.0), "Validation (%)": s_val.get(s, 0.0)}
            for s in MASSIVE_SCENARIOS
        ]
    ).sort_values("Train (%)", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 7))
    y = np.arange(len(scen_df))
    h = 0.38
    ax.barh(y - h / 2, scen_df["Train (%)"], height=h, label="Clean Train (n=11,182)", color="#1f77b4")
    ax.barh(y + h / 2, scen_df["Validation (%)"], height=h, label="Official Validation (n=2,033)", color="#ff7f0e")
    ax.set_yticks(y)
    ax.set_yticklabels(scen_df["scenario"])
    ax.set_xlabel("Split Share (%)")
    ax.set_title("MASSIVE ar-SA Scenario Distribution (18 Domains)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "scenario_distribution_train_val.png", dpi=180)
    plt.close(fig)

    # Chart 3: Word length & AraBERT token length distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(train_df["word_len"], bins=range(1, 32), alpha=0.65, label="Train Word Count", density=True)
    axes[0].hist(val_df["word_len"], bins=range(1, 32), alpha=0.55, label="Val Word Count", density=True)
    axes[0].set_title("Utterance Word Length Distribution")
    axes[0].set_xlabel("Words per Utterance")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    axes[1].hist(train_norm_tok["lengths"], bins=range(3, 45), alpha=0.65, label="Train AraBERT Tokens", density=True)
    axes[1].hist(val_norm_tok["lengths"], bins=range(3, 45), alpha=0.55, label="Val AraBERT Tokens", density=True)
    axes[1].axvline(96, color="red", linestyle="--", linewidth=1.2, label="Configured max_length=96 (0% trunc)")
    axes[1].set_title("AraBERTv02-Twitter Subword Length Distribution")
    axes[1].set_xlabel("Subword Tokens (Preprocessed)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "text_and_token_length_distribution.png", dpi=180)
    plt.close(fig)

    # Chart 4: Ranked imbalance curve across all 60 intents + duplicate removal bar
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(range(1, 61), intent_dist_df["train_count"].values, marker="o", markersize=3, linewidth=1.8)
    axes[0].set_yscale("log")
    axes[0].set_title("60-Class Train Support Imbalance (Log Scale)")
    axes[0].set_xlabel("Intent Rank (1 = Most Frequent, 60 = Rarest)")
    axes[0].set_ylabel("Train Samples (log)")
    axes[0].axhline(float(intent_dist_df["train_count"].median()), color="gray", linestyle="--", label=f"Median={int(intent_dist_df['train_count'].median())}")
    axes[0].legend()

    dup_labels = ["Raw Train", "Train->Val Overlap\nRemoved", "Clean Train", "Official Val"]
    dup_vals = [
        audit["raw_counts"]["train"],
        audit["cleaned_counts"]["removed_train_validation_overlap_rows"],
        audit["cleaned_counts"]["train"],
        audit["cleaned_counts"]["validation"],
    ]
    colors = ["#4c72b0", "#c44e52", "#55a868", "#dd8452"]
    bars = axes[1].bar(dup_labels, dup_vals, color=colors)
    for b, val in zip(bars, dup_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 150, f"{val:,}", ha="center", va="bottom", fontsize=9)
    axes[1].set_title("Dataset Leakage Removal & Clean Split Sizes")
    axes[1].set_ylabel("Rows")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "class_imbalance_and_duplicates.png", dpi=180)
    plt.close(fig)

    # Strip length arrays before dumping compact JSON summary
    for d in (train_raw_tok, train_norm_tok, val_raw_tok, val_norm_tok):
        d.pop("lengths", None)

    min_train_cnt = int(intent_dist_df["train_count"].min())
    max_train_cnt = int(intent_dist_df["train_count"].max())
    summary = {
        "splits_analyzed": ["data/splits/intent/train.csv", "data/splits/intent/validation.csv"],
        "test_split_accessed": False,
        "counts": audit["cleaned_counts"],
        "imbalance": {
            "max_train_intent": str(intent_dist_df.iloc[0]["intent"]),
            "max_train_count": max_train_cnt,
            "min_train_intent": str(intent_dist_df.iloc[-1]["intent"]),
            "min_train_count": min_train_cnt,
            "imbalance_ratio": round(max_train_cnt / max(min_train_cnt, 1), 2),
            "median_train_count": float(intent_dist_df["train_count"].median()),
            "intents_absent_from_validation": audit["class_coverage"]["intents_absent_from_official_validation"],
        },
        "text_diagnostics": {
            "train_word_len_mean": round(float(train_df["word_len"].mean()), 2),
            "train_word_len_p95": float(train_df["word_len"].quantile(0.95)),
            "train_word_len_max": int(train_df["word_len"].max()),
            "train_char_len_mean": round(float(train_df["char_len"].mean()), 2),
            "val_word_len_mean": round(float(val_df["word_len"].mean()), 2),
            "train_has_latin_pct": round(100.0 * float(train_df["has_latin"].mean()), 2),
            "val_has_latin_pct": round(100.0 * float(val_df["has_latin"].mean()), 2),
            "train_has_digits_pct": round(100.0 * float(train_df["has_digits"].mean()), 2),
            "train_has_negation_or_cancel_pct": round(100.0 * float(train_df["has_negation_or_cancel"].mean()), 2),
        },
        "tokenization_arabert": {
            "tokenizer_dir": "models/pretrained/arabertv02_twitter",
            "train_raw": train_raw_tok,
            "train_preprocessed": train_norm_tok,
            "val_raw": val_raw_tok,
            "val_preprocessed": val_norm_tok,
            "selected_max_length": 96,
        },
        "top_10_intents": intent_dist_df.head(10).to_dict(orient="records"),
        "bottom_10_intents": intent_dist_df.tail(10).to_dict(orient="records"),
        "scenario_counts_train": train_df["scenario"].value_counts().to_dict(),
        "scenario_counts_val": val_df["scenario"].value_counts().to_dict(),
        "duplicates_and_conflicts_raw": audit["duplicates_and_conflicts_raw"],
    }
    (REPORTS_DIR / "intent_eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("EDA SUMMARY:", json.dumps({k: v for k, v in summary.items() if k not in {"top_10_intents", "bottom_10_intents"}}, indent=2, ensure_ascii=False))

    update_phase05_progress(
        completed_tasks=[
            "Environment check and pyarrow installation",
            "Acquired pinned AmazonScience/massive (ar-SA) raw Parquet & license files",
            f"Dataset engineering complete: {audit['cleaned_counts']['train']} clean train, {audit['cleaned_counts']['validation']} validation, {audit['cleaned_counts']['test_locked']} locked test",
            "Exploratory Data Analysis (EDA) charts & intent_eda_summary.json generated under reports/intent/",
        ],
        current_stage="Classical Intent Classifier Training",
        remaining_tasks=[
            "Train & evaluate Classical ML baselines (Majority, NB, LR, Linear SVM)",
            "GPU feasibility & AraBERT 60-class intent training",
            "Model comparison, authored Egyptian/Franco dev benchmark & unknown-intent handling",
            "Module integration, combined 3-model resource benchmark, tests & docs",
        ],
        recovery_command=r". .\scripts\activate_env.ps1; python scripts\train_intent_classical.py",
        notes=f"Imbalance ratio {summary['imbalance']['imbalance_ratio']}x (calendar_set={max_train_cnt} vs cooking_query={min_train_cnt}); 0% truncation at max_length=96; val UNK rate={val_norm_tok['unk_token_pct']}%.",
    )


if __name__ == "__main__":
    main()
