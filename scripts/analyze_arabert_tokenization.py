"""Measure AraBERTv02-Twitter tokenizer length, truncation, and [UNK] coverage on ASTD train & val only."""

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

from src.sentiment.arabert_preprocessing import normalize_for_arabert_twitter


def _measure_split(
    texts: List[str],
    tokenizer: Any,
    preprocess: bool,
    candidate_max_lengths: List[int],
) -> Dict[str, Any]:
    proc_texts = [normalize_for_arabert_twitter(t) for t in texts] if preprocess else list(texts)
    encoded = tokenizer(
        proc_texts,
        add_special_tokens=True,
        truncation=False,
        padding=False,
    )
    input_ids_list: List[List[int]] = encoded["input_ids"]
    lengths = np.array([len(ids) for ids in input_ids_list], dtype=np.int32)
    unk_id = int(tokenizer.unk_token_id)

    total_tokens = int(lengths.sum())
    unk_counts = np.array([sum(1 for tid in ids if tid == unk_id) for ids in input_ids_list], dtype=np.int32)
    total_unks = int(unk_counts.sum())
    rows_with_unk = int((unk_counts > 0).sum())

    truncation_rates = {
        str(ml): {
            "truncated_samples": int((lengths > ml).sum()),
            "truncated_pct": round(100.0 * float((lengths > ml).mean()), 4),
        }
        for ml in candidate_max_lengths
    }

    return {
        "num_samples": len(texts),
        "total_tokens": total_tokens,
        "unk_token_count": total_unks,
        "unk_token_pct": round(100.0 * total_unks / max(total_tokens, 1), 4),
        "samples_with_any_unk": rows_with_unk,
        "samples_with_any_unk_pct": round(100.0 * rows_with_unk / max(len(texts), 1), 4),
        "token_length_stats": {
            "min": int(lengths.min()),
            "p50": float(np.percentile(lengths, 50)),
            "mean": round(float(lengths.mean()), 2),
            "p90": float(np.percentile(lengths, 90)),
            "p95": float(np.percentile(lengths, 95)),
            "p99": float(np.percentile(lengths, 99)),
            "max": int(lengths.max()),
        },
        "truncation_by_max_length": truncation_rates,
        "_lengths": lengths.tolist(),
    }


def main() -> int:
    cfg = json.loads((PROJECT_ROOT / "configs" / "sentiment_transformer.json").read_text(encoding="utf-8"))
    tok_dir = PROJECT_ROOT / cfg["base_model"]["local_dir"]
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True, use_fast=True)

    # Strictly train and validation splits only (locked test.csv is never read)
    train_df = pd.read_csv(PROJECT_ROOT / cfg["data"]["train_split"], keep_default_na=False)
    val_df = pd.read_csv(PROJECT_ROOT / cfg["data"]["validation_split"], keep_default_na=False)

    train_texts = train_df[cfg["data"]["text_column"]].tolist()
    val_texts = val_df[cfg["data"]["text_column"]].tolist()

    candidate_max_lengths = [64, 96, 128, 160]
    raw_train = _measure_split(train_texts, tokenizer, preprocess=False, candidate_max_lengths=candidate_max_lengths)
    prep_train = _measure_split(train_texts, tokenizer, preprocess=True, candidate_max_lengths=candidate_max_lengths)
    raw_val = _measure_split(val_texts, tokenizer, preprocess=False, candidate_max_lengths=candidate_max_lengths)
    prep_val = _measure_split(val_texts, tokenizer, preprocess=True, candidate_max_lengths=candidate_max_lengths)

    # Spot-check emoji and code-switching edge cases
    edge_probes = [
        "النهاردة يوم جميل 😊",
        "تسلم إيديكم بجد ❤️👏",
        "النت فصل تاني 😡💔",
        "زوروا https://masr.eg أو ابعتوا @support على test@mnu.edu.eg",
        "الـ camera بتاعة الموبايل حلوة أوي بس الـ battery life ضعيفة",
        "الخدمة تحفةةةة أوي!! #مصر_الحلوة",
    ]
    edge_results = []
    for txt in edge_probes:
        raw_toks = tokenizer.tokenize(txt)
        clean_txt = normalize_for_arabert_twitter(txt)
        clean_toks = tokenizer.tokenize(clean_txt)
        edge_results.append(
            {
                "input": txt,
                "preprocessed": clean_txt,
                "raw_tokens": raw_toks,
                "raw_unk_count": sum(1 for t in raw_toks if t == tokenizer.unk_token),
                "preprocessed_tokens": clean_toks,
                "preprocessed_unk_count": sum(1 for t in clean_toks if t == tokenizer.unk_token),
            }
        )

    # Plot length distributions
    reports_dir = PROJECT_ROOT / cfg["artifacts"]["reports_dir"]
    results_dir = PROJECT_ROOT / cfg["artifacts"]["results_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.histplot(prep_train["_lengths"], bins=40, stat="density", color="#1f77b4", alpha=0.45, label=f"Train (n={len(train_texts):,})", ax=ax)
    sns.histplot(prep_val["_lengths"], bins=40, stat="density", color="#ff7f0e", alpha=0.55, label=f"Validation (n={len(val_texts):,})", ax=ax)
    ax.axvline(64, color="#d62728", linestyle="--", linewidth=1.5, label="Pretrain max=64")
    ax.axvline(128, color="#2ca02c", linestyle="-.", linewidth=1.5, label="Selected max=128")
    ax.set_title("AraBERTv02-Twitter Tokenized Sequence Lengths (ASTD Train & Validation)")
    ax.set_xlabel("Token Length (including [CLS] / [SEP])")
    ax.set_ylabel("Density")
    ax.legend()
    plt.tight_layout()
    chart_path = reports_dir / "token_length_distribution.png"
    fig.savefig(chart_path, dpi=180)
    plt.close(fig)

    for d in (raw_train, prep_train, raw_val, prep_val):
        d.pop("_lengths", None)

    report = {
        "tokenizer_dir": cfg["base_model"]["local_dir"],
        "vocab_size": tokenizer.vocab_size,
        "do_lower_case": bool(getattr(tokenizer, "do_lower_case", False)),
        "test_split_accessed": False,
        "train": {"raw": raw_train, "preprocessed": prep_train},
        "validation": {"raw": raw_val, "preprocessed": prep_val},
        "edge_probes": edge_results,
        "chart": str(chart_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }
    out_json = results_dir / "tokenization_analysis.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== TOKENIZATION ANALYSIS COMPLETE ===")
    print(f"Train preprocessed: mean={prep_train['token_length_stats']['mean']} p95={prep_train['token_length_stats']['p95']} max={prep_train['token_length_stats']['max']} unk_pct={prep_train['unk_token_pct']}% (raw unk={raw_train['unk_token_pct']}%)")
    print(f"Val   preprocessed: mean={prep_val['token_length_stats']['mean']} p95={prep_val['token_length_stats']['p95']} max={prep_val['token_length_stats']['max']} unk_pct={prep_val['unk_token_pct']}% (raw unk={raw_val['unk_token_pct']}%)")
    print("Truncation @64 :", prep_train["truncation_by_max_length"]["64"], prep_val["truncation_by_max_length"]["64"])
    print("Truncation @128:", prep_train["truncation_by_max_length"]["128"], prep_val["truncation_by_max_length"]["128"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
