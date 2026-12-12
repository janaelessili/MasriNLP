"""Generate Exploratory Data Analysis charts and machine-readable summary for ASTD sentiment."""

from __future__ import annotations

import collections
import json
import pathlib
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sentiment.preprocessing import CANONICAL_LABELS

PROC_DIR = PROJECT_ROOT / "data" / "processed" / "sentiment"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits" / "sentiment"
REPORTS_DIR = PROJECT_ROOT / "reports" / "sentiment"

# Presentation forms (isolated, final, initial, medial) for clean RTL Arabic labels in matplotlib
_ARABIC_FORMS: Dict[str, Tuple[str, str, str, str]] = {
    "ء": ("\uFE80", "\uFE80", "\uFE80", "\uFE80"),
    "آ": ("\uFE81", "\uFE82", "\uFE81", "\uFE82"),
    "أ": ("\uFE83", "\uFE84", "\uFE83", "\uFE84"),
    "ؤ": ("\uFE85", "\uFE86", "\uFE85", "\uFE86"),
    "إ": ("\uFE87", "\uFE88", "\uFE87", "\uFE88"),
    "ئ": ("\uFE89", "\uFE8A", "\uFE8B", "\uFE8C"),
    "ا": ("\uFE8D", "\uFE8E", "\uFE8D", "\uFE8E"),
    "ب": ("\uFE8F", "\uFE90", "\uFE91", "\uFE92"),
    "ة": ("\uFE93", "\uFE94", "\uFE93", "\uFE94"),
    "ت": ("\uFE95", "\uFE96", "\uFE97", "\uFE98"),
    "ث": ("\uFE99", "\uFE9A", "\uFE9B", "\uFE9C"),
    "ج": ("\uFE9D", "\uFE9E", "\uFE9F", "\uFEA0"),
    "ح": ("\uFEA1", "\uFEA2", "\uFEA3", "\uFEA4"),
    "خ": ("\uFEA5", "\uFEA6", "\uFEA7", "\uFEA8"),
    "د": ("\uFEA9", "\uFEAA", "\uFEA9", "\uFEAA"),
    "ذ": ("\uFEAB", "\uFEAC", "\uFEAB", "\uFEAC"),
    "ر": ("\uFEAD", "\uFEAE", "\uFEAD", "\uFEAE"),
    "ز": ("\uFEAF", "\uFEB0", "\uFEAF", "\uFEB0"),
    "س": ("\uFEB1", "\uFEB2", "\uFEB3", "\uFEB4"),
    "ش": ("\uFEB5", "\uFEB6", "\uFEB7", "\uFEB8"),
    "ص": ("\uFEB9", "\uFEBA", "\uFEBB", "\uFEBC"),
    "ض": ("\uFEBD", "\uFEBE", "\uFEBF", "\uFEC0"),
    "ط": ("\uFEC1", "\uFEC2", "\uFEC3", "\uFEC4"),
    "ظ": ("\uFEC5", "\uFEC6", "\uFEC7", "\uFEC8"),
    "ع": ("\uFEC9", "\uFECA", "\uFECB", "\uFECC"),
    "غ": ("\uFECD", "\uFECE", "\uFECF", "\uFED0"),
    "ف": ("\uFED1", "\uFED2", "\uFED3", "\uFED4"),
    "ق": ("\uFED5", "\uFED6", "\uFED7", "\uFED8"),
    "ك": ("\uFED9", "\uFEDA", "\uFEDB", "\uFEDC"),
    "ل": ("\uFEDD", "\uFEDE", "\uFEDF", "\uFEE0"),
    "م": ("\uFEE1", "\uFEE2", "\uFEE3", "\uFEE4"),
    "ن": ("\uFEE5", "\uFEE6", "\uFEE7", "\uFEE8"),
    "ه": ("\uFEE9", "\uFEEA", "\uFEEB", "\uFEEC"),
    "و": ("\uFEED", "\uFEEE", "\uFEED", "\uFEEE"),
    "ى": ("\uFEEF", "\uFEF0", "\uFEEF", "\uFEF0"),
    "ي": ("\uFEF1", "\uFEF2", "\uFEF3", "\uFEF4"),
}
_NON_LEFT_JOINING = frozenset("ءآأؤإادذرذزوىة")


def _shape_arabic_for_plot(text: str) -> str:
    """Shape basic Arabic words and reverse RTL order solely for matplotlib display."""
    if not any("\u0621" <= ch <= "\u064A" for ch in text):
        return text
    chars = list(text)
    shaped: List[str] = []
    n = len(chars)
    for i, ch in enumerate(chars):
        if ch not in _ARABIC_FORMS:
            shaped.append(ch)
            continue
        prev_joins = (
            i > 0
            and chars[i - 1] in _ARABIC_FORMS
            and chars[i - 1] not in _NON_LEFT_JOINING
        )
        next_joins = i + 1 < n and chars[i + 1] in _ARABIC_FORMS and ch not in _NON_LEFT_JOINING
        iso, fin, ini, med = _ARABIC_FORMS[ch]
        if prev_joins and next_joins:
            shaped.append(med)
        elif prev_joins:
            shaped.append(fin)
        elif next_joins:
            shaped.append(ini)
        else:
            shaped.append(iso)
    return "".join(reversed(shaped))


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Arial", "Tahoma", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    sns.set_theme(style="whitegrid", font="Arial")

    audit = json.loads((PROC_DIR / "astd_dataset_audit.json").read_text(encoding="utf-8"))
    manifest = json.loads((SPLITS_DIR / "split_manifest.json").read_text(encoding="utf-8"))

    # Load cleaned dataset for class/length/duplicate charts, and train/val ONLY for lexical coverage
    # (test.csv remains strictly locked and unread for vocabulary or word frequency analysis)
    df_clean = pd.read_csv(PROC_DIR / "astd_cleaned.csv", keep_default_na=False)
    df_train = pd.read_csv(SPLITS_DIR / "train.csv", keep_default_na=False)
    df_val = pd.read_csv(SPLITS_DIR / "validation.csv", keep_default_na=False)

    # 1. Class distribution comparison chart (Original vs Cleaned)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    orig_counts = [audit["raw_canonical_label_counts"][c] for c in CANONICAL_LABELS]
    clean_counts = [audit["cleaned_canonical_label_counts"][c] for c in CANONICAL_LABELS]
    palette = ["#2ca02c", "#d62728", "#ff7f0e", "#1f77b4"]

    sns.barplot(x=list(CANONICAL_LABELS), y=orig_counts, hue=list(CANONICAL_LABELS), palette=palette, legend=False, ax=axes[0])
    axes[0].set_title(f"Original ASTD Distribution (N={audit['raw_total_samples']:,})")
    axes[0].set_ylabel("Samples")
    for idx, val in enumerate(orig_counts):
        axes[0].text(idx, val + 120, f"{val:,}\n({100*val/audit['raw_total_samples']:.1f}%)", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylim(0, max(orig_counts) * 1.18)

    sns.barplot(x=list(CANONICAL_LABELS), y=clean_counts, hue=list(CANONICAL_LABELS), palette=palette, legend=False, ax=axes[1])
    axes[1].set_title(f"Cleaned ASTD Distribution (N={audit['cleaned_total_samples']:,})")
    axes[1].set_ylabel("Samples")
    for idx, val in enumerate(clean_counts):
        axes[1].text(idx, val + 120, f"{val:,}\n({100*val/audit['cleaned_total_samples']:.1f}%)", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylim(0, max(clean_counts) * 1.18)
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "class_distribution_original_vs_cleaned.png", dpi=180)
    plt.close(fig)

    # 2. Train / Validation / Test split distribution chart (from split_manifest.json)
    split_rows = []
    for split_name in ("train", "validation", "test"):
        total_s = manifest["split_sizes"][split_name]
        for lbl in CANONICAL_LABELS:
            cnt = manifest["split_class_counts"][split_name][lbl]
            split_rows.append(
                {
                    "split": split_name.capitalize(),
                    "label": lbl,
                    "count": cnt,
                    "pct": 100.0 * cnt / max(total_s, 1),
                }
            )
    df_split_plot = pd.DataFrame(split_rows)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=df_split_plot, x="label", y="pct", hue="split", ax=ax)
    ax.set_title("Stratified Group Split Class Proportions (Train / Validation / Test)")
    ax.set_ylabel("Class Share Within Split (%)")
    ax.set_xlabel("Canonical Sentiment Label")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=8, padding=2)
    ax.set_ylim(0, df_split_plot["pct"].max() * 1.15)
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "split_class_distribution.png", dpi=180)
    plt.close(fig)

    # 3. Text length distributions (word & char length by class on train+val, excluding test)
    df_tv = pd.concat([df_train, df_val], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.boxplot(data=df_tv, x="canonical_label", y="word_len", order=list(CANONICAL_LABELS), hue="canonical_label", palette=palette, legend=False, ax=axes[0])
    axes[0].set_title("Word Length by Sentiment Class (Train+Val)")
    axes[0].set_xlabel("Canonical Label")
    axes[0].set_ylabel("Words per Tweet")

    sns.histplot(data=df_tv, x="char_len", hue="canonical_label", hue_order=list(CANONICAL_LABELS), bins=35, element="step", stat="density", common_norm=False, ax=axes[1])
    axes[1].set_title("Character Length Density by Class (Train+Val)")
    axes[1].set_xlabel("Characters per Tweet")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "text_length_distributions.png", dpi=180)
    plt.close(fig)

    # 4. Duplicate removal statistics chart
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    dup_labels = [
        "Raw Samples",
        "Exact Unique",
        "NFKC/Space Unique",
        "Aggressive-Norm Unique",
        "Cleaned (Conflicts Removed)",
    ]
    dup_vals = [
        audit["raw_total_samples"],
        audit["duplicates"]["exact_unique_texts"],
        audit["duplicates"]["basic_norm_unique_texts"],
        audit["duplicates"]["aggressive_norm_unique_texts"],
        audit["cleaned_total_samples"],
    ]
    bars = ax.barh(dup_labels[::-1], dup_vals[::-1], color="#4c72b0")
    ax.set_title("ASTD Deduplication & Conflict Removal Funnel")
    ax.set_xlabel("Sample Count")
    for bar, v in zip(bars, dup_vals[::-1]):
        ax.text(v + 50, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=9)
    ax.set_xlim(0, max(dup_vals) * 1.12)
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "duplicate_removal_stats.png", dpi=180)
    plt.close(fig)

    # 5. Most frequent tokens by class (strictly on TRAIN split only)
    top_words_by_class: Dict[str, List[Dict[str, object]]] = {}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, lbl, color in zip(axes.flat, CANONICAL_LABELS, palette):
        sub = df_train[df_train["canonical_label"] == lbl]
        counter: collections.Counter[str] = collections.Counter()
        for txt in sub["sentiment_text"]:
            for tok in txt.split():
                if len(tok) >= 2 or tok in {"!", "?", "؟"}:
                    counter[tok] += 1
        top_15 = counter.most_common(15)
        top_words_by_class[lbl] = [{"token": w, "count": int(c)} for w, c in top_15]
        words_disp = [_shape_arabic_for_plot(w) for w, _ in top_15][::-1]
        counts_disp = [c for _, c in top_15][::-1]
        ax.barh(words_disp, counts_disp, color=color, alpha=0.85)
        ax.set_title(f"Top 15 Tokens in Train — {lbl} (n={len(sub):,})")
        ax.set_xlabel("Frequency")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "most_frequent_words_by_class.png", dpi=180)
    plt.close(fig)

    # 6. Word & character vocabulary coverage (Train vs Validation)
    train_word_counts = collections.Counter()
    train_char_counts = collections.Counter()
    for txt in df_train["sentiment_text"]:
        train_word_counts.update(txt.split())
        train_char_counts.update(txt)

    val_words_all: List[str] = []
    val_chars_all: List[str] = []
    for txt in df_val["sentiment_text"]:
        val_words_all.extend(txt.split())
        val_chars_all.extend(list(txt))

    covered_val_word_occ = sum(1 for w in val_words_all if w in train_word_counts)
    covered_val_char_occ = sum(1 for ch in val_chars_all if ch in train_char_counts)
    val_unique_words = set(val_words_all)
    covered_val_unique_words = len(val_unique_words & set(train_word_counts))

    # Class imbalance & inverse-frequency weights on train
    train_counts = {lbl: int((df_train["canonical_label"] == lbl).sum()) for lbl in CANONICAL_LABELS}
    n_train = len(df_train)
    n_classes = len(CANONICAL_LABELS)
    balanced_weights = {
        lbl: round(n_train / (n_classes * cnt), 4) for lbl, cnt in train_counts.items()
    }
    imbalance_ratio = round(max(train_counts.values()) / max(min(train_counts.values()), 1), 3)

    # Length breakdown by class on cleaned dataset (numeric summary)
    length_by_class = {}
    for lbl in CANONICAL_LABELS:
        sub = df_clean[df_clean["canonical_label"] == lbl]
        length_by_class[lbl] = {
            "count": int(len(sub)),
            "char_mean": round(float(sub["char_len"].mean()), 2),
            "char_median": float(sub["char_len"].median()),
            "word_mean": round(float(sub["word_len"].mean()), 2),
            "word_median": float(sub["word_len"].median()),
            "negation_pct": round(100.0 * float(sub["has_negation"].mean()), 2),
            "contrast_pct": round(100.0 * float(sub["has_contrast"].mean()), 2),
            "emoji_pct": round(100.0 * float((sub["emoji_count"] > 0).mean()), 2),
            "hashtag_pct": round(100.0 * float((sub["hashtag_count"] > 0).mean()), 2),
        }

    eda_summary = {
        "raw_total_samples": audit["raw_total_samples"],
        "cleaned_total_samples": audit["cleaned_total_samples"],
        "removed_rows_count": audit["removed_rows_count"],
        "removed_reason_counts": audit["removed_reason_counts"],
        "raw_original_label_counts": audit["raw_original_label_counts"],
        "raw_canonical_label_counts": audit["raw_canonical_label_counts"],
        "cleaned_canonical_label_counts": audit["cleaned_canonical_label_counts"],
        "split_sizes": manifest["split_sizes"],
        "split_class_counts": manifest["split_class_counts"],
        "all_leakage_checks_passed": manifest["all_leakage_checks_passed"],
        "class_imbalance_analysis": {
            "train_counts": train_counts,
            "majority_to_minority_ratio": imbalance_ratio,
            "minority_class": min(train_counts, key=train_counts.get),
            "majority_class": max(train_counts, key=train_counts.get),
            "balanced_class_weights_train": balanced_weights,
        },
        "vocabulary_and_coverage_train_to_val": {
            "train_unique_words": len(train_word_counts),
            "train_total_word_tokens": int(sum(train_word_counts.values())),
            "train_singleton_words": sum(1 for c in train_word_counts.values() if c == 1),
            "train_unique_chars": len(train_char_counts),
            "val_total_word_tokens": len(val_words_all),
            "val_word_token_coverage_pct": round(100.0 * covered_val_word_occ / max(len(val_words_all), 1), 2),
            "val_unique_words": len(val_unique_words),
            "val_unique_word_coverage_pct": round(100.0 * covered_val_unique_words / max(len(val_unique_words), 1), 2),
            "val_char_token_coverage_pct": round(100.0 * covered_val_char_occ / max(len(val_chars_all), 1), 2),
        },
        "class_linguistics_cleaned": length_by_class,
        "top_15_words_by_class_train": top_words_by_class,
        "generated_charts": [
            "reports/sentiment/class_distribution_original_vs_cleaned.png",
            "reports/sentiment/split_class_distribution.png",
            "reports/sentiment/text_length_distributions.png",
            "reports/sentiment/duplicate_removal_stats.png",
            "reports/sentiment/most_frequent_words_by_class.png",
        ],
        "test_split_accessed_for_vocab": False,
    }
    (REPORTS_DIR / "eda_summary.json").write_text(
        json.dumps(eda_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("EDA summary and 5 charts saved to:", REPORTS_DIR)


if __name__ == "__main__":
    main()
