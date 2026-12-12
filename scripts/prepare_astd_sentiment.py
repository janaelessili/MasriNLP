"""Prepare, clean, audit, and create leakage-safe 80/10/10 group-aware splits for ASTD."""

from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import sys
from typing import Any, Dict, List, Set, Tuple

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sentiment.preprocessing import (
    CANONICAL_LABELS,
    EGYPTIAN_CONTRAST_MARKERS,
    EGYPTIAN_SENTIMENT_NEGATIONS,
    extract_text_diagnostics,
    make_dedup_keys,
    map_astd_label,
    normalize_for_sentiment,
)

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "sentiment" / "astd"
PROC_DIR = PROJECT_ROOT / "data" / "processed" / "sentiment"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits" / "sentiment"
SEED = 42


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _audit_official_splits(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for prefix in ("4class-unbalanced", "4class-balanced"):
        split_ids: Dict[str, List[int]] = {}
        for part in ("train", "validation", "test"):
            p = RAW_DIR / f"{prefix}-{part}.txt"
            split_ids[part] = [int(x) for x in p.read_text(encoding="utf-8").split()]

        pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
        id_overlaps = {
            f"{a}_vs_{b}": len(set(split_ids[a]) & set(split_ids[b])) for a, b in pairs
        }
        basic_sets = {
            part: {rows[i]["basic_norm_key"] for i in ids}
            for part, ids in split_ids.items()
        }
        agg_sets = {
            part: {rows[i]["aggressive_norm_key"] for i in ids}
            for part, ids in split_ids.items()
        }
        content_sets = {
            part: {rows[i]["content_key"] for i in ids if rows[i]["content_key"]}
            for part, ids in split_ids.items()
        }
        out[prefix] = {
            "counts": {part: len(ids) for part, ids in split_ids.items()},
            "id_overlaps": id_overlaps,
            "basic_norm_overlaps": {
                f"{a}_vs_{b}": len(basic_sets[a] & basic_sets[b]) for a, b in pairs
            },
            "aggressive_norm_overlaps": {
                f"{a}_vs_{b}": len(agg_sets[a] & agg_sets[b]) for a, b in pairs
            },
            "content_key_overlaps": {
                f"{a}_vs_{b}": len(content_sets[a] & content_sets[b]) for a, b in pairs
            },
        }
    return out


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    tweets_path = RAW_DIR / "Tweets.txt"
    raw_bytes = tweets_path.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    text = raw_bytes.decode("utf-8")
    lines = text.splitlines()

    raw_rows: List[Dict[str, Any]] = []
    malformed_lines = 0
    empty_texts = 0

    for idx, line in enumerate(lines):
        parts = line.split("\t")
        if len(parts) != 2:
            malformed_lines += 1
            continue
        body, raw_label = parts[0], parts[1].strip()
        if not body.strip():
            empty_texts += 1
        canonical = map_astd_label(raw_label)
        keys = make_dedup_keys(body)
        diag = extract_text_diagnostics(body)
        sent_text = normalize_for_sentiment(body)
        sent_words = sent_text.split()
        has_neg = any(w in EGYPTIAN_SENTIMENT_NEGATIONS for w in sent_words)
        has_contrast = any(w in EGYPTIAN_CONTRAST_MARKERS for w in sent_words)

        raw_rows.append(
            {
                "raw_row_id": idx,
                "original_text": body,
                "sentiment_text": sent_text,
                "original_label": raw_label,
                "canonical_label": canonical,
                **keys,
                **diag,
                "has_negation": has_neg,
                "has_contrast": has_contrast,
                "is_rt": ("رتويت" in body) or bool("RT" in body.split()),
            }
        )

    assert len(raw_rows) == len(lines), f"Malformed lines found: {malformed_lines}"
    official_audit = _audit_official_splits(raw_rows)

    # Duplicate and conflict analysis on raw_rows
    exact_groups = collections.defaultdict(list)
    basic_groups = collections.defaultdict(list)
    agg_groups = collections.defaultdict(list)
    content_groups = collections.defaultdict(list)

    for row in raw_rows:
        exact_groups[row["exact_key"]].append(row)
        basic_groups[row["basic_norm_key"]].append(row)
        agg_groups[row["aggressive_norm_key"]].append(row)
        if row["content_key"]:
            content_groups[row["content_key"]].append(row)

    conflicting_agg_keys: Set[str] = {
        k for k, grp in agg_groups.items() if len({r["canonical_label"] for r in grp}) > 1
    }
    conflicting_content_keys: Set[str] = {
        k for k, grp in content_groups.items() if len({r["canonical_label"] for r in grp}) > 1
    }

    # Build cleaned dataset:
    # 1. Exclude rows belonging to conflicting aggressive-norm or content-key duplicate groups
    # 2. Deduplicate consistent duplicates by aggressive_norm_key (keep first occurrence)
    cleaned_rows: List[Dict[str, Any]] = []
    removed_rows: List[Dict[str, Any]] = []
    seen_agg: Set[str] = set()

    for row in raw_rows:
        agg_k = row["aggressive_norm_key"]
        ck = row["content_key"]
        if agg_k in conflicting_agg_keys:
            removed_rows.append({**row, "removal_reason": "conflicting_aggressive_norm_label"})
            continue
        if ck and ck in conflicting_content_keys:
            removed_rows.append({**row, "removal_reason": "conflicting_content_key_label"})
            continue
        if not row["sentiment_text"].strip():
            removed_rows.append({**row, "removal_reason": "empty_after_sentiment_normalization"})
            continue
        if agg_k in seen_agg:
            removed_rows.append({**row, "removal_reason": "aggressive_norm_duplicate"})
            continue
        seen_agg.add(agg_k)
        cleaned_rows.append(dict(row))

    # Group near-duplicates via Union-Find using:
    # (a) identical content_key (punctuation/RT/mention-stripped)
    # (b) shared 8-word shingle on content_key (captures retweets & truncated variants without chaining)
    n_clean = len(cleaned_rows)
    uf = _UnionFind(n_clean)
    ck_first_idx: Dict[str, int] = {}
    shingle_first_idx: Dict[Tuple[str, ...], int] = {}

    for i, row in enumerate(cleaned_rows):
        ck = row["content_key"]
        if ck:
            if ck in ck_first_idx:
                uf.union(i, ck_first_idx[ck])
            else:
                ck_first_idx[ck] = i
            words = ck.split()
            if len(words) >= 8:
                for pos in range(len(words) - 8 + 1):
                    sh = tuple(words[pos : pos + 8])
                    if sh in shingle_first_idx:
                        uf.union(i, shingle_first_idx[sh])
                    else:
                        shingle_first_idx[sh] = i

    root_to_gid: Dict[int, str] = {}
    group_sizes: Dict[int, int] = collections.Counter(uf.find(i) for i in range(n_clean))
    for i, row in enumerate(cleaned_rows):
        root = uf.find(i)
        if root not in root_to_gid:
            root_to_gid[root] = f"astd_grp_{len(root_to_gid):05d}"
        row["group_id"] = root_to_gid[root]

    multi_item_groups = sum(1 for sz in group_sizes.values() if sz > 1)
    max_group_size = max(group_sizes.values()) if group_sizes else 0

    df_clean = pd.DataFrame(cleaned_rows)
    df_removed = pd.DataFrame(removed_rows)

    # Deterministic 10-fold StratifiedGroupKFold (80% train = folds 0..7, 10% val = fold 8, 10% test = fold 9)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    fold_assignments = [-1] * len(df_clean)
    for fold_idx, (_, test_idx) in enumerate(
        sgkf.split(df_clean["sentiment_text"], df_clean["canonical_label"], df_clean["group_id"])
    ):
        for idx in test_idx:
            fold_assignments[idx] = fold_idx

    assert all(f >= 0 for f in fold_assignments)
    split_names = [
        "train" if f < 8 else ("validation" if f == 8 else "test")
        for f in fold_assignments
    ]
    df_clean["split"] = split_names

    df_train = df_clean[df_clean["split"] == "train"].reset_index(drop=True)
    df_val = df_clean[df_clean["split"] == "validation"].reset_index(drop=True)
    df_test = df_clean[df_clean["split"] == "test"].reset_index(drop=True)

    # Leakage verification across train, validation, and test
    split_dfs = {"train": df_train, "validation": df_val, "test": df_test}
    leakage_checks: Dict[str, int] = {}
    for col in (
        "raw_row_id",
        "group_id",
        "exact_key",
        "basic_norm_key",
        "aggressive_norm_key",
        "content_key",
        "sentiment_text",
    ):
        sets = {
            name: {v for v in sdf[col].tolist() if str(v).strip()}
            for name, sdf in split_dfs.items()
        }
        leakage_checks[f"{col}_train_val"] = len(sets["train"] & sets["validation"])
        leakage_checks[f"{col}_train_test"] = len(sets["train"] & sets["test"])
        leakage_checks[f"{col}_val_test"] = len(sets["validation"] & sets["test"])

    # Also verify 8-word shingle disjointness
    def _shingle_set(sdf: pd.DataFrame) -> Set[Tuple[str, ...]]:
        out_s: Set[Tuple[str, ...]] = set()
        for ck in sdf["content_key"]:
            w = ck.split()
            if len(w) >= 8:
                for p in range(len(w) - 8 + 1):
                    out_s.add(tuple(w[p : p + 8]))
        return out_s

    sh_sets = {name: _shingle_set(sdf) for name, sdf in split_dfs.items()}
    leakage_checks["shingle8_train_val"] = len(sh_sets["train"] & sh_sets["validation"])
    leakage_checks["shingle8_train_test"] = len(sh_sets["train"] & sh_sets["test"])
    leakage_checks["shingle8_val_test"] = len(sh_sets["validation"] & sh_sets["test"])
    assert all(v == 0 for v in leakage_checks.values()), f"Leakage detected: {leakage_checks}"

    # Persist processed datasets and splits (UTF-8-SIG for clean Excel/CSV inspection)
    cleaned_csv = PROC_DIR / "astd_cleaned.csv"
    removed_csv = PROC_DIR / "astd_removed_rows.csv"
    df_clean.to_csv(cleaned_csv, index=False, encoding="utf-8-sig")
    df_removed.to_csv(removed_csv, index=False, encoding="utf-8-sig")

    train_csv = SPLITS_DIR / "train.csv"
    val_csv = SPLITS_DIR / "validation.csv"
    test_csv = SPLITS_DIR / "test.csv"
    df_train.to_csv(train_csv, index=False, encoding="utf-8-sig")
    df_val.to_csv(val_csv, index=False, encoding="utf-8-sig")
    df_test.to_csv(test_csv, index=False, encoding="utf-8-sig")

    raw_df = pd.DataFrame(raw_rows)
    raw_class_counts = {
        lbl: int((raw_df["canonical_label"] == lbl).sum()) for lbl in CANONICAL_LABELS
    }
    raw_orig_counts = {k: int(v) for k, v in raw_df["original_label"].value_counts().items()}
    cleaned_class_counts = {
        lbl: int((df_clean["canonical_label"] == lbl).sum()) for lbl in CANONICAL_LABELS
    }
    split_class_counts = {
        name: {lbl: int((sdf["canonical_label"] == lbl).sum()) for lbl in CANONICAL_LABELS}
        for name, sdf in split_dfs.items()
    }

    audit_summary = {
        "source_file": str(tweets_path.relative_to(PROJECT_ROOT)),
        "source_sha256": _sha256_file(tweets_path),
        "encoding": "utf-8",
        "has_utf8_bom": has_bom,
        "raw_total_samples": len(raw_rows),
        "malformed_lines": malformed_lines,
        "empty_texts": empty_texts,
        "raw_original_label_counts": raw_orig_counts,
        "raw_canonical_label_counts": raw_class_counts,
        "duplicates": {
            "exact_unique_texts": len(exact_groups),
            "exact_duplicate_rows": len(raw_rows) - len(exact_groups),
            "basic_norm_unique_texts": len(basic_groups),
            "basic_norm_duplicate_rows": len(raw_rows) - len(basic_groups),
            "aggressive_norm_unique_texts": len(agg_groups),
            "aggressive_norm_duplicate_rows": len(raw_rows) - len(agg_groups),
            "content_key_multi_groups": sum(1 for v in content_groups.values() if len(v) > 1),
            "conflicting_aggressive_norm_groups": len(conflicting_agg_keys),
            "conflicting_content_key_groups": len(conflicting_content_keys),
        },
        "official_astd_split_audit": official_audit,
        "cleaned_total_samples": len(df_clean),
        "removed_rows_count": len(df_removed),
        "removed_reason_counts": {
            k: int(v) for k, v in df_removed["removal_reason"].value_counts().items()
        },
        "cleaned_canonical_label_counts": cleaned_class_counts,
        "grouping": {
            "unique_groups": len(group_sizes),
            "multi_item_groups": multi_item_groups,
            "max_group_size": max_group_size,
            "near_duplicate_limitations": (
                "8-word shingle matching and stripped content_key grouping capture exact copies, "
                "punctuation/quote/diacritic variants, tatweel variations, and >=8-word shared spans; "
                "short tweets (<8 words) with paraphrased wording or different hashtags may remain in separate groups."
            ),
        },
        "script_and_structural_stats_raw": {
            "has_arabic_rows": int(raw_df["has_arabic"].sum()),
            "has_latin_rows": int(raw_df["has_latin"].sum()),
            "emoji_containing_rows": int((raw_df["emoji_count"] > 0).sum()),
            "total_emojis": int(raw_df["emoji_count"].sum()),
            "hashtag_containing_rows": int((raw_df["hashtag_count"] > 0).sum()),
            "total_hashtags": int(raw_df["hashtag_count"].sum()),
            "negation_containing_rows": int(raw_df["has_negation"].sum()),
            "contrast_containing_rows": int(raw_df["has_contrast"].sum()),
            "rt_mention_rows": int(raw_df["is_rt"].sum()),
            "char_length": {
                "min": int(raw_df["char_len"].min()),
                "median": float(raw_df["char_len"].median()),
                "mean": round(float(raw_df["char_len"].mean()), 2),
                "p95": float(raw_df["char_len"].quantile(0.95)),
                "max": int(raw_df["char_len"].max()),
            },
            "word_length": {
                "min": int(raw_df["word_len"].min()),
                "median": float(raw_df["word_len"].median()),
                "mean": round(float(raw_df["word_len"].mean()), 2),
                "p95": float(raw_df["word_len"].quantile(0.95)),
                "max": int(raw_df["word_len"].max()),
            },
        },
    }
    (PROC_DIR / "astd_dataset_audit.json").write_text(
        json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    split_manifest = {
        "seed": SEED,
        "split_method": "StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42) -> 80/10/10",
        "total_cleaned_samples": len(df_clean),
        "split_sizes": {name: len(sdf) for name, sdf in split_dfs.items()},
        "split_class_counts": split_class_counts,
        "split_group_counts": {
            name: int(sdf["group_id"].nunique()) for name, sdf in split_dfs.items()
        },
        "leakage_checks": leakage_checks,
        "all_leakage_checks_passed": True,
        "test_split_locked": True,
        "file_hashes_sha256": {
            "raw_tweets": _sha256_file(tweets_path),
            "cleaned_csv": _sha256_file(cleaned_csv),
            "train_csv": _sha256_file(train_csv),
            "validation_csv": _sha256_file(val_csv),
            "test_csv": _sha256_file(test_csv),
        },
    }
    (SPLITS_DIR / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== DATASET ENGINEERING COMPLETE ===")
    print(f"Raw samples: {len(raw_rows)} | Cleaned: {len(df_clean)} | Removed: {len(df_removed)}")
    print("Split sizes:", split_manifest["split_sizes"])
    print("Split class counts:", json.dumps(split_class_counts, indent=2))
    print("Leakage checks passed:", split_manifest["all_leakage_checks_passed"])


if __name__ == "__main__":
    main()
