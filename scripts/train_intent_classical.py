"""Train, tune via 3-fold group-aware CV, evaluate, and persist classical MASSIVE intent classifiers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.intent.progress import update_phase05_progress
from src.intent.taxonomy import (
    ID_TO_INTENT,
    INTENT_METADATA,
    MASSIVE_INTENTS,
    MASSIVE_SCENARIOS,
)

SPLITS_DIR = PROJECT_ROOT / "data" / "splits" / "intent"
MODELS_DIR = PROJECT_ROOT / "models" / "intent"
RESULTS_DIR = PROJECT_ROOT / "results" / "intent"
REPORTS_DIR = PROJECT_ROOT / "reports" / "intent"
SEED = 42


def _make_vectorizer(feature_mode: str) -> Any:
    """Create word/char TF-IDF extractor preserving numbers, negation, and question tokens."""
    word_vec = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"(?u)\S+",
        ngram_range=(1, 2),
        min_df=2,
        max_features=35000,
        sublinear_tf=True,
        lowercase=False,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=50000,
        sublinear_tf=True,
        lowercase=False,
    )
    if feature_mode == "word":
        return word_vec
    if feature_mode == "char":
        return char_vec
    if feature_mode == "word_char":
        return FeatureUnion([("word", word_vec), ("char", char_vec)])
    raise ValueError(f"Unsupported feature_mode: {feature_mode!r}")


def _evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: Optional[np.ndarray],
    val_scenarios: np.ndarray,
    present_ids: List[int],
) -> Dict[str, Any]:
    all_ids = list(range(len(MASSIVE_INTENTS)))
    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    macro_p_59 = float(precision_score(y_true, y_pred, labels=present_ids, average="macro", zero_division=0))
    macro_r_59 = float(recall_score(y_true, y_pred, labels=present_ids, average="macro", zero_division=0))
    macro_f1_59 = float(f1_score(y_true, y_pred, labels=present_ids, average="macro", zero_division=0))
    macro_f1_60 = float(f1_score(y_true, y_pred, labels=all_ids, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=all_ids, average="weighted", zero_division=0))

    top3_acc: Optional[float] = None
    if y_scores is not None and y_scores.ndim == 2 and y_scores.shape[1] == len(all_ids):
        top3 = np.argsort(-y_scores, axis=1)[:, :3]
        top3_acc = float(np.mean([yt in row for yt, row in zip(y_true, top3)]))

    rep = classification_report(
        y_true,
        y_pred,
        labels=all_ids,
        target_names=list(MASSIVE_INTENTS),
        output_dict=True,
        zero_division=0,
    )
    per_intent = {
        intent: {
            "precision": round(float(rep[intent]["precision"]), 6),
            "recall": round(float(rep[intent]["recall"]), 6),
            "f1": round(float(rep[intent]["f1-score"]), 6),
            "support": int(rep[intent]["support"]),
        }
        for intent in MASSIVE_INTENTS
    }

    per_scenario: Dict[str, Dict[str, Any]] = {}
    for scen in MASSIVE_SCENARIOS:
        mask = val_scenarios == scen
        if int(mask.sum()) == 0:
            continue
        sy_t = y_true[mask]
        sy_p = y_pred[mask]
        per_scenario[scen] = {
            "support": int(mask.sum()),
            "intent_accuracy": round(float(accuracy_score(sy_t, sy_p)), 6),
            "macro_f1_within_scenario": round(float(f1_score(sy_t, sy_p, average="macro", zero_division=0)), 6),
        }

    cm = confusion_matrix(y_true, y_pred, labels=all_ids)
    # Identify top 15 confused intent pairs
    confused_pairs: List[Dict[str, Any]] = []
    for i in range(len(all_ids)):
        for j in range(len(all_ids)):
            if i != j and cm[i, j] > 0:
                confused_pairs.append(
                    {
                        "true_intent": ID_TO_INTENT[i],
                        "pred_intent": ID_TO_INTENT[j],
                        "count": int(cm[i, j]),
                    }
                )
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)

    return {
        "num_samples": int(len(y_true)),
        "present_val_classes": int(len(present_ids)),
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bacc, 6),
        "macro_precision": round(macro_p_59, 6),
        "macro_recall": round(macro_r_59, 6),
        "macro_f1": round(macro_f1_59, 6),
        "macro_f1_all_60": round(macro_f1_60, 6),
        "weighted_f1": round(weighted_f1, 6),
        "top3_accuracy": round(top3_acc, 6) if top3_acc is not None else None,
        "per_intent": per_intent,
        "per_scenario": per_scenario,
        "top_confused_pairs": confused_pairs[:15],
        "confusion_matrix": cm.tolist(),
    }


def _extract_scores_matrix(clf: Pipeline, X: List[str]) -> Tuple[np.ndarray, Optional[np.ndarray], str]:
    y_pred = clf.predict(X)
    if hasattr(clf, "predict_proba"):
        scores = np.asarray(clf.predict_proba(X), dtype=np.float64)
        return y_pred, scores, "predict_proba"
    if hasattr(clf, "decision_function"):
        scores = np.asarray(clf.decision_function(X), dtype=np.float64)
        return y_pred, scores, "decision_function"
    return y_pred, None, "none"


def _run_group_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    estimator_fn,
    n_splits: int = 3,
) -> Dict[str, Any]:
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    fold_f1s: List[float] = []
    fold_accs: List[float] = []
    t0 = time.perf_counter()
    for tr_idx, va_idx in cv.split(X, y, groups):
        pipe = clone(estimator_fn())
        pipe.fit(X[tr_idx], y[tr_idx])
        preds = pipe.predict(X[va_idx])
        present = sorted(np.unique(y[va_idx]).tolist())
        fold_f1s.append(float(f1_score(y[va_idx], preds, labels=present, average="macro", zero_division=0)))
        fold_accs.append(float(accuracy_score(y[va_idx], preds)))
    elapsed = time.perf_counter() - t0
    return {
        "cv_macro_f1_mean": round(float(np.mean(fold_f1s)), 6),
        "cv_macro_f1_std": round(float(np.std(fold_f1s)), 6),
        "cv_accuracy_mean": round(float(np.mean(fold_accs)), 6),
        "cv_elapsed_s": round(elapsed, 3),
    }


def _save_family_bundle(
    dest_dir: Path,
    model_key: str,
    model_name: str,
    pipeline: Pipeline,
    config_payload: Dict[str, Any],
    metrics_payload: Dict[str, Any],
    val_texts: List[str],
    train_samples: int,
    val_samples: int,
) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)
    joblib_path = dest_dir / "pipeline.joblib"
    joblib.dump(pipeline, joblib_path, compress=3)
    size_bytes = int(joblib_path.stat().st_size)

    # Verify round-trip reload parity on 64 sample utterances
    reloaded = joblib.load(joblib_path)
    sample_x = val_texts[: min(64, len(val_texts))]
    orig_preds = pipeline.predict(sample_x).tolist()
    rel_preds = reloaded.predict(sample_x).tolist()
    if orig_preds != rel_preds:
        raise RuntimeError(f"Persistence round-trip mismatch for {model_key}")

    metrics_payload["artifact_size_bytes"] = size_bytes
    metrics_payload["artifact_size_mb"] = round(size_bytes / (1024**2), 4)
    metrics_payload["persistence_verified"] = True

    (dest_dir / "model_config.json").write_text(json.dumps(config_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (dest_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    label_map = {
        "id2intent": {str(i): name for i, name in enumerate(MASSIVE_INTENTS)},
        "intent2id": {name: i for i, name in enumerate(MASSIVE_INTENTS)},
    }
    (dest_dir / "label_mapping.json").write_text(json.dumps(label_map, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "model_key": model_key,
        "model_name": model_name,
        "train_samples": train_samples,
        "val_samples": val_samples,
        "random_seed": SEED,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "test_split_accessed": False,
    }
    (dest_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return size_bytes


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    val_df = pd.read_csv(SPLITS_DIR / "validation.csv")

    X_train = train_df["classical_text"].astype(str).to_numpy()
    y_train = train_df["intent_id"].to_numpy(dtype=np.int64)
    groups = train_df["dedup_group_id"].astype(str).to_numpy()

    X_val = val_df["classical_text"].astype(str).tolist()
    y_val = val_df["intent_id"].to_numpy(dtype=np.int64)
    val_scenarios = val_df["scenario"].astype(str).to_numpy()
    present_val_ids = sorted(np.unique(y_val).tolist())

    cv_records: List[Dict[str, Any]] = []
    family_best_specs: Dict[str, Dict[str, Any]] = {}

    # 1. Naive Bayes (9 bounded configs)
    nb_specs: List[Tuple[str, Dict[str, Any], Any]] = []
    for fmode in ("word", "char", "word_char"):
        for alpha in (0.1, 0.3, 1.0):
            cname = f"nb_{fmode}_a{alpha}"
            params = {"feature_mode": fmode, "alpha": alpha}
            fn = lambda f=fmode, a=alpha: Pipeline([("vec", _make_vectorizer(f)), ("clf", MultinomialNB(alpha=a))])
            nb_specs.append((cname, params, fn))

    # 2. Logistic Regression (6 bounded configs)
    lr_specs: List[Tuple[str, Dict[str, Any], Any]] = [
        ("lr_word_C3.0_none", {"feature_mode": "word", "C": 3.0, "class_weight": None},
         lambda: Pipeline([("vec", _make_vectorizer("word")), ("clf", LogisticRegression(C=3.0, max_iter=600, random_state=SEED))])),
        ("lr_char_C3.0_none", {"feature_mode": "char", "C": 3.0, "class_weight": None},
         lambda: Pipeline([("vec", _make_vectorizer("char")), ("clf", LogisticRegression(C=3.0, max_iter=600, random_state=SEED))])),
        ("lr_word_char_C1.0_none", {"feature_mode": "word_char", "C": 1.0, "class_weight": None},
         lambda: Pipeline([("vec", _make_vectorizer("word_char")), ("clf", LogisticRegression(C=1.0, max_iter=600, random_state=SEED))])),
        ("lr_word_char_C3.0_none", {"feature_mode": "word_char", "C": 3.0, "class_weight": None},
         lambda: Pipeline([("vec", _make_vectorizer("word_char")), ("clf", LogisticRegression(C=3.0, max_iter=600, random_state=SEED))])),
        ("lr_word_char_C1.0_balanced", {"feature_mode": "word_char", "C": 1.0, "class_weight": "balanced"},
         lambda: Pipeline([("vec", _make_vectorizer("word_char")), ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=600, random_state=SEED))])),
        ("lr_word_char_C3.0_balanced", {"feature_mode": "word_char", "C": 3.0, "class_weight": "balanced"},
         lambda: Pipeline([("vec", _make_vectorizer("word_char")), ("clf", LogisticRegression(C=3.0, class_weight="balanced", max_iter=600, random_state=SEED))])),
    ]

    # 3. Linear SVM (6 bounded configs)
    svm_specs: List[Tuple[str, Dict[str, Any], Any]] = []
    for fmode in ("word", "char", "word_char"):
        for cw in (None, "balanced"):
            cw_lbl = cw or "none"
            cname = f"svm_{fmode}_C0.5_{cw_lbl}"
            params = {"feature_mode": fmode, "C": 0.5, "class_weight": cw}
            fn = lambda f=fmode, c=0.5, w=cw: Pipeline([("vec", _make_vectorizer(f)), ("clf", LinearSVC(C=c, class_weight=w, max_iter=3000, random_state=SEED))])
            svm_specs.append((cname, params, fn))
    # Plus C=1.0 word_char check
    svm_specs.append((
        "svm_word_char_C1.0_none",
        {"feature_mode": "word_char", "C": 1.0, "class_weight": None},
        lambda: Pipeline([("vec", _make_vectorizer("word_char")), ("clf", LinearSVC(C=1.0, class_weight=None, max_iter=3000, random_state=SEED))]),
    ))
    svm_specs.append((
        "svm_word_char_C1.0_balanced",
        {"feature_mode": "word_char", "C": 1.0, "class_weight": "balanced"},
        lambda: Pipeline([("vec", _make_vectorizer("word_char")), ("clf", LinearSVC(C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED))]),
    ))

    families = [
        ("naive_bayes", "Multinomial Naive Bayes", nb_specs),
        ("logistic_regression", "Logistic Regression", lr_specs),
        ("linear_svm", "Linear SVM", svm_specs),
    ]

    for fam_key, fam_name, specs in families:
        print(f"Running 3-fold group CV for {fam_name} ({len(specs)} configs)...", flush=True)
        best_rec: Optional[Dict[str, Any]] = None
        best_fn = None
        for cname, params, fn in specs:
            res = _run_group_cv(X_train, y_train, groups, fn, n_splits=3)
            rec = {"family": fam_key, "config_name": cname, "params": params, **res}
            cv_records.append(rec)
            print(f"  {cname}: CV Macro F1={res['cv_macro_f1_mean']:.4f} (+/-{res['cv_macro_f1_std']:.4f}) Acc={res['cv_accuracy_mean']:.4f} [{res['cv_elapsed_s']}s]", flush=True)
            if best_rec is None or rec["cv_macro_f1_mean"] > best_rec["cv_macro_f1_mean"]:
                best_rec = rec
                best_fn = fn
        assert best_rec is not None and best_fn is not None
        family_best_specs[fam_key] = {"model_name": fam_name, "best_cv": best_rec, "builder": best_fn}

    # Include Majority baseline in validation evaluation
    comparison_rows: List[Dict[str, Any]] = []
    full_val_metrics: Dict[str, Any] = {}

    eval_targets = [
        (
            "majority_baseline",
            "Majority Baseline",
            {"family": "majority_baseline", "config_name": "dummy_most_frequent", "params": {"strategy": "most_frequent"}, "cv_macro_f1_mean": None, "cv_macro_f1_std": None},
            lambda: Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]),
        )
    ] + [
        (fam_key, info["model_name"], info["best_cv"], info["builder"])
        for fam_key, info in family_best_specs.items()
    ]

    for fam_key, fam_name, cv_info, builder in eval_targets:
        pipe = builder()
        t_fit0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_dur_s = time.perf_counter() - t_fit0

        t_b0 = time.perf_counter()
        y_pred, y_scores, score_type = _extract_scores_matrix(pipe, X_val)
        batch_ms = (time.perf_counter() - t_b0) * 1000.0

        # Measure single-utterance latency over first 200 validation utterances
        probe_texts = X_val[:200]
        _ = _extract_scores_matrix(pipe, [probe_texts[0]])
        t_s0 = time.perf_counter()
        for txt in probe_texts:
            _ = _extract_scores_matrix(pipe, [txt])
        single_ms = ((time.perf_counter() - t_s0) * 1000.0) / len(probe_texts)

        val_metrics = _evaluate_predictions(y_val, y_pred, y_scores, val_scenarios, present_val_ids)
        val_metrics.update(
            {
                "model_key": fam_key,
                "model_name": fam_name,
                "config_name": cv_info["config_name"],
                "selected_params": cv_info["params"],
                "cv_macro_f1_mean": cv_info["cv_macro_f1_mean"],
                "cv_macro_f1_std": cv_info["cv_macro_f1_std"],
                "score_type": score_type,
                "train_duration_s": round(train_dur_s, 4),
                "val_batch_latency_ms": round(batch_ms, 2),
                "val_single_mean_latency_ms": round(single_ms, 4),
            }
        )

        config_payload = {
            "model_key": fam_key,
            "model_name": fam_name,
            "config_name": cv_info["config_name"],
            "params": cv_info["params"],
            "score_type": score_type,
            "num_classes": len(MASSIVE_INTENTS),
        }
        # Save compact copy (drop 60x60 matrix from model_dir metrics? keep it in metrics.json for completeness)
        _save_family_bundle(
            dest_dir=MODELS_DIR / fam_key,
            model_key=fam_key,
            model_name=fam_name,
            pipeline=pipe,
            config_payload=config_payload,
            metrics_payload=val_metrics,
            val_texts=X_val,
            train_samples=len(X_train),
            val_samples=len(X_val),
        )

        full_val_metrics[fam_key] = val_metrics
        comparison_rows.append(
            {
                "model_key": fam_key,
                "model_name": fam_name,
                "config_name": cv_info["config_name"],
                "accuracy": val_metrics["accuracy"],
                "balanced_accuracy": val_metrics["balanced_accuracy"],
                "macro_precision": val_metrics["macro_precision"],
                "macro_recall": val_metrics["macro_recall"],
                "macro_f1": val_metrics["macro_f1"],
                "macro_f1_all_60": val_metrics["macro_f1_all_60"],
                "weighted_f1": val_metrics["weighted_f1"],
                "top3_accuracy": val_metrics["top3_accuracy"],
                "train_duration_s": val_metrics["train_duration_s"],
                "single_latency_ms": val_metrics["val_single_mean_latency_ms"],
                "artifact_size_mb": val_metrics["artifact_size_mb"],
                "score_type": score_type,
            }
        )

    # Select best classical model by validation macro_f1 (excluding dummy)
    candidates = [r for r in comparison_rows if r["model_key"] != "majority_baseline"]
    best_classical = max(candidates, key=lambda r: (r["macro_f1"], r["accuracy"]))
    best_key = best_classical["model_key"]

    sel_dir = MODELS_DIR / "selected_classical"
    if sel_dir.exists():
        shutil.rmtree(sel_dir)
    shutil.copytree(MODELS_DIR / best_key, sel_dir)

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(RESULTS_DIR / "classical_model_comparison.csv", index=False)
    (RESULTS_DIR / "classical_cv_results.json").write_text(
        json.dumps({"cv_folds": 3, "metric": "macro_f1_present_in_fold", "runs": cv_records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (RESULTS_DIR / "classical_validation_metrics.json").write_text(
        json.dumps(
            {
                "selected_classical_model": best_key,
                "selected_config_name": best_classical["config_name"],
                "models": full_val_metrics,
                "test_split_accessed": False,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Plot comparison chart
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(comp_df))
    w = 0.25
    axes[0].bar(x - w, comp_df["accuracy"], width=w, label="Accuracy")
    axes[0].bar(x, comp_df["macro_f1"], width=w, label="Macro F1 (59 Val Classes)")
    axes[0].bar(x + w, comp_df["weighted_f1"], width=w, label="Weighted F1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(comp_df["model_name"], rotation=15, ha="right")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Classical Intent Baselines (MASSIVE Validation, n=2,033)")
    axes[0].legend()

    non_dummy = comp_df[comp_df["model_key"] != "majority_baseline"]
    bars = axes[1].bar(non_dummy["model_name"], non_dummy["top3_accuracy"], color="#2ca02c")
    for b, val in zip(bars, non_dummy["top3_accuracy"]):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Top-3 Intent Accuracy (Models With Score Ranking)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "classical_intent_comparison.png", dpi=180)
    plt.close(fig)

    print("=== CLASSICAL VALIDATION COMPARISON ===")
    print(comp_df.to_string(index=False))
    print(f"SELECTED CLASSICAL: {best_key} ({best_classical['config_name']}) Macro F1={best_classical['macro_f1']:.4f}")

    update_phase05_progress(
        completed_tasks=[
            "Environment check and pyarrow installation",
            "Acquired pinned AmazonScience/massive (ar-SA) raw Parquet & license files",
            "Dataset engineering complete (11,165 train, 2,033 val, 2,974 locked test, 0 train-val leakage)",
            "Exploratory Data Analysis (EDA) charts & intent_eda_summary.json generated",
            f"Classical ML baselines trained & evaluated (selected: {best_key} / {best_classical['config_name']}, Val Acc={best_classical['accuracy']:.4f}, Macro F1={best_classical['macro_f1']:.4f})",
        ],
        current_stage="GPU Feasibility Check & Transformer Intent Fine-Tuning",
        remaining_tasks=[
            "GPU feasibility test for 60-class AraBERT Intent Classifier",
            "Train AraBERTv02-Twitter 60-class Intent model with atomic checkpoints",
            "Model comparison, authored Egyptian/Franco dev benchmark & unknown-intent calibration",
            "Module integration, combined 3-model resource benchmark, tests & docs",
        ],
        recovery_command=r". .\scripts\activate_env.ps1; python scripts\gpu_feasibility_intent.py",
        best_metrics={
            "selected_classical": {
                "model_key": best_key,
                "config_name": best_classical["config_name"],
                "val_accuracy": best_classical["accuracy"],
                "val_macro_f1": best_classical["macro_f1"],
                "val_weighted_f1": best_classical["weighted_f1"],
                "val_top3_accuracy": best_classical["top3_accuracy"],
            }
        },
        notes=f"Classical baselines saved cleanly under models/intent/. Ready for GPU feasibility verification.",
    )


if __name__ == "__main__":
    main()
