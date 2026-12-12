"""Train, tune via group-aware CV, evaluate, and persist classical ASTD sentiment classifiers."""

from __future__ import annotations

import json
import os
import pathlib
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

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sentiment.preprocessing import CANONICAL_LABELS

SPLITS_DIR = PROJECT_ROOT / "data" / "splits" / "sentiment"
MODELS_DIR = PROJECT_ROOT / "models" / "sentiment"
RESULTS_DIR = PROJECT_ROOT / "results" / "sentiment"
REPORTS_DIR = PROJECT_ROOT / "reports" / "sentiment"
SEED = 42


def _make_vectorizer(feature_mode: str) -> Any:
    """Build TF-IDF feature extractor preserving sentiment punctuation, negation, and emojis."""
    word_vec = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"(?u)\S+",
        ngram_range=(1, 2),
        min_df=2,
        max_features=40000,
        sublinear_tf=True,
        lowercase=False,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=60000,
        sublinear_tf=True,
        lowercase=False,
    )
    if feature_mode == "word":
        return word_vec
    if feature_mode == "char":
        return char_vec
    if feature_mode == "word_char":
        return FeatureUnion([("word", word_vec), ("char", char_vec)])
    raise ValueError(f"Unknown feature_mode: {feature_mode}")


def _oversample_training_fold(
    X: np.ndarray, y: np.ndarray, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Perform deterministic training-only random oversampling up to median class size or full balance."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    target = int(np.max(counts))
    indices: List[int] = []
    for cls, cnt in zip(classes, counts):
        cls_idx = np.where(y == cls)[0]
        indices.extend(cls_idx.tolist())
        if cnt < target:
            extra = rng.choice(cls_idx, size=target - int(cnt), replace=True)
            indices.extend(extra.tolist())
    order = rng.permutation(len(indices))
    sel = np.array(indices)[order]
    return X[sel], y[sel]


def _run_group_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    estimator_fn,
    oversample_train_only: bool = False,
) -> Dict[str, Any]:
    """Evaluate a candidate pipeline using 5-fold StratifiedGroupKFold inside train.csv only."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    macro_f1s: List[float] = []
    bal_accs: List[float] = []
    mixed_recalls: List[float] = []
    pos_recalls: List[float] = []

    for fold_idx, (tr_i, va_i) in enumerate(cv.split(X_train, y_train, groups_train)):
        X_tr, y_tr = X_train[tr_i], y_train[tr_i]
        X_va, y_va = X_train[va_i], y_train[va_i]
        if oversample_train_only:
            X_tr, y_tr = _oversample_training_fold(X_tr, y_tr, seed=SEED + fold_idx)

        pipe = estimator_fn()
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_va)

        macro_f1s.append(float(f1_score(y_va, preds, labels=list(CANONICAL_LABELS), average="macro", zero_division=0)))
        bal_accs.append(float(balanced_accuracy_score(y_va, preds)))
        rec_per_cls = recall_score(y_va, preds, labels=list(CANONICAL_LABELS), average=None, zero_division=0)
        pos_recalls.append(float(rec_per_cls[0]))
        mixed_recalls.append(float(rec_per_cls[2]))

    return {
        "cv_macro_f1_mean": round(float(np.mean(macro_f1s)), 6),
        "cv_macro_f1_std": round(float(np.std(macro_f1s)), 6),
        "cv_balanced_acc_mean": round(float(np.mean(bal_accs)), 6),
        "cv_pos_recall_mean": round(float(np.mean(pos_recalls)), 6),
        "cv_mixed_recall_mean": round(float(np.mean(mixed_recalls)), 6),
    }


def _evaluate_on_validation(
    model_key: str,
    model_label: str,
    pipe: Pipeline,
    X_val: np.ndarray,
    y_val: np.ndarray,
    fit_duration_s: float,
    artifact_dir: pathlib.Path,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Score fitted pipeline on frozen validation.csv and verify persistence round-trip."""
    # Batch latency
    t0 = time.perf_counter()
    preds = pipe.predict(X_val)
    batch_ms = (time.perf_counter() - t0) * 1000.0

    # Single-sample latency across first 200 validation samples for realistic interactive timing
    sample_n = min(200, len(X_val))
    t_s0 = time.perf_counter()
    for i in range(sample_n):
        _ = pipe.predict([X_val[i]])
    single_mean_ms = ((time.perf_counter() - t_s0) * 1000.0) / sample_n

    cm = confusion_matrix(y_val, preds, labels=list(CANONICAL_LABELS))
    cls_rep = classification_report(
        y_val,
        preds,
        labels=list(CANONICAL_LABELS),
        output_dict=True,
        zero_division=0,
    )

    per_class = {
        lbl: {
            "precision": round(float(cls_rep[lbl]["precision"]), 6),
            "recall": round(float(cls_rep[lbl]["recall"]), 6),
            "f1": round(float(cls_rep[lbl]["f1-score"]), 6),
            "support": int(cls_rep[lbl]["support"]),
        }
        for lbl in CANONICAL_LABELS
    }

    # Check scores before serialization
    clf = pipe.named_steps["clf"]
    if hasattr(pipe, "predict_proba"):
        raw_scores = pipe.predict_proba(X_val)
        score_type = "predict_proba"
    elif hasattr(pipe, "decision_function"):
        raw_scores = pipe.decision_function(X_val)
        score_type = "decision_function"
    else:
        raw_scores = None
        score_type = "none"

    # Save and reload persistence verification
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "pipeline.joblib"
    joblib.dump(pipe, model_path, compress=3)
    reloaded = joblib.load(model_path)
    reloaded_preds = reloaded.predict(X_val)
    assert np.array_equal(preds, reloaded_preds), f"Persistence mismatch for {model_key}!"
    if raw_scores is not None:
        reloaded_scores = (
            reloaded.predict_proba(X_val)
            if score_type == "predict_proba"
            else reloaded.decision_function(X_val)
        )
        assert np.allclose(raw_scores, reloaded_scores, atol=1e-12)

    artifact_size_bytes = model_path.stat().st_size

    metrics = {
        "model_key": model_key,
        "model_name": model_label,
        "val_samples": int(len(y_val)),
        "accuracy": round(float(accuracy_score(y_val, preds)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_val, preds)), 6),
        "macro_precision": round(float(precision_score(y_val, preds, labels=list(CANONICAL_LABELS), average="macro", zero_division=0)), 6),
        "macro_recall": round(float(recall_score(y_val, preds, labels=list(CANONICAL_LABELS), average="macro", zero_division=0)), 6),
        "macro_f1": round(float(f1_score(y_val, preds, labels=list(CANONICAL_LABELS), average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_val, preds, labels=list(CANONICAL_LABELS), average="weighted", zero_division=0)), 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "score_type": score_type,
        "train_duration_s": round(fit_duration_s, 4),
        "val_batch_latency_ms": round(batch_ms, 2),
        "val_single_mean_latency_ms": round(single_mean_ms, 4),
        "artifact_size_bytes": int(artifact_size_bytes),
        "artifact_size_mb": round(artifact_size_bytes / (1024 * 1024), 4),
        "persistence_verified": True,
    }
    return metrics, preds, cm


def _plot_confusion_matrices(eval_results: List[Dict[str, Any]]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, res in zip(axes.flat, eval_results):
        cm = np.array(res["confusion_matrix"])
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        annot = np.empty_like(cm, dtype=object)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                annot[r, c] = f"{cm[r, c]}\n({100 * cm_norm[r, c]:.1f}%)"
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            xticklabels=list(CANONICAL_LABELS),
            yticklabels=list(CANONICAL_LABELS),
            cbar=False,
            ax=ax,
        )
        ax.set_title(f"{res['model_name']}\nMacro F1={res['macro_f1']:.4f} | BalAcc={res['balanced_accuracy']:.4f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrices_validation.png", dpi=180)
    plt.close(fig)


def _plot_model_comparison(eval_results: List[Dict[str, Any]]) -> None:
    rows = []
    for res in eval_results:
        for metric_key, metric_label in (
            ("macro_f1", "Macro F1"),
            ("balanced_accuracy", "Balanced Accuracy"),
            ("accuracy", "Accuracy"),
            ("weighted_f1", "Weighted F1"),
        ):
            rows.append(
                {"model": res["model_name"], "metric": metric_label, "score": res[metric_key]}
            )
    df_p = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    sns.barplot(data=df_p, x="model", y="score", hue="metric", ax=ax)
    ax.set_title("Classical Sentiment Classifiers — Validation Comparison (ASTD)")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_ylim(0, 1.05)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.xticks(rotation=10, ha="right")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "model_comparison_validation.png", dpi=180)
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Tahoma", "Arial", "DejaVu Sans"]
    sns.set_theme(style="whitegrid", font="Tahoma")

    df_train = pd.read_csv(SPLITS_DIR / "train.csv", keep_default_na=False)
    df_val = pd.read_csv(SPLITS_DIR / "validation.csv", keep_default_na=False)

    X_train = df_train["sentiment_text"].to_numpy()
    y_train = df_train["canonical_label"].to_numpy()
    groups_train = df_train["group_id"].to_numpy()

    X_val = df_val["sentiment_text"].to_numpy()
    y_val = df_val["canonical_label"].to_numpy()

    # Controlled hyperparameter experiments inside train-only 5-fold StratifiedGroupKFold
    cv_experiments: List[Dict[str, Any]] = []

    def record_cv(family: str, name: str, params: Dict[str, Any], builder, oversample: bool = False) -> Dict[str, Any]:
        stats = _run_group_cv(X_train, y_train, groups_train, builder, oversample_train_only=oversample)
        entry = {
            "family": family,
            "config_name": name,
            "params": params,
            "oversample_train_only": oversample,
            **stats,
        }
        cv_experiments.append(entry)
        print(
            f"[CV] {family:18s} | {name:32s} | macro_f1={stats['cv_macro_f1_mean']:.4f}±{stats['cv_macro_f1_std']:.4f} "
            f"| bal_acc={stats['cv_balanced_acc_mean']:.4f} | mixed_rec={stats['cv_mixed_recall_mean']:.4f}",
            flush=True,
        )
        return entry

    # Baseline 0: Majority class
    record_cv(
        "majority_baseline",
        "dummy_most_frequent",
        {"strategy": "most_frequent"},
        lambda: Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]),
    )

    # Model 1: Multinomial Naive Bayes
    mnb_candidates = []
    for feat_mode in ("word", "word_char"):
        for alpha in (0.1, 0.5, 1.0):
            for fit_prior, oversample in ((True, False), (False, False), (True, True)):
                mnb_candidates.append(
                    (
                        f"mnb_{feat_mode}_a{alpha}_fp{fit_prior}_os{oversample}",
                        {"feature_mode": feat_mode, "alpha": alpha, "fit_prior": fit_prior},
                        (lambda fm=feat_mode, a=alpha, fp=fit_prior: Pipeline([
                            ("vec", _make_vectorizer(fm)),
                            ("clf", MultinomialNB(alpha=a, fit_prior=fp)),
                        ])),
                        oversample,
                    )
                )
    for cname, prm, bld, osamp in mnb_candidates:
        record_cv("naive_bayes", cname, prm, bld, oversample=osamp)

    # Model 2: Logistic Regression
    lr_candidates = []
    for feat_mode in ("word", "char", "word_char"):
        for c_val in (0.5, 1.0, 2.0, 5.0):
            for cw in (None, "balanced"):
                lr_candidates.append(
                    (
                        f"lr_{feat_mode}_C{c_val}_cw{cw}",
                        {"feature_mode": feat_mode, "C": c_val, "class_weight": cw, "max_iter": 1000},
                        (lambda fm=feat_mode, c=c_val, w=cw: Pipeline([
                            ("vec", _make_vectorizer(fm)),
                            ("clf", LogisticRegression(C=c, class_weight=w, max_iter=1000, random_state=SEED)),
                        ])),
                        False,
                    )
                )
    for cname, prm, bld, osamp in lr_candidates:
        record_cv("logistic_regression", cname, prm, bld, oversample=osamp)

    # Model 3: Linear SVM
    svm_candidates = []
    for feat_mode in ("word", "char", "word_char"):
        for c_val in (0.1, 0.25, 0.5, 1.0, 2.0):
            for cw in (None, "balanced"):
                svm_candidates.append(
                    (
                        f"svm_{feat_mode}_C{c_val}_cw{cw}",
                        {"feature_mode": feat_mode, "C": c_val, "class_weight": cw, "max_iter": 3000},
                        (lambda fm=feat_mode, c=c_val, w=cw: Pipeline([
                            ("vec", _make_vectorizer(fm)),
                            ("clf", LinearSVC(C=c, class_weight=w, max_iter=3000, random_state=SEED)),
                        ])),
                        False,
                    )
                )
    for cname, prm, bld, osamp in svm_candidates:
        record_cv("linear_svm", cname, prm, bld, oversample=osamp)

    # Select best config per family strictly by CV mean Macro F1
    best_by_family: Dict[str, Dict[str, Any]] = {}
    for fam in ("majority_baseline", "naive_bayes", "logistic_regression", "linear_svm"):
        fam_exps = [e for e in cv_experiments if e["family"] == fam]
        best_by_family[fam] = max(fam_exps, key=lambda e: e["cv_macro_f1_mean"])

    # Fit best config per family on full train.csv and evaluate once on validation.csv
    def _build_from_entry(entry: Dict[str, Any]) -> Pipeline:
        fam = entry["family"]
        p = entry["params"]
        if fam == "majority_baseline":
            return Pipeline([("clf", DummyClassifier(strategy="most_frequent"))])
        if fam == "naive_bayes":
            return Pipeline([
                ("vec", _make_vectorizer(p["feature_mode"])),
                ("clf", MultinomialNB(alpha=p["alpha"], fit_prior=p["fit_prior"])),
            ])
        if fam == "logistic_regression":
            return Pipeline([
                ("vec", _make_vectorizer(p["feature_mode"])),
                ("clf", LogisticRegression(C=p["C"], class_weight=p["class_weight"], max_iter=p["max_iter"], random_state=SEED)),
            ])
        if fam == "linear_svm":
            return Pipeline([
                ("vec", _make_vectorizer(p["feature_mode"])),
                ("clf", LinearSVC(C=p["C"], class_weight=p["class_weight"], max_iter=p["max_iter"], random_state=SEED)),
            ])
        raise ValueError(fam)

    family_display = {
        "majority_baseline": "Majority Baseline",
        "naive_bayes": "Multinomial Naive Bayes",
        "logistic_regression": "Logistic Regression",
        "linear_svm": "Linear SVM",
    }

    eval_results: List[Dict[str, Any]] = []
    val_predictions_by_family: Dict[str, np.ndarray] = {}
    fitted_pipes: Dict[str, Pipeline] = {}

    env_versions = {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }

    for fam in ("majority_baseline", "naive_bayes", "logistic_regression", "linear_svm"):
        best_entry = best_by_family[fam]
        pipe = _build_from_entry(best_entry)
        X_fit, y_fit = X_train, y_train
        if best_entry["oversample_train_only"]:
            X_fit, y_fit = _oversample_training_fold(X_train, y_train, seed=SEED)

        t_fit0 = time.perf_counter()
        pipe.fit(X_fit, y_fit)
        fit_s = time.perf_counter() - t_fit0

        art_dir = MODELS_DIR / fam
        metrics, preds, _ = _evaluate_on_validation(
            model_key=fam,
            model_label=family_display[fam],
            pipe=pipe,
            X_val=X_val,
            y_val=y_val,
            fit_duration_s=fit_s,
            artifact_dir=art_dir,
        )
        metrics["selected_config_name"] = best_entry["config_name"]
        metrics["selected_params"] = best_entry["params"]
        metrics["oversample_train_only"] = best_entry["oversample_train_only"]
        metrics["cv_macro_f1_mean"] = best_entry["cv_macro_f1_mean"]
        metrics["cv_macro_f1_std"] = best_entry["cv_macro_f1_std"]

        # Persist full per-model metadata files
        (art_dir / "label_mapping.json").write_text(
            json.dumps({"canonical_labels": list(CANONICAL_LABELS)}, indent=2), encoding="utf-8"
        )
        (art_dir / "model_config.json").write_text(
            json.dumps(
                {
                    "model_key": fam,
                    "model_name": family_display[fam],
                    "config_name": best_entry["config_name"],
                    "params": best_entry["params"],
                    "oversample_train_only": best_entry["oversample_train_only"],
                    "random_seed": SEED,
                    "classes": list(pipe.classes_),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (art_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        (art_dir / "training_manifest.json").write_text(
            json.dumps(
                {
                    "train_samples_raw": int(len(X_train)),
                    "train_samples_fitted": int(len(X_fit)),
                    "val_samples": int(len(X_val)),
                    "random_seed": SEED,
                    "dependency_versions": env_versions,
                    "test_split_accessed": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        eval_results.append(metrics)
        val_predictions_by_family[fam] = preds
        fitted_pipes[fam] = pipe

    # Select winning trained classifier (excluding dummy baseline) primarily by validation Macro F1
    trained_evals = [e for e in eval_results if e["model_key"] != "majority_baseline"]
    selected_eval = max(
        trained_evals,
        key=lambda e: (e["macro_f1"], e["balanced_accuracy"], -e["val_single_mean_latency_ms"]),
    )
    selected_key = selected_eval["model_key"]
    selected_dir = MODELS_DIR / "selected"
    if selected_dir.exists():
        shutil.rmtree(selected_dir)
    shutil.copytree(MODELS_DIR / selected_key, selected_dir)

    # Save validation misclassifications for the selected model for failure analysis
    sel_preds = val_predictions_by_family[selected_key]
    mis_rows = []
    for row_idx, (raw_txt, sent_txt, gold, pred) in enumerate(
        zip(df_val["original_text"], df_val["sentiment_text"], y_val, sel_preds)
    ):
        if gold != pred:
            mis_rows.append(
                {
                    "val_index": row_idx,
                    "raw_row_id": int(df_val.iloc[row_idx]["raw_row_id"]),
                    "original_text": raw_txt,
                    "sentiment_text": sent_txt,
                    "true_label": gold,
                    "predicted_label": pred,
                }
            )
    pd.DataFrame(mis_rows).to_csv(
        RESULTS_DIR / "validation_misclassifications.csv", index=False, encoding="utf-8-sig"
    )

    # Save CSV & JSON comparisons
    flat_rows = []
    for res in eval_results:
        flat_rows.append(
            {
                "model_key": res["model_key"],
                "model_name": res["model_name"],
                "selected_config": res["selected_config_name"],
                "cv_macro_f1": res["cv_macro_f1_mean"],
                "accuracy": res["accuracy"],
                "balanced_accuracy": res["balanced_accuracy"],
                "macro_precision": res["macro_precision"],
                "macro_recall": res["macro_recall"],
                "macro_f1": res["macro_f1"],
                "weighted_f1": res["weighted_f1"],
                "pos_f1": res["per_class"]["POSITIVE"]["f1"],
                "neg_f1": res["per_class"]["NEGATIVE"]["f1"],
                "mixed_f1": res["per_class"]["MIXED"]["f1"],
                "obj_f1": res["per_class"]["OBJECTIVE"]["f1"],
                "train_duration_s": res["train_duration_s"],
                "single_latency_ms": res["val_single_mean_latency_ms"],
                "artifact_size_mb": res["artifact_size_mb"],
            }
        )
    pd.DataFrame(flat_rows).to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    comparison_payload = {
        "selected_model_key": selected_key,
        "selected_model_name": selected_eval["model_name"],
        "selection_criterion": "Primary: validation Macro F1; tie-break: balanced accuracy, latency",
        "dependency_versions": env_versions,
        "test_split_accessed": False,
        "models": eval_results,
    }
    (RESULTS_DIR / "model_comparison.json").write_text(
        json.dumps(comparison_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (RESULTS_DIR / "cv_experiments.json").write_text(
        json.dumps(cv_experiments, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Generate validation confusion matrices and model comparison plots
    _plot_confusion_matrices(eval_results)
    _plot_model_comparison(eval_results)

    print("\n=== VALIDATION MODEL COMPARISON COMPLETE ===")
    print(pd.DataFrame(flat_rows).to_string(index=False))
    print(f"\nSelected model: {selected_key} ({selected_eval['selected_config_name']}) -> {selected_dir}")


if __name__ == "__main__":
    main()
