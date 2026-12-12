"""Stage 3B: Final independent sentiment evaluation on locked data/splits/sentiment/test.csv (n=997)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sentiment.arabert_preprocessing import normalize_for_arabert_twitter
from src.sentiment.preprocessing import CANONICAL_LABELS, map_astd_label, normalize_for_sentiment
from src.sentiment.sentiment_classifier import assess_sentiment_uncertainty

OUT_DIR = PROJECT_ROOT / "results" / "final_evaluation"
TEST_CSV = PROJECT_ROOT / "data" / "splits" / "sentiment" / "test.csv"
SENT_TR_CFG = PROJECT_ROOT / "configs" / "sentiment_transformer.json"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1 - p) / n) + (z * z / (4 * n * n)))
    return round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def bootstrap_macro_f1_ci(
    y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = f1_score(y_true[idx], y_pred[idx], labels=list(CANONICAL_LABELS), average="macro", zero_division=0)
    return round(float(np.percentile(vals, 2.5)), 6), round(float(np.percentile(vals, 97.5)), 6)


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, Any]:
    ok_a = pred_a == y_true
    ok_b = pred_b == y_true
    n10 = int(np.sum(ok_a & ~ok_b))
    n01 = int(np.sum(~ok_a & ok_b))
    n_disc = n10 + n01
    if n_disc == 0:
        return {
            "n10_a_right_b_wrong": n10,
            "n01_b_right_a_wrong": n01,
            "chi2_cc": 0.0,
            "p_value": 1.0,
            "p_value_scientific": "1.0000e+00",
            "log10_p": 0.0,
        }
    chi2 = ((abs(n10 - n01) - 1.0) ** 2) / n_disc if n_disc > 0 else 0.0
    # Two-sided exact binomial when discordant pairs < 25; else exact chi2(df=1) survival = erfc(sqrt(chi2/2))
    if n_disc < 25:
        k = min(n10, n01)
        p_val = min(1.0, 2.0 * sum(math.comb(n_disc, i) * (0.5**n_disc) for i in range(k + 1)))
    else:
        p_val = math.erfc(math.sqrt(chi2 / 2.0))
    if p_val > 0.0:
        log10_p = math.log10(p_val)
        p_sci = f"{p_val:.4e}"
    else:
        z = math.sqrt(chi2 / 2.0)
        log10_p = (-z * z - 0.5 * math.log(math.pi) - math.log(z)) / math.log(10.0)
        p_sci = f"10^({log10_p:.2f})"
    return {
        "n10_a_right_b_wrong": n10,
        "n01_b_right_a_wrong": n01,
        "chi2_cc": round(float(chi2), 6),
        "p_value": float(p_val),
        "p_value_scientific": p_sci,
        "log10_p": round(float(log10_p), 4),
    }


def compute_ece(y_true_idx: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    correct = (pred == y_true_idx).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / len(y_true_idx)) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return round(float(ece), 6)


def compute_multiclass_brier(y_true_idx: np.ndarray, probs: np.ndarray) -> float:
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_true_idx)), y_true_idx] = 1.0
    return round(float(np.mean(np.sum((probs - onehot) ** 2, axis=1))), 6)


def eval_predictions_bundle(
    name: str,
    y_true: List[str],
    y_pred: List[str],
    score_type: str,
    scores_matrix: Optional[np.ndarray],
    labels_order: Tuple[str, ...] = CANONICAL_LABELS,
    latency_total_ms: float = 0.0,
) -> Dict[str, Any]:
    yt = np.array(y_true)
    yp = np.array(y_pred)
    n = len(y_true)
    acc = float(accuracy_score(yt, yp))
    bacc = float(balanced_accuracy_score(yt, yp))
    acc_ci = wilson_ci(int(np.sum(yt == yp)), n)
    f1_ci = bootstrap_macro_f1_ci(yt, yp, n_boot=1000, seed=42)
    rep = classification_report(yt, yp, labels=list(labels_order), output_dict=True, zero_division=0)
    cm = confusion_matrix(yt, yp, labels=list(labels_order))

    out: Dict[str, Any] = {
        "model": name,
        "n": n,
        "score_type": score_type,
        "accuracy": round(acc, 6),
        "accuracy_95_wilson_ci": list(acc_ci),
        "balanced_accuracy": round(bacc, 6),
        "macro_precision": round(float(precision_score(yt, yp, labels=list(labels_order), average="macro", zero_division=0)), 6),
        "macro_recall": round(float(recall_score(yt, yp, labels=list(labels_order), average="macro", zero_division=0)), 6),
        "macro_f1": round(float(f1_score(yt, yp, labels=list(labels_order), average="macro", zero_division=0)), 6),
        "macro_f1_95_bootstrap_ci": list(f1_ci),
        "weighted_precision": round(float(precision_score(yt, yp, labels=list(labels_order), average="weighted", zero_division=0)), 6),
        "weighted_recall": round(float(recall_score(yt, yp, labels=list(labels_order), average="weighted", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(yt, yp, labels=list(labels_order), average="weighted", zero_division=0)), 6),
        "per_class": {
            lbl: {
                "precision": round(float(rep[lbl]["precision"]), 6),
                "recall": round(float(rep[lbl]["recall"]), 6),
                "f1": round(float(rep[lbl]["f1-score"]), 6),
                "support": int(rep[lbl]["support"]),
            }
            for lbl in labels_order
        },
        "confusion_matrix": {"labels": list(labels_order), "matrix": cm.tolist()},
        "predicted_distribution": {lbl: int(np.sum(yp == lbl)) for lbl in labels_order},
        "total_eval_latency_ms": round(latency_total_ms, 2),
        "mean_latency_ms_per_sample": round(latency_total_ms / max(n, 1), 4),
    }

    if scores_matrix is not None and score_type in {"softmax_probability", "predict_proba"}:
        lbl2id = {lbl: i for i, lbl in enumerate(labels_order)}
        y_idx = np.array([lbl2id[y] for y in y_true])
        clipped = np.clip(scores_matrix, 1e-12, 1.0)
        clipped = clipped / np.sum(clipped, axis=1, keepdims=True)
        out["ece_10bins"] = compute_ece(y_idx, clipped, n_bins=10)
        out["multiclass_brier"] = compute_multiclass_brier(y_idx, clipped)
        out["nll"] = round(float(log_loss(y_idx, clipped, labels=list(range(len(labels_order))))), 6)
    return out


def run_classical(model_dir: Path, norm_texts: List[str]) -> Tuple[List[str], str, np.ndarray, float]:
    pipe = joblib.load(model_dir / "pipeline.joblib")
    t0 = time.perf_counter()
    preds = [str(x) for x in pipe.predict(norm_texts)]
    if hasattr(pipe, "predict_proba"):
        probs = np.asarray(pipe.predict_proba(norm_texts), dtype=np.float64)
        classes = [str(c) for c in pipe.classes_]
        order = [classes.index(lbl) for lbl in CANONICAL_LABELS]
        mat = probs[:, order]
        stype = "predict_proba"
    elif hasattr(pipe, "decision_function"):
        dec = np.asarray(pipe.decision_function(norm_texts), dtype=np.float64)
        classes = [str(c) for c in pipe.classes_]
        order = [classes.index(lbl) for lbl in CANONICAL_LABELS]
        mat = dec[:, order]
        stype = "decision_function"
    else:
        mat = np.zeros((len(norm_texts), len(CANONICAL_LABELS)), dtype=np.float64)
        for i, p in enumerate(preds):
            mat[i, CANONICAL_LABELS.index(p)] = 1.0
        stype = "one_hot_majority"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return preds, stype, mat, elapsed_ms


def run_transformer(
    model_dir: Path, raw_texts: List[str], device_str: str = "cuda", batch_size: int = 32
) -> Tuple[List[str], np.ndarray, np.ndarray, float]:
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), local_files_only=True, use_safetensors=True, trust_remote_code=False
    )
    dev = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    model.to(dev)
    model.eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    order = [int(k) for lbl in CANONICAL_LABELS for k, v in id2label.items() if v == lbl]

    prepped = [normalize_for_arabert_twitter(t) for t in raw_texts]
    all_logits: List[np.ndarray] = []
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(prepped), batch_size):
            enc = tok(prepped[i : i + batch_size], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
            logits = model(**enc).logits.detach().cpu().numpy()
            all_logits.append(logits[:, order])
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logits_mat = np.vstack(all_logits)
    ex = np.exp(logits_mat - np.max(logits_mat, axis=1, keepdims=True))
    probs_mat = ex / np.sum(ex, axis=1, keepdims=True)
    preds = [CANONICAL_LABELS[int(idx)] for idx in np.argmax(probs_mat, axis=1)]
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds, probs_mat, logits_mat, elapsed_ms


def compute_uncertainty_metrics(
    y_true: List[str],
    y_pred: List[str],
    score_type: str,
    scores_matrix: np.ndarray,
    *,
    min_max_prob: float,
    min_margin: float,
    min_decision_margin: float,
) -> Dict[str, Any]:
    statuses: List[str] = []
    margins: List[float] = []
    top1s: List[float] = []
    entropies: List[Optional[float]] = []

    for row in scores_matrix:
        cs = {lbl: float(row[j]) for j, lbl in enumerate(CANONICAL_LABELS)}
        st, t1, marg, ent, _ = assess_sentiment_uncertainty(
            cs,
            score_type,
            min_max_prob=min_max_prob,
            min_margin=min_margin,
            min_decision_margin=min_decision_margin,
        )
        statuses.append(st)
        top1s.append(t1)
        margins.append(marg)
        entropies.append(ent)

    n = len(y_true)
    acc_idx = [i for i, st in enumerate(statuses) if st == "confident"]
    rej_idx = [i for i, st in enumerate(statuses) if st == "uncertain"]
    acc_correct = sum(1 for i in acc_idx if y_pred[i] == y_true[i])
    acc_incorrect = sum(1 for i in acc_idx if y_pred[i] != y_true[i])
    rej_correct = sum(1 for i in rej_idx if y_pred[i] == y_true[i])
    rej_incorrect = sum(1 for i in rej_idx if y_pred[i] != y_true[i])
    mixed_acc_correct = sum(1 for i in acc_idx if y_true[i] == "MIXED" and y_pred[i] == "MIXED")
    mixed_acc_total = sum(1 for i in acc_idx if y_true[i] == "MIXED")

    per_class: Dict[str, Any] = {}
    for lbl in CANONICAL_LABELS:
        cls_idx = [i for i, y in enumerate(y_true) if y == lbl]
        cls_rej = [i for i in cls_idx if statuses[i] == "uncertain"]
        cls_acc = [i for i in cls_idx if statuses[i] == "confident"]
        cls_acc_ok = sum(1 for i in cls_acc if y_pred[i] == lbl)
        per_class[lbl] = {
            "support": len(cls_idx),
            "rejected_count": len(cls_rej),
            "rejection_rate": round(len(cls_rej) / max(len(cls_idx), 1), 6),
            "accepted_count": len(cls_acc),
            "accepted_correct": cls_acc_ok,
            "accepted_accuracy": round(cls_acc_ok / max(len(cls_acc), 1), 6),
        }

    return {
        "n_total": n,
        "min_max_prob": min_max_prob,
        "min_margin": min_margin,
        "accepted_count": len(acc_idx),
        "uncertain_count": len(rej_idx),
        "coverage": round(len(acc_idx) / max(n, 1), 6),
        "uncertain_rate": round(len(rej_idx) / max(n, 1), 6),
        "full_test_accuracy": round(sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(n, 1), 6),
        "accepted_accuracy": round(acc_correct / max(len(acc_idx), 1), 6),
        "selective_gain_pct_pts": round((acc_correct / max(len(acc_idx), 1) - sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(n, 1)) * 100.0, 2),
        "accepted_correct_count": acc_correct,
        "accepted_incorrect_count": acc_incorrect,
        "rejected_correct_count": rej_correct,
        "rejected_incorrect_count": rej_incorrect,
        "effective_correct_if_uncertain_is_error": round(acc_correct / max(n, 1), 6),
        "mixed_accepted_precision_numerator": mixed_acc_correct,
        "mixed_accepted_support": mixed_acc_total,
        "per_class": per_class,
        "statuses": statuses,
        "top1_scores": top1s,
        "margins": margins,
        "entropies": entropies,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TEST_CSV, keep_default_na=False)
    assert len(df) == 997
    y_true = [map_astd_label(x) for x in df["original_label"]]
    raw_texts = df["original_text"].tolist()
    cls_texts = [normalize_for_sentiment(t, split_hashtags=True) for t in raw_texts]

    cfg = json.loads(SENT_TR_CFG.read_text(encoding="utf-8"))
    pol = cfg["inference"]["uncertainty_policy"]

    model_results: Dict[str, Any] = {}
    preds_map: Dict[str, List[str]] = {}
    probs_map: Dict[str, np.ndarray] = {}

    classical_specs = [
        ("majority_baseline", PROJECT_ROOT / "models/sentiment/majority_baseline"),
        ("naive_bayes", PROJECT_ROOT / "models/sentiment/naive_bayes"),
        ("logistic_regression", PROJECT_ROOT / "models/sentiment/logistic_regression"),
        ("linear_svm", PROJECT_ROOT / "models/sentiment/linear_svm"),
    ]
    for m_name, m_dir in classical_specs:
        preds, stype, mat, ms = run_classical(m_dir, cls_texts)
        preds_map[m_name] = preds
        probs_map[m_name] = mat
        model_results[m_name] = eval_predictions_bundle(m_name, y_true, preds, stype, mat, latency_total_ms=ms)

    tr_specs = [
        ("exp_a_standard_ce", PROJECT_ROOT / "checkpoints/sentiment/exp_a_standard_ce/best"),
        ("exp_b_weighted_ce_selected", PROJECT_ROOT / "models/sentiment/arabert_twitter"),
    ]
    logits_map: Dict[str, np.ndarray] = {}
    for m_name, m_dir in tr_specs:
        preds, probs, logits, ms = run_transformer(m_dir, raw_texts, device_str="cuda", batch_size=32)
        preds_map[m_name] = preds
        probs_map[m_name] = probs
        logits_map[m_name] = logits
        model_results[m_name] = eval_predictions_bundle(m_name, y_true, preds, "softmax_probability", probs, latency_total_ms=ms)

    # Read-only check of validation-fitted OOF Temperature T=1.063 without refitting on test
    T = 1.063
    scaled_logits = logits_map["exp_b_weighted_ce_selected"] / T
    ex = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
    temp_probs = ex / np.sum(ex, axis=1, keepdims=True)
    y_idx = np.array([CANONICAL_LABELS.index(y) for y in y_true])
    temp_scaled_read_only = {
        "temperature_frozen_from_val": T,
        "ece_10bins": compute_ece(y_idx, temp_probs, 10),
        "multiclass_brier": compute_multiclass_brier(y_idx, temp_probs),
        "nll": round(float(log_loss(y_idx, np.clip(temp_probs, 1e-12, 1.0))), 6),
    }

    # Significance tests
    yt_arr = np.array(y_true)
    significance = {
        "exp_b_vs_logistic_regression": mcnemar_test(yt_arr, np.array(preds_map["exp_b_weighted_ce_selected"]), np.array(preds_map["logistic_regression"])),
        "exp_b_vs_linear_svm": mcnemar_test(yt_arr, np.array(preds_map["exp_b_weighted_ce_selected"]), np.array(preds_map["linear_svm"])),
        "exp_b_vs_exp_a_standard_ce": mcnemar_test(yt_arr, np.array(preds_map["exp_b_weighted_ce_selected"]), np.array(preds_map["exp_a_standard_ce"])),
    }

    # Subgroup slices on test metadata
    subgroups: Dict[str, Any] = {}
    exp_b_p = np.array(preds_map["exp_b_weighted_ce_selected"])
    for col in ("has_negation", "has_contrast", "is_rt", "has_latin"):
        mask = df[col].astype(str).str.lower() == "true"
        if int(mask.sum()) > 0:
            sub_y = yt_arr[mask]
            sub_p = exp_b_p[mask]
            subgroups[f"{col}_true"] = {
                "n": int(mask.sum()),
                "accuracy": round(float(accuracy_score(sub_y, sub_p)), 6),
                "macro_f1": round(float(f1_score(sub_y, sub_p, labels=list(CANONICAL_LABELS), average="macro", zero_division=0)), 6),
            }
    emoji_mask = df["emoji_count"].astype(int) > 0
    if int(emoji_mask.sum()) > 0:
        subgroups["has_emoji_true"] = {
            "n": int(emoji_mask.sum()),
            "accuracy": round(float(accuracy_score(yt_arr[emoji_mask], exp_b_p[emoji_mask])), 6),
            "macro_f1": round(float(f1_score(yt_arr[emoji_mask], exp_b_p[emoji_mask], labels=list(CANONICAL_LABELS), average="macro", zero_division=0)), 6),
        }

    # Uncertainty policy evaluation (frozen thresholds) + risk-coverage grid on frozen exp_b
    rel_exp_b = compute_uncertainty_metrics(
        y_true,
        preds_map["exp_b_weighted_ce_selected"],
        "softmax_probability",
        probs_map["exp_b_weighted_ce_selected"],
        min_max_prob=float(pol["min_max_prob"]),
        min_margin=float(pol["min_margin"]),
        min_decision_margin=float(pol["min_decision_margin"]),
    )
    rel_exp_b_temp = compute_uncertainty_metrics(
        y_true,
        preds_map["exp_b_weighted_ce_selected"],
        "softmax_probability",
        temp_probs,
        min_max_prob=float(pol["min_max_prob"]),
        min_margin=float(pol["min_margin"]),
        min_decision_margin=float(pol["min_decision_margin"]),
    )
    rel_exp_a = compute_uncertainty_metrics(
        y_true,
        preds_map["exp_a_standard_ce"],
        "softmax_probability",
        probs_map["exp_a_standard_ce"],
        min_max_prob=float(pol["min_max_prob"]),
        min_margin=float(pol["min_margin"]),
        min_decision_margin=float(pol["min_decision_margin"]),
    )
    rel_lr = compute_uncertainty_metrics(
        y_true,
        preds_map["logistic_regression"],
        "predict_proba",
        probs_map["logistic_regression"],
        min_max_prob=float(pol["min_max_prob"]),
        min_margin=float(pol["min_margin"]),
        min_decision_margin=float(pol["min_decision_margin"]),
    )

    risk_coverage_grid: List[Dict[str, Any]] = []
    for mp, mm in [(0.0, 0.0), (0.45, 0.10), (0.50, 0.12), (0.55, 0.15), (0.60, 0.20), (0.70, 0.30), (0.80, 0.50)]:
        r = compute_uncertainty_metrics(
            y_true,
            preds_map["exp_b_weighted_ce_selected"],
            "softmax_probability",
            probs_map["exp_b_weighted_ce_selected"],
            min_max_prob=mp,
            min_margin=mm,
            min_decision_margin=0.25,
        )
        risk_coverage_grid.append(
            {
                "min_max_prob": mp,
                "min_margin": mm,
                "coverage": r["coverage"],
                "uncertain_rate": r["uncertain_rate"],
                "accepted_accuracy": r["accepted_accuracy"],
                "accepted_incorrect_count": r["accepted_incorrect_count"],
                "rejected_correct_count": r["rejected_correct_count"],
                "mixed_rejection_rate": r["per_class"]["MIXED"]["rejection_rate"],
            }
        )

    # Save predictions CSV
    pred_df = pd.DataFrame(
        {
            "raw_row_id": df["raw_row_id"],
            "original_text": df["original_text"],
            "original_label": df["original_label"],
            "canonical_label": y_true,
            "has_negation": df["has_negation"],
            "has_contrast": df["has_contrast"],
            "pred_majority": preds_map["majority_baseline"],
            "pred_naive_bayes": preds_map["naive_bayes"],
            "pred_logistic_regression": preds_map["logistic_regression"],
            "pred_linear_svm": preds_map["linear_svm"],
            "pred_exp_a_standard_ce": preds_map["exp_a_standard_ce"],
            "pred_exp_b_weighted_ce": preds_map["exp_b_weighted_ce_selected"],
            "exp_b_status": rel_exp_b["statuses"],
            "exp_b_top1_score": rel_exp_b["top1_scores"],
            "exp_b_margin": rel_exp_b["margins"],
            "exp_b_entropy": rel_exp_b["entropies"],
            "exp_b_prob_POSITIVE": probs_map["exp_b_weighted_ce_selected"][:, 0].round(6),
            "exp_b_prob_NEGATIVE": probs_map["exp_b_weighted_ce_selected"][:, 1].round(6),
            "exp_b_prob_MIXED": probs_map["exp_b_weighted_ce_selected"][:, 2].round(6),
            "exp_b_prob_OBJECTIVE": probs_map["exp_b_weighted_ce_selected"][:, 3].round(6),
        }
    )
    pred_df.to_csv(OUT_DIR / "sentiment_test_predictions.csv", index=False, encoding="utf-8-sig")

    now_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    metrics_payload = {
        "evaluated_utc": now_utc,
        "dataset": "data/splits/sentiment/test.csv",
        "n_samples": len(y_true),
        "selected_model": "exp_b_weighted_ce_selected (models/sentiment/arabert_twitter)",
        "models": model_results,
        "temperature_scaling_read_only": temp_scaled_read_only,
        "paired_significance_mcnemar": significance,
        "selected_model_subgroups": subgroups,
    }
    (OUT_DIR / "sentiment_test_metrics.json").write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Strip per-row arrays from summary reliability JSON
    for d in (rel_exp_b, rel_exp_b_temp, rel_exp_a, rel_lr):
        for k in ("statuses", "top1_scores", "margins", "entropies"):
            d.pop(k, None)

    rel_payload = {
        "evaluated_utc": now_utc,
        "frozen_policy": pol,
        "exp_b_weighted_ce_raw_softmax": rel_exp_b,
        "exp_b_weighted_ce_oof_temp_1_063": rel_exp_b_temp,
        "exp_a_standard_ce_raw_softmax": rel_exp_a,
        "logistic_regression_predict_proba": rel_lr,
        "risk_coverage_curve_exp_b": risk_coverage_grid,
    }
    (OUT_DIR / "sentiment_reliability_metrics.json").write_text(json.dumps(rel_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        "SENTIMENT_TEST_OK",
        "exp_b_acc=", model_results["exp_b_weighted_ce_selected"]["accuracy"],
        "exp_b_mf1=", model_results["exp_b_weighted_ce_selected"]["macro_f1"],
        "mixed_f1=", model_results["exp_b_weighted_ce_selected"]["per_class"]["MIXED"]["f1"],
        "cov=", rel_exp_b["coverage"],
        "acc_cov=", rel_exp_b["accepted_accuracy"],
    )


if __name__ == "__main__":
    main()
