"""Stage 3C: Final independent intent evaluation on locked official MASSIVE ar-SA test.parquet (n=2,974)."""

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

from src.intent.preprocessing import make_intent_dedup_keys, normalize_for_intent_arabert, normalize_for_intent_classical
from src.intent.scope_evaluator import assess_intent_scope
from src.intent.taxonomy import ID_TO_INTENT, ID_TO_SCENARIO, INTENT_METADATA, MASSIVE_INTENTS, MASSIVE_SCENARIOS

OUT_DIR = PROJECT_ROOT / "results" / "final_evaluation"
TEST_PARQUET = PROJECT_ROOT / "data" / "splits" / "intent" / "test.parquet"
TRAIN_CSV = PROJECT_ROOT / "data" / "splits" / "intent" / "train.csv"
VAL_CSV = PROJECT_ROOT / "data" / "splits" / "intent" / "validation.csv"
INTENT_CFG = PROJECT_ROOT / "configs" / "intent.json"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1 - p) / n) + (z * z / (4 * n * n)))
    return round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def bootstrap_ci_intent(
    y_true: np.ndarray, y_pred: np.ndarray, supported_labels: List[str], n_boot: int = 1000, seed: int = 42
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = f1_score(y_true[idx], y_pred[idx], labels=supported_labels, average="macro", zero_division=0)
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
    chi2 = ((abs(n10 - n01) - 1.0) ** 2) / n_disc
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


def _eval_slice(
    name: str,
    y_true: List[str],
    y_pred: List[str],
    scores_mat: Optional[np.ndarray],
    score_type: str,
    supported_labels: List[str],
    latency_ms: float = 0.0,
) -> Dict[str, Any]:
    yt = np.array(y_true)
    yp = np.array(y_pred)
    n = len(y_true)
    acc = float(accuracy_score(yt, yp))
    acc_ci = wilson_ci(int(np.sum(yt == yp)), n)

    # Metrics computed separately over test-supported classes vs all 60 official classes
    macro_p_sup = float(precision_score(yt, yp, labels=supported_labels, average="macro", zero_division=0))
    macro_r_sup = float(recall_score(yt, yp, labels=supported_labels, average="macro", zero_division=0))
    macro_f1_sup = float(f1_score(yt, yp, labels=supported_labels, average="macro", zero_division=0))
    macro_f1_all60 = float(f1_score(yt, yp, labels=list(MASSIVE_INTENTS), average="macro", zero_division=0))
    bacc_sup = float(recall_score(yt, yp, labels=supported_labels, average="macro", zero_division=0))
    wf1 = float(f1_score(yt, yp, labels=list(MASSIVE_INTENTS), average="weighted", zero_division=0))

    top3_acc: Optional[float] = None
    if scores_mat is not None and score_type in {"softmax_probability", "predict_proba", "decision_function"}:
        lbl2idx = {lbl: i for i, lbl in enumerate(MASSIVE_INTENTS)}
        top3_hits = 0
        top3_idx = np.argsort(-scores_mat, axis=1)[:, :3]
        for row_idx, gold in enumerate(y_true):
            if lbl2idx[gold] in top3_idx[row_idx]:
                top3_hits += 1
        top3_acc = round(top3_hits / max(n, 1), 6)

    return {
        "model": name,
        "n": n,
        "supported_classes_in_slice": len(supported_labels),
        "official_classes_total": len(MASSIVE_INTENTS),
        "top1_accuracy": round(acc, 6),
        "top1_accuracy_95_wilson_ci": list(acc_ci),
        "top3_accuracy": top3_acc,
        "balanced_accuracy_supported": round(bacc_sup, 6),
        "macro_precision_supported": round(macro_p_sup, 6),
        "macro_recall_supported": round(macro_r_sup, 6),
        "macro_f1_supported": round(macro_f1_sup, 6),
        "macro_f1_all_60": round(macro_f1_all60, 6),
        "weighted_f1": round(wf1, 6),
        "total_eval_latency_ms": round(latency_ms, 2),
        "mean_latency_ms_per_sample": round(latency_ms / max(n, 1), 4),
    }


def _map_class_label(c: Any) -> str:
    s = str(c).strip()
    if s.isdigit():
        return ID_TO_INTENT[int(s)]
    return s


def _eval_classical(model_dir: Path, cls_texts: List[str]) -> Tuple[List[str], np.ndarray, str, float]:
    pipe = joblib.load(model_dir / "pipeline.joblib")
    t0 = time.perf_counter()
    preds = [_map_class_label(x) for x in pipe.predict(cls_texts)]
    classes = [_map_class_label(c) for c in pipe.classes_]
    class_idx_map = {c: i for i, c in enumerate(classes)}
    if hasattr(pipe, "predict_proba"):
        raw = np.asarray(pipe.predict_proba(cls_texts), dtype=np.float64)
        stype = "predict_proba"
    elif hasattr(pipe, "decision_function"):
        raw = np.asarray(pipe.decision_function(cls_texts), dtype=np.float64)
        stype = "decision_function"
    else:
        raw = None
        stype = "majority_class"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    mat = np.full((len(cls_texts), len(MASSIVE_INTENTS)), -1e9 if stype == "decision_function" else 0.0, dtype=np.float64)
    if raw is not None:
        for col_out, intent_name in enumerate(MASSIVE_INTENTS):
            if intent_name in class_idx_map:
                mat[:, col_out] = raw[:, class_idx_map[intent_name]]
    else:
        for r_i, p in enumerate(preds):
            mat[r_i, MASSIVE_INTENTS.index(p)] = 1.0
    return preds, mat, stype, elapsed_ms


def _eval_transformer(model_dir: Path, raw_texts: List[str], batch_size: int = 32) -> Tuple[List[str], np.ndarray, float]:
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), local_files_only=True, use_safetensors=True, trust_remote_code=False
    )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    model.eval()

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    order = [int(k) for lbl in MASSIVE_INTENTS for k, v in id2label.items() if v == lbl]

    prepped = [normalize_for_intent_arabert(t) for t in raw_texts]
    all_logits: List[np.ndarray] = []
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(prepped), batch_size):
            enc = tok(prepped[i : i + batch_size], padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev)
            logits = model(**enc).logits.detach().cpu().numpy()
            all_logits.append(logits[:, order])
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    lmat = np.vstack(all_logits)
    ex = np.exp(lmat - np.max(lmat, axis=1, keepdims=True))
    pmat = ex / np.sum(ex, axis=1, keepdims=True)
    preds = [MASSIVE_INTENTS[int(idx)] for idx in np.argmax(pmat, axis=1)]
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds, pmat, elapsed_ms


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    te = pd.read_parquet(TEST_PARQUET)
    assert len(te) == 2974
    raw_texts = [str(x) for x in te["utt"].tolist()]
    cls_texts = [normalize_for_intent_classical(t) for t in raw_texts]
    y_true = [ID_TO_INTENT[int(x)] for x in te["intent"].tolist()]
    scenarios_true = [ID_TO_SCENARIO[int(x)] for x in te["scenario"].tolist()]

    # Partition flags for official overlap disclosure (audit only, never modifies test set)
    tr_keys = {make_intent_dedup_keys(t)["intent_norm_key"] for t in pd.read_csv(TRAIN_CSV, keep_default_na=False)["original_text"]}
    va_keys = {make_intent_dedup_keys(t)["intent_norm_key"] for t in pd.read_csv(VAL_CSV, keep_default_na=False)["original_text"]}
    seen_keys = tr_keys | va_keys
    te_norm_keys = [make_intent_dedup_keys(t)["intent_norm_key"] for t in raw_texts]
    is_unseen = [k not in seen_keys for k in te_norm_keys]
    unseen_idx = [i for i, u in enumerate(is_unseen) if u]
    overlap_idx = [i for i, u in enumerate(is_unseen) if not u]

    supported_all = sorted(set(y_true))
    y_true_unseen = [y_true[i] for i in unseen_idx]
    supported_unseen = sorted(set(y_true_unseen))

    cfg = json.loads(INTENT_CFG.read_text(encoding="utf-8"))
    unc_pol = cfg["uncertainty_policy"]
    t_conf = float(unc_pol["transformer_confidence_threshold"])
    t_marg = float(unc_pol["transformer_margin_threshold"])

    models_summary: Dict[str, Any] = {}
    unseen_summary: Dict[str, Any] = {}
    overlap_summary: Dict[str, Any] = {}
    preds_map: Dict[str, List[str]] = {}
    mats_map: Dict[str, np.ndarray] = {}

    for m_name, m_dir in [
        ("majority_baseline", PROJECT_ROOT / "models/intent/majority_baseline"),
        ("naive_bayes", PROJECT_ROOT / "models/intent/naive_bayes"),
        ("logistic_regression_selected_classical", PROJECT_ROOT / "models/intent/logistic_regression"),
        ("linear_svm", PROJECT_ROOT / "models/intent/linear_svm"),
    ]:
        preds, mat, stype, ms = _eval_classical(m_dir, cls_texts)
        preds_map[m_name] = preds
        mats_map[m_name] = mat
        models_summary[m_name] = _eval_slice(m_name, y_true, preds, mat, stype, supported_all, ms)
        unseen_summary[m_name] = _eval_slice(m_name, y_true_unseen, [preds[i] for i in unseen_idx], mat[unseen_idx], stype, supported_unseen, 0.0)
        overlap_summary[m_name] = _eval_slice(m_name, [y_true[i] for i in overlap_idx], [preds[i] for i in overlap_idx], mat[overlap_idx], stype, sorted({y_true[i] for i in overlap_idx}), 0.0)

    tr_preds, tr_probs, tr_ms = _eval_transformer(PROJECT_ROOT / "models/intent/arabert_intent", raw_texts, batch_size=32)
    preds_map["arabert_intent_selected"] = tr_preds
    mats_map["arabert_intent_selected"] = tr_probs
    tr_full_res = _eval_slice("arabert_intent_selected", y_true, tr_preds, tr_probs, "softmax_probability", supported_all, tr_ms)
    tr_full_res["macro_f1_supported_95_bootstrap_ci"] = list(bootstrap_ci_intent(np.array(y_true), np.array(tr_preds), supported_all))
    tr_idx = np.array([MASSIVE_INTENTS.index(y) for y in y_true])
    tr_full_res["nll"] = round(float(log_loss(tr_idx, np.clip(tr_probs, 1e-12, 1.0), labels=list(range(len(MASSIVE_INTENTS))))), 6)
    models_summary["arabert_intent_selected"] = tr_full_res

    unseen_summary["arabert_intent_selected"] = _eval_slice(
        "arabert_intent_selected", y_true_unseen, [tr_preds[i] for i in unseen_idx], tr_probs[unseen_idx], "softmax_probability", supported_unseen
    )
    overlap_summary["arabert_intent_selected"] = _eval_slice(
        "arabert_intent_selected", [y_true[i] for i in overlap_idx], [tr_preds[i] for i in overlap_idx], tr_probs[overlap_idx], "softmax_probability", sorted({y_true[i] for i in overlap_idx})
    )

    # Full 60x60 confusion matrix, per-intent P/R/F1, scenario-level performance, and top confused pairs on selected AraBERT
    yt_arr = np.array(y_true)
    yp_arr = np.array(tr_preds)
    rep_all = classification_report(yt_arr, yp_arr, labels=list(MASSIVE_INTENTS), output_dict=True, zero_division=0)
    per_intent = {
        lbl: {
            "precision": round(float(rep_all[lbl]["precision"]), 6),
            "recall": round(float(rep_all[lbl]["recall"]), 6),
            "f1": round(float(rep_all[lbl]["f1-score"]), 6),
            "support": int(rep_all[lbl]["support"]),
        }
        for lbl in MASSIVE_INTENTS
    }
    cm60 = confusion_matrix(yt_arr, yp_arr, labels=list(MASSIVE_INTENTS))
    confused_pairs: List[Dict[str, Any]] = []
    for r_i, g_lbl in enumerate(MASSIVE_INTENTS):
        for c_i, p_lbl in enumerate(MASSIVE_INTENTS):
            if r_i != c_i and int(cm60[r_i, c_i]) > 0:
                confused_pairs.append({"gold": g_lbl, "predicted": p_lbl, "count": int(cm60[r_i, c_i])})
    confused_pairs.sort(key=lambda x: (-x["count"], x["gold"], x["predicted"]))

    # Scenario-level breakdown
    per_scenario: Dict[str, Any] = {}
    for sc in MASSIVE_SCENARIOS:
        sc_idx = [i for i, s in enumerate(scenarios_true) if s == sc]
        sc_acc = sum(1 for i in sc_idx if tr_preds[i] == y_true[i]) / max(len(sc_idx), 1)
        sc_f1 = f1_score([y_true[i] for i in sc_idx], [tr_preds[i] for i in sc_idx], average="weighted", zero_division=0) if sc_idx else 0.0
        per_scenario[sc] = {"support": len(sc_idx), "intent_top1_accuracy": round(sc_acc, 6), "weighted_f1": round(float(sc_f1), 6)}

    # Frozen confidence/margin status + ScopeEvaluator false-rejection audit on valid in-domain MASSIVE utterances
    pred_statuses: List[str] = []
    scope_statuses: List[str] = []
    actionable_flags: List[bool] = []
    top1_scores: List[float] = []
    margins: List[float] = []
    for i, row in enumerate(tr_probs):
        top3_indices = np.argsort(-row)[:3]
        top3_dicts = [
            {
                "intent": MASSIVE_INTENTS[int(idx)],
                "scenario": INTENT_METADATA[MASSIVE_INTENTS[int(idx)]].scenario,
                "score": float(row[int(idx)]),
            }
            for idx in top3_indices
        ]
        t1 = float(top3_dicts[0]["score"])
        t2 = float(top3_dicts[1]["score"])
        marg = round(t1 - t2, 6)
        top1_scores.append(round(t1, 6))
        margins.append(marg)
        if t1 < t_conf:
            p_status = "low_confidence"
        elif marg < t_marg:
            p_status = "ambiguous"
        else:
            p_status = "confident"
        pred_statuses.append(p_status)

        sc_res = assess_intent_scope(
            original_text=raw_texts[i],
            processed_text=raw_texts[i],
            detected_language="arabic",
            token_spans=[],
            top_intents=top3_dicts,
            score_type="softmax_probability",
            model_prediction_status=p_status,
            conf_threshold=t_conf,
            margin_threshold=t_marg,
        )
        scope_statuses.append(sc_res.scope_status)
        actionable_flags.append(bool(sc_res.is_actionable_candidate))

    n = len(y_true)
    acc_conf_idx = [i for i, st in enumerate(pred_statuses) if st == "confident"]
    low_conf_cnt = sum(1 for st in pred_statuses if st == "low_confidence")
    ambig_cnt = sum(1 for st in pred_statuses if st == "ambiguous")
    unc_cnt = low_conf_cnt + ambig_cnt
    acc_ok_cnt = sum(1 for i in acc_conf_idx if tr_preds[i] == y_true[i])

    # Scope distribution across valid MASSIVE queries (revealing false non-actionable / OOD rejection rates cleanly)
    scope_counts = {st: sum(1 for s in scope_statuses if s == st) for st in sorted(set(scope_statuses))}

    # Paired McNemar comparisons
    lr_p = np.array(preds_map["logistic_regression_selected_classical"])
    svm_p = np.array(preds_map["linear_svm"])
    significance = {
        "arabert_vs_logistic_regression": mcnemar_test(yt_arr, yp_arr, lr_p),
        "arabert_vs_linear_svm": mcnemar_test(yt_arr, yp_arr, svm_p),
        "arabert_vs_logistic_regression_unseen_2690": mcnemar_test(
            yt_arr[unseen_idx], yp_arr[unseen_idx], lr_p[unseen_idx]
        ),
    }

    # Save prediction CSV
    pred_df = pd.DataFrame(
        {
            "id": te["id"],
            "utt": raw_texts,
            "gold_intent": y_true,
            "gold_scenario": scenarios_true,
            "seen_in_train_or_val": [not u for u in is_unseen],
            "pred_majority": preds_map["majority_baseline"],
            "pred_naive_bayes": preds_map["naive_bayes"],
            "pred_logistic_regression": preds_map["logistic_regression_selected_classical"],
            "pred_linear_svm": preds_map["linear_svm"],
            "pred_arabert": tr_preds,
            "arabert_top1_score": top1_scores,
            "arabert_margin": margins,
            "arabert_prediction_status": pred_statuses,
            "scope_status": scope_statuses,
            "is_actionable_candidate": actionable_flags,
        }
    )
    pred_df.to_csv(OUT_DIR / "intent_test_predictions.csv", index=False, encoding="utf-8-sig")

    now_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    metrics_payload = {
        "evaluated_utc": now_utc,
        "dataset": "data/splits/intent/test.parquet",
        "n_total": n,
        "n_unseen_clean": len(unseen_idx),
        "n_overlapping_train_or_val": len(overlap_idx),
        "missing_official_intents_in_test": sorted(set(MASSIVE_INTENTS) - set(supported_all)),
        "selected_model": "arabert_intent_selected (models/intent/arabert_intent)",
        "models_all_2974": models_summary,
        "models_unseen_clean_2690": unseen_summary,
        "models_overlapping_284": overlap_summary,
        "paired_significance_mcnemar": significance,
        "confidence_and_coverage_arabert": {
            "frozen_confidence_threshold": t_conf,
            "frozen_margin_threshold": t_marg,
            "low_confidence_count": low_conf_cnt,
            "low_confidence_rate": round(low_conf_cnt / max(n, 1), 6),
            "ambiguous_count": ambig_cnt,
            "ambiguous_rate": round(ambig_cnt / max(n, 1), 6),
            "total_uncertain_count": unc_cnt,
            "uncertain_rate": round(unc_cnt / max(n, 1), 6),
            "accepted_count": len(acc_conf_idx),
            "coverage": round(len(acc_conf_idx) / max(n, 1), 6),
            "accepted_correct_count": acc_ok_cnt,
            "accepted_incorrect_count": len(acc_conf_idx) - acc_ok_cnt,
            "accepted_accuracy": round(acc_ok_cnt / max(len(acc_conf_idx), 1), 6),
        },
        "scope_evaluator_distribution_on_in_domain_test": scope_counts,
        "per_scenario": per_scenario,
        "per_intent": per_intent,
        "top_25_confused_pairs": confused_pairs[:25],
        "confusion_matrix_60x60": {"labels": list(MASSIVE_INTENTS), "matrix": cm60.tolist()},
    }
    (OUT_DIR / "intent_test_metrics.json").write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        "INTENT_TEST_OK",
        "acc=", tr_full_res["top1_accuracy"],
        "top3=", tr_full_res["top3_accuracy"],
        "mf1_59=", tr_full_res["macro_f1_supported"],
        "mf1_60=", tr_full_res["macro_f1_all_60"],
        "unseen_acc=", unseen_summary["arabert_intent_selected"]["top1_accuracy"],
        "cov=", metrics_payload["confidence_and_coverage_arabert"]["coverage"],
        "acc_cov=", metrics_payload["confidence_and_coverage_arabert"]["accepted_accuracy"],
    )


if __name__ == "__main__":
    main()
