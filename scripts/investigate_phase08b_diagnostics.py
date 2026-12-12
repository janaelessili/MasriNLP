"""Empirical Phase 08B investigation script (ZERO retraining, ZERO test-split access).

Covers:
1. Sentiment reliability & MIXED contrast audit on ASTD validation (n=997), Phase 04A dev (n=96), and Phase 08B dev probes (n=30)
   comparing Exp B Weighted AraBERT, Exp A Standard AraBERT, Logistic Regression, Linear SVM, and Naive Bayes.
2. Out-of-fold validation probability uncertainty & temperature scaling evaluation (coverage vs accepted accuracy vs rejection rate).
3. Franco transliteration stage-by-stage trace (`zabat`, `zabot`, `zabbat`, `natiga`, etc.).
4. Parallel cross-script intent error propagation across Egyptian Arabic / Franco / Franco-English / Arabic-English.
5. ByT5 single-pass vs two-pass raw_transliteration performance ablation.
"""

from __future__ import annotations

import csv
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.intent import IntentClassifier
from src.pipeline import MasriNLPPipeline
from src.sentiment.arabert_preprocessing import ID2LABEL, normalize_for_arabert_twitter
from src.sentiment.preprocessing import CANONICAL_LABELS

OUT_SENT = ROOT / "results" / "refinement" / "sentiment_reliability_analysis.json"
OUT_FRANCO_INTENT = ROOT / "results" / "refinement" / "franco_intent_propagation_analysis.json"


def _fit_temperature(logits_sub: np.ndarray, y_sub: np.ndarray) -> float:
    def nll_fn(t_val: float) -> float:
        p = _softmax(logits_sub, t_val)
        ch = np.clip(p[np.arange(len(y_sub)), y_sub], 1e-12, 1.0)
        return float(-np.mean(np.log(ch)))
    grid1 = np.linspace(0.5, 4.0, 71)
    best_t = float(min(grid1, key=nll_fn))
    grid2 = np.linspace(max(0.4, best_t - 0.1), best_t + 0.1, 41)
    return float(min(grid2, key=nll_fn))


def _compute_classification_report(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=list(CANONICAL_LABELS), average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, labels=list(CANONICAL_LABELS), average="weighted", zero_division=0)
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=list(CANONICAL_LABELS), zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(CANONICAL_LABELS))
    per_cls = {}
    for idx, lbl in enumerate(CANONICAL_LABELS):
        per_cls[lbl] = {
            "precision": round(float(p[idx]), 6),
            "recall": round(float(r[idx]), 6),
            "f1": round(float(f1[idx]), 6),
            "support": int(sup[idx]),
        }
    return {
        "n": len(y_true),
        "accuracy": round(float(acc), 6),
        "balanced_accuracy": round(float(bacc), 6),
        "macro_f1": round(float(macro_f1), 6),
        "weighted_f1": round(float(weighted_f1), 6),
        "per_class": per_cls,
        "confusion_matrix": cm.tolist(),
    }


def _run_transformer_logits(model_dir: Path, texts: List[str], device: str = "cuda") -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)
    mod = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), local_files_only=True, use_safetensors=True, trust_remote_code=False
    ).to(device)
    mod.eval()
    cfg_id2 = {int(k): v for k, v in mod.config.id2label.items()} if getattr(mod.config, "id2label", None) else ID2LABEL
    col_order = [next(k for k, v in cfg_id2.items() if v == lbl) for lbl in CANONICAL_LABELS]
    logits_all: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch_txt = [normalize_for_arabert_twitter(t) for t in texts[i : i + 32]]
            enc = tok(batch_txt, truncation=True, max_length=128, padding=True, return_tensors="pt").to(device)
            out = mod(**enc).logits.float().cpu().numpy()
            logits_all.append(out[:, col_order])
    del mod, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.vstack(logits_all)


def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = logits / max(temp, 1e-4)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _ece_and_nll(probs: np.ndarray, y_idx: np.ndarray, n_bins: int = 10) -> Dict[str, float]:
    n = len(y_idx)
    pred = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    correct = (pred == y_idx).astype(np.float64)
    chosen_p = np.clip(probs[np.arange(n), y_idx], 1e-12, 1.0)
    nll = float(-np.mean(np.log(chosen_p)))
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return {"ece": round(ece, 6), "nll": round(nll, 6)}


def _evaluate_uncertainty_policy(
    probs: np.ndarray,
    y_true: List[str],
    min_max_prob: float,
    min_margin: float,
) -> Dict[str, Any]:
    y_arr = np.array(y_true)
    sorted_p = np.sort(probs, axis=1)[:, ::-1]
    top1 = sorted_p[:, 0]
    margin = sorted_p[:, 0] - sorted_p[:, 1]
    pred_idx = np.argmax(probs, axis=1)
    preds = np.array([CANONICAL_LABELS[i] for i in pred_idx])
    accepted = (top1 >= min_max_prob) & (margin >= min_margin)
    rejected = ~accepted

    n = len(y_true)
    acc_accepted = float(np.mean(preds[accepted] == y_arr[accepted])) if np.any(accepted) else None
    incorrect_accepted = int(np.sum((preds != y_arr) & accepted))

    per_class_rej = {}
    for cls in CANONICAL_LABELS:
        cls_mask = y_arr == cls
        cls_n = int(np.sum(cls_mask))
        cls_rej = int(np.sum(cls_mask & rejected))
        cls_acc_matched = int(np.sum(cls_mask & accepted & (preds == y_arr)))
        cls_acc_total = int(np.sum(cls_mask & accepted))
        per_class_rej[cls] = {
            "support": cls_n,
            "rejected_count": cls_rej,
            "rejection_rate": round(cls_rej / cls_n, 6) if cls_n else 0.0,
            "accepted_count": cls_acc_total,
            "accepted_correct": cls_acc_matched,
        }

    return {
        "min_max_prob": min_max_prob,
        "min_margin": min_margin,
        "n_total": n,
        "accepted_count": int(np.sum(accepted)),
        "rejected_count": int(np.sum(rejected)),
        "coverage": round(float(np.mean(accepted)), 6),
        "rejected_rate": round(float(np.mean(rejected)), 6),
        "accepted_accuracy": round(acc_accepted, 6) if acc_accepted is not None else None,
        "incorrect_accepted_count": incorrect_accepted,
        "incorrect_accepted_rate_of_total": round(incorrect_accepted / n, 6),
        "per_class_rejection": per_class_rej,
    }


def investigate_sentiment() -> None:
    OUT_SENT.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with (ROOT / "data" / "splits" / "sentiment" / "validation.csv").open(encoding="utf-8", newline="") as f:
        val_rows = list(csv.DictReader(f))
    val_texts = [r["original_text"] for r in val_rows]
    val_labels = [r["canonical_label"] for r in val_rows]
    val_idx = np.array([CANONICAL_LABELS.index(y) for y in val_labels])

    dev96 = json.loads((ROOT / "data" / "custom" / "phase04a_sentiment_dev_benchmark.json").read_text(encoding="utf-8"))["examples"]
    dev30 = json.loads((ROOT / "data" / "custom" / "phase08b_sentiment_dev_probes.json").read_text(encoding="utf-8"))["items"]

    # Pipe Franco -> Arabic ONLY once for non-Arabic items using improved pipeline
    pipe = MasriNLPPipeline.from_profile("improved", device=device, lazy_load_model=True)
    def prepare_texts(items: List[str]) -> List[str]:
        out = []
        for t in items:
            det = pipe.detector.detect(t)
            if any(s.category.value == "FRANCO" for s in det.token_spans):
                out.append(pipe.process(t, include_raw_transliteration=False, precomputed_detection=det).normalized_text)
            else:
                out.append(t)
        return out

    dev96_texts_norm = prepare_texts([e["text"] for e in dev96])
    dev96_labels = [e["expected_sentiment"] for e in dev96]
    dev30_texts_norm = prepare_texts([e["text"] for e in dev30])
    dev30_labels = [e["expected"] for e in dev30]
    if pipe._transliterator is not None:
        del pipe._transliterator
        pipe._transliterator = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    models_spec = {
        "exp_b_weighted_arabert": ROOT / "models" / "sentiment" / "arabert_twitter",
        "exp_a_standard_arabert": ROOT / "checkpoints" / "sentiment" / "exp_a_standard_ce" / "best",
    }

    val_reports: Dict[str, Any] = {}
    dev96_reports: Dict[str, Any] = {}
    dev30_reports: Dict[str, Any] = {}
    probe_mobile_contrast: Dict[str, Any] = {}
    logits_cache: Dict[str, np.ndarray] = {}

    for mname, mdir in models_spec.items():
        if not mdir.is_dir():
            continue
        v_logits = _run_transformer_logits(mdir, val_texts, device=device)
        logits_cache[mname] = v_logits
        v_probs = _softmax(v_logits, 1.0)
        v_pred = [CANONICAL_LABELS[i] for i in np.argmax(v_probs, axis=1)]
        val_reports[mname] = _compute_classification_report(val_labels, v_pred)

        d96_logits = _run_transformer_logits(mdir, dev96_texts_norm, device=device)
        d96_pred = [CANONICAL_LABELS[i] for i in np.argmax(d96_logits, axis=1)]
        dev96_reports[mname] = _compute_classification_report(dev96_labels, d96_pred)

        d30_logits = _run_transformer_logits(mdir, dev30_texts_norm, device=device)
        d30_probs = _softmax(d30_logits, 1.0)
        d30_pred = [CANONICAL_LABELS[i] for i in np.argmax(d30_probs, axis=1)]
        dev30_reports[mname] = _compute_classification_report(dev30_labels, d30_pred)
        probe_mobile_contrast[mname] = {
            "predicted": d30_pred[0],
            "probs": {CANONICAL_LABELS[i]: round(float(d30_probs[0, i]), 6) for i in range(4)},
        }

    # Classical models (LR, Linear SVM, Naive Bayes)
    classical_dirs = {
        "logistic_regression_selected": ROOT / "models" / "sentiment" / "selected",
        "linear_svm": ROOT / "models" / "sentiment" / "linear_svm",
        "naive_bayes": ROOT / "models" / "sentiment" / "naive_bayes",
    }
    for cname, cdir in classical_dirs.items():
        clf = joblib.load(cdir / "pipeline.joblib")
        v_pred = [str(x) for x in clf.predict(val_texts)]
        val_reports[cname] = _compute_classification_report(val_labels, v_pred)
        d96_pred = [str(x) for x in clf.predict(dev96_texts_norm)]
        dev96_reports[cname] = _compute_classification_report(dev96_labels, d96_pred)
        d30_pred = [str(x) for x in clf.predict(dev30_texts_norm)]
        dev30_reports[cname] = _compute_classification_report(dev30_labels, d30_pred)
        scores_0: Dict[str, float] = {}
        if hasattr(clf, "predict_proba"):
            arr = clf.predict_proba([dev30_texts_norm[0]])[0]
            scores_0 = {str(c): round(float(v), 6) for c, v in zip(clf.classes_, arr)}
        elif hasattr(clf, "decision_function"):
            arr = clf.decision_function([dev30_texts_norm[0]])[0]
            scores_0 = {str(c): round(float(v), 6) for c, v in zip(clf.classes_, arr)}
        probe_mobile_contrast[cname] = {
            "predicted": d30_pred[0],
            "score_type": "predict_proba" if hasattr(clf, "predict_proba") else "decision_function",
            "scores": scores_0,
        }

    # 5-fold stratified OOF Temperature Scaling + Uncertainty Sweep on Validation
    exp_b_logits = logits_cache["exp_b_weighted_arabert"]
    raw_val_probs = _softmax(exp_b_logits, 1.0)
    raw_cal = _ece_and_nll(raw_val_probs, val_idx)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros_like(raw_val_probs)
    fold_temps = []
    for train_i, eval_i in skf.split(exp_b_logits, val_idx):
        t_best = _fit_temperature(exp_b_logits[train_i], val_idx[train_i])
        fold_temps.append(round(t_best, 4))
        oof_probs[eval_i] = _softmax(exp_b_logits[eval_i], t_best)
    oof_cal = _ece_and_nll(oof_probs, val_idx)

    # Full-fit temp reported honestly too
    opt_full_x = _fit_temperature(exp_b_logits, val_idx)

    # Threshold candidates evaluated WITHOUT test leakage
    threshold_grid = [
        (0.0, 0.0),       # No rejection baseline
        (0.45, 0.10),
        (0.50, 0.12),
        (0.50, 0.15),
        (0.55, 0.15),
        (0.60, 0.20),
    ]
    sweep_raw = [_evaluate_uncertainty_policy(raw_val_probs, val_labels, mp, mm) for mp, mm in threshold_grid]
    sweep_oof_cal = [_evaluate_uncertainty_policy(oof_probs, val_labels, mp, mm) for mp, mm in threshold_grid]
    sweep_dev30_raw = [
        _evaluate_uncertainty_policy(
            _softmax(_run_transformer_logits(models_spec["exp_b_weighted_arabert"], dev30_texts_norm, device=device), 1.0),
            dev30_labels,
            mp,
            mm,
        )
        for mp, mm in [(0.0, 0.0), (0.50, 0.12), (0.55, 0.15)]
    ]

    # Contrast / MIXED error taxonomy in validation
    preds_exp_b = [CANONICAL_LABELS[i] for i in np.argmax(raw_val_probs, axis=1)]
    mixed_confusion_examples = []
    for row, pred, probs in zip(val_rows, preds_exp_b, raw_val_probs):
        if row["canonical_label"] == "MIXED" and pred != "MIXED" and len(mixed_confusion_examples) < 12:
            top2 = sorted(probs, reverse=True)[:2]
            mixed_confusion_examples.append(
                {
                    "text": row["original_text"],
                    "gold": "MIXED",
                    "pred": pred,
                    "top1_prob": round(float(top2[0]), 4),
                    "margin": round(float(top2[0] - top2[1]), 4),
                    "has_contrast": row["has_contrast"],
                    "has_negation": row["has_negation"],
                }
            )

    # Check if ASTD validation MIXED errors have narrow margins
    sorted_raw = np.sort(raw_val_probs, axis=1)[:, ::-1]
    margins_all = sorted_raw[:, 0] - sorted_raw[:, 1]
    correct_mask = np.array(preds_exp_b) == np.array(val_labels)

    payload = {
        "validation_split_n": len(val_rows),
        "test_split_accessed": False,
        "validation_reports": val_reports,
        "dev96_reports": dev96_reports,
        "dev30_reports": dev30_reports,
        "mobile_contrast_probe": probe_mobile_contrast,
        "calibration_oof_5fold": {
            "raw_ece": raw_cal["ece"],
            "raw_nll": raw_cal["nll"],
            "oof_temp_scaled_ece": oof_cal["ece"],
            "oof_temp_scaled_nll": oof_cal["nll"],
            "fold_temperatures": fold_temps,
            "mean_fold_temperature": round(float(np.mean(fold_temps)), 4),
            "full_val_fit_temperature": round(float(opt_full_x), 4),
        },
        "margin_diagnostics": {
            "mean_margin_correct": round(float(np.mean(margins_all[correct_mask])), 4),
            "mean_margin_incorrect": round(float(np.mean(margins_all[~correct_mask])), 4),
            "median_margin_correct": round(float(np.median(margins_all[correct_mask])), 4),
            "median_margin_incorrect": round(float(np.median(margins_all[~correct_mask])), 4),
        },
        "threshold_sweep_raw_probs": sweep_raw,
        "threshold_sweep_oof_temp_scaled": sweep_oof_cal,
        "threshold_sweep_dev30_raw": sweep_dev30_raw,
        "mixed_validation_error_samples": mixed_confusion_examples,
    }
    OUT_SENT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SENTIMENT_ANALYSIS_DONE", OUT_SENT)


def investigate_franco_and_intent() -> None:
    OUT_FRANCO_INTENT.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    probe_data = json.loads((ROOT / "data" / "custom" / "phase08b_franco_intent_probes.json").read_text(encoding="utf-8"))
    pipe_improved = MasriNLPPipeline.from_profile("improved", device=device, lazy_load_model=False)
    pipe_legacy = MasriNLPPipeline.from_profile("legacy", device=device, lazy_load_model=False)
    # Reuse single loaded transliterator so VRAM isn't duplicated
    pipe_legacy._transliterator = pipe_improved.transliterator

    # 1. Stage-by-stage Franco probe analysis
    spelling_traces = []
    for item in probe_data["franco_spelling_probes"]:
        txt = item["text"]
        det_imp = pipe_improved.detector.detect(txt)
        planned = pipe_improved.code_switcher.plan_segments(txt, det_imp.token_spans)
        # Measure isolated first-token ByT5 vs context ByT5 vs normalized input
        tokens = [t for t in txt.split()]
        first_tok = tokens[0] if tokens else txt
        iso_pred = pipe_improved.transliterator.transliterate(first_tok).prediction
        full_raw_pred = pipe_improved.transliterator.transliterate(txt).prediction
        imp_res = pipe_improved.process(txt, include_raw_transliteration=False, precomputed_detection=det_imp)
        spelling_traces.append(
            {
                "id": item["id"],
                "text": txt,
                "first_token": first_tok,
                "first_token_category": det_imp.token_spans[0].category.value if det_imp.token_spans else None,
                "first_token_evidence": list(det_imp.token_spans[0].evidence) if det_imp.token_spans else [],
                "first_token_uncertain": det_imp.token_spans[0].is_uncertain if det_imp.token_spans else None,
                "planned_segments": [{"type": s.segment_type, "src": s.source_text, "translit": s.transliterate} for s in planned],
                "isolated_first_token_byt5": iso_pred,
                "full_sentence_raw_byt5": full_raw_pred,
                "improved_cs_output": imp_res.code_switching_output,
                "improved_normalized": imp_res.normalized_text,
            }
        )

    # RTX 3060 holds ByT5 + Intent AraBERT cleanly (~1.65 GiB VRAM total)
    intent_clf = IntentClassifier(backend="auto", device=device, pipeline=pipe_improved)

    # 2. Parallel intent propagation across 4 variants x 10 intents (40 probes)
    variant_stats: Dict[str, Dict[str, Any]] = {}
    variant_results: List[Dict[str, Any]] = []

    for mode in ("arabic", "franco", "mixed_franco_english", "mixed_arabic_english"):
        y_true = []
        y_pred = []
        top3_hits = 0
        accepted_flags = []
        accepted_correct = 0
        false_accept = 0
        false_reject = 0
        scores = []
        for grp in probe_data["parallel_intent_groups"]:
            txt = grp["variants"][mode]
            gold = grp["intent"]
            res = intent_clf.predict(txt)
            top3_names = [c["intent"] for c in res.top_intents]
            is_top1 = res.intent == gold
            is_top3 = gold in top3_names
            is_acc = bool(res.is_actionable_candidate)
            y_true.append(gold)
            y_pred.append(res.intent)
            if is_top3:
                top3_hits += 1
            accepted_flags.append(is_acc)
            if is_acc:
                if is_top1:
                    accepted_correct += 1
                else:
                    false_accept += 1
            else:
                if is_top1:
                    false_reject += 1
            top1_score = res.top_intents[0]["score"] if res.top_intents else 0.0
            scores.append(top1_score)
            variant_results.append(
                {
                    "group_id": grp["group_id"],
                    "mode": mode,
                    "input": txt,
                    "processed_text": res.processed_text,
                    "gold_intent": gold,
                    "pred_intent": res.intent,
                    "top1_score": top1_score,
                    "top3_hit": is_top3,
                    "prediction_status": res.prediction_status,
                    "scope_status": res.scope_status,
                    "is_actionable_candidate": is_acc,
                }
            )
        n_m = len(y_true)
        acc_cnt = sum(1 for a in accepted_flags if a)
        present_labels = sorted(set(y_true))
        variant_stats[mode] = {
            "n": n_m,
            "top1_accuracy": round(accuracy_score(y_true, y_pred), 4),
            "top3_accuracy": round(top3_hits / n_m, 4),
            "macro_f1": round(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0), 4),
            "coverage": round(acc_cnt / n_m, 4),
            "accepted_count": acc_cnt,
            "accepted_accuracy": round(accepted_correct / acc_cnt, 4) if acc_cnt else None,
            "false_acceptance_count": false_accept,
            "false_rejection_count": false_reject,
            "mean_top1_score": round(float(np.mean(scores)), 4),
        }

    # Test corrected Egyptian spelling vs distorted ByT5 transliteration on Alarm example
    alarm_minimal_pairs = {}
    for label, txt in [
        ("arabic_correct", "ظبط المنبه الساعة 8"),
        ("arabic_mixed_correct", "ظبط الـ alarm الساعة 8"),
        ("arabizi_7_hint_3", "zabat el alarm el sa3a 8"),
        ("arabizi_bot", "zabot el alarm el sa3a 8"),
        ("arabizi_distorted_arabic_proxy", "زبات الـ alarm الساعة 8"),
        ("arabic_colloquial_exact_spell", "ظبط ال alarm الساعة 8"),
    ]:
        r = intent_clf.predict(txt)
        alarm_minimal_pairs[label] = {
            "input": txt,
            "processed_text": r.processed_text,
            "intent": r.intent,
            "top3": r.top_intents,
            "prediction_status": r.prediction_status,
            "scope_status": r.scope_status,
            "is_actionable_candidate": r.is_actionable_candidate,
        }

    # 3. Performance ablation: include_raw_transliteration=True vs False (warm CUDA)
    ablation_inputs = [
        "ana far7ana awy bel natiga",
        "zabat el alarm el sa3a 8",
        "ana 3andy meeting bokra",
        "eb3at el report lel manager 3al email",
        "ana msh fahma 7aga",
    ]
    perf_ablation = []
    # Warm-up
    pipe_improved.process("ana kwayesa", include_raw_transliteration=True)
    for txt in ablation_inputs:
        t_true = []
        t_false = []
        for _ in range(3):
            t0 = time.perf_counter()
            r1 = pipe_improved.process(txt, include_raw_transliteration=True)
            t_true.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            r0 = pipe_improved.process(txt, include_raw_transliteration=False)
            t_false.append((time.perf_counter() - t0) * 1000.0)

        det = pipe_improved.detector.detect(txt)
        segs = pipe_improved.code_switcher.plan_segments(txt, det.token_spans)
        triggered_second_pass = not (
            len(segs) == 1
            and segs[0].segment_type == "franco"
            and pipe_improved.normalizer.normalize_franco_input(txt).normalized_text == txt.strip()
        )
        perf_ablation.append(
            {
                "text": txt,
                "routed_segments_count": len(segs),
                "franco_segments_count": sum(1 for s in segs if s.transliterate),
                "raw_required_second_byt5_pass": triggered_second_pass,
                "with_raw_mean_ms": round(float(np.mean(t_true)), 2),
                "without_raw_mean_ms": round(float(np.mean(t_false)), 2),
                "speedup_ms": round(float(np.mean(t_true) - np.mean(t_false)), 2),
                "speedup_pct": round(float((np.mean(t_true) - np.mean(t_false)) / np.mean(t_true) * 100.0), 2),
                "raw_output": r1.raw_transliteration,
                "cs_normalized_output": r0.normalized_text,
            }
        )

    out = {
        "franco_spelling_traces": spelling_traces,
        "alarm_minimal_pairs": alarm_minimal_pairs,
        "parallel_intent_summary_by_mode": variant_stats,
        "parallel_intent_details": variant_results,
        "pipeline_raw_translit_ablation": perf_ablation,
    }
    OUT_FRANCO_INTENT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("FRANCO_INTENT_ANALYSIS_DONE", OUT_FRANCO_INTENT)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("all", "sentiment", "franco"), default="all")
    args = parser.parse_args()
    if args.part in ("all", "sentiment"):
        investigate_sentiment()
    if args.part in ("all", "franco"):
        investigate_franco_and_intent()
