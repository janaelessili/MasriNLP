"""Evaluate Phase 04A sentiment classification on the frozen authored dev benchmark."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sentiment.preprocessing import CANONICAL_LABELS
from src.sentiment.sentiment_classifier import SentimentClassifier


DEFAULT_BENCHMARK_PATH = PROJECT_ROOT / "data" / "custom" / "phase04a_sentiment_dev_benchmark.json"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "custom" / "phase04a_sentiment_dev_benchmark.manifest.json"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "results" / "sentiment" / "franco_and_cs_dev_evaluation.json"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "results" / "sentiment" / "franco_and_cs_dev_predictions.csv"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _compute_metrics(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict[str, Any]:
    if not y_true:
        return {"count": 0}
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "count": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 6),
        "per_class": {
            lbl: {
                "precision": round(float(report[lbl]["precision"]), 6),
                "recall": round(float(report[lbl]["recall"]), 6),
                "f1": round(float(report[lbl]["f1-score"]), 6),
                "support": int(report[lbl]["support"]),
            }
            for lbl in labels
        },
        "confusion_matrix": {
            "labels": labels,
            "matrix": cm.tolist(),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MasriNLP sentiment classifier on Franco/CS dev benchmark.")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models" / "sentiment" / "selected")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    args = parser.parse_args()

    benchmark_sha = _sha256(args.benchmark)
    manifest_sha = None
    if args.manifest.exists():
        manifest_data = json.loads(args.manifest.read_text(encoding="utf-8"))
        manifest_sha = manifest_data.get("sha256")
        if manifest_sha and manifest_sha != benchmark_sha:
            raise ValueError(
                f"Benchmark hash mismatch! manifest={manifest_sha}, actual={benchmark_sha}"
            )

    payload = json.loads(args.benchmark.read_text(encoding="utf-8"))
    examples = payload["examples"]
    labels = list(CANONICAL_LABELS)

    classifier = SentimentClassifier(model_dir=args.model_dir, device=args.device)

    records: List[Dict[str, Any]] = []
    for item in examples:
        res = classifier.predict(item["text"])
        records.append(
            {
                "id": item["id"],
                "pair_id": item.get("pair_id") or "",
                "input_mode": item["input_mode"],
                "expected_sentiment": item["expected_sentiment"],
                "predicted_sentiment": res.sentiment,
                "correct": res.sentiment == item["expected_sentiment"],
                "original_text": res.original_text,
                "processed_text": res.processed_text,
                "model_name": res.model_name,
                "score_type": res.score_type,
                "class_scores": json.dumps(res.class_scores, ensure_ascii=False),
                "top_score": round(float(res.class_scores[res.sentiment]), 6),
                "warnings": json.dumps(res.warnings, ensure_ascii=False),
                "processing_time_ms": round(float(res.processing_time_ms), 3),
                "phenomena": json.dumps(item.get("phenomena", []), ensure_ascii=False),
                "notes": item.get("notes", ""),
            }
        )

    df = pd.DataFrame(records)
    overall = _compute_metrics(
        df["expected_sentiment"].tolist(),
        df["predicted_sentiment"].tolist(),
        labels,
    )

    by_mode: Dict[str, Any] = {}
    for mode, grp in df.groupby("input_mode", sort=False):
        mode_metrics = _compute_metrics(
            grp["expected_sentiment"].tolist(),
            grp["predicted_sentiment"].tolist(),
            labels,
        )
        mode_metrics["mean_latency_ms"] = round(float(grp["processing_time_ms"].mean()), 3)
        by_mode[str(mode)] = mode_metrics

    phenomenon_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        for tag in json.loads(rec["phenomena"]):
            phenomenon_rows[tag].append(rec)

    by_phenomenon: Dict[str, Any] = {}
    for tag, rows in sorted(phenomenon_rows.items()):
        correct_count = sum(1 for r in rows if r["correct"])
        by_phenomenon[tag] = {
            "count": len(rows),
            "correct": correct_count,
            "accuracy": round(correct_count / len(rows), 6),
        }

    # Parallel Arabic vs Franco consistency evaluation
    pairs_by_id: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        if rec["pair_id"]:
            pairs_by_id[rec["pair_id"]][rec["input_mode"]] = rec

    pair_details: List[Dict[str, Any]] = []
    exact_pair_agreement = 0
    both_correct = 0
    ar_only_correct = 0
    fr_only_correct = 0
    both_wrong = 0

    for pair_id in sorted(pairs_by_id):
        pair = pairs_by_id[pair_id]
        ar = pair.get("arabic")
        fr = pair.get("franco")
        if not ar or not fr:
            continue
        agree = ar["predicted_sentiment"] == fr["predicted_sentiment"]
        if agree:
            exact_pair_agreement += 1
        if ar["correct"] and fr["correct"]:
            both_correct += 1
            status = "both_correct"
        elif ar["correct"] and not fr["correct"]:
            ar_only_correct += 1
            status = "arabic_correct_franco_wrong"
        elif not ar["correct"] and fr["correct"]:
            fr_only_correct += 1
            status = "franco_correct_arabic_wrong"
        else:
            both_wrong += 1
            status = "both_wrong"

        pair_details.append(
            {
                "pair_id": pair_id,
                "expected_sentiment": ar["expected_sentiment"],
                "arabic_text": ar["original_text"],
                "arabic_processed": ar["processed_text"],
                "arabic_pred": ar["predicted_sentiment"],
                "franco_text": fr["original_text"],
                "franco_transliterated_processed": fr["processed_text"],
                "franco_pred": fr["predicted_sentiment"],
                "agreement": agree,
                "status": status,
            }
        )

    num_pairs = len(pair_details)
    parallel_summary = {
        "num_pairs": num_pairs,
        "exact_prediction_agreement_count": exact_pair_agreement,
        "exact_prediction_agreement_rate": round(exact_pair_agreement / num_pairs, 6) if num_pairs else 0.0,
        "both_correct_count": both_correct,
        "both_correct_rate": round(both_correct / num_pairs, 6) if num_pairs else 0.0,
        "arabic_only_correct_count": ar_only_correct,
        "franco_only_correct_count": fr_only_correct,
        "both_wrong_count": both_wrong,
        "pairs": pair_details,
    }

    # Secondary diagnostic: evaluate sibling classical models (Naive Bayes, LogReg, Linear SVM)
    # on the same MasriNLPPipeline processed text for comparative dev-benchmark analysis.
    sibling_models: Dict[str, Any] = {}
    for candidate_name in ("naive_bayes", "logistic_regression", "linear_svm"):
        cand_dir = PROJECT_ROOT / "models" / "sentiment" / candidate_name
        if (cand_dir / "pipeline.joblib").exists():
            import joblib

            cand_pipe = joblib.load(cand_dir / "pipeline.joblib")
            cand_preds = cand_pipe.predict(df["processed_text"].tolist()).tolist()
            cand_overall = _compute_metrics(df["expected_sentiment"].tolist(), cand_preds, labels)
            cand_by_mode: Dict[str, float] = {}
            for mode, idx in df.groupby("input_mode", sort=False).groups.items():
                mode_y_true = df.loc[idx, "expected_sentiment"].tolist()
                mode_y_pred = [cand_preds[i] for i in idx]
                cand_by_mode[str(mode)] = round(float(accuracy_score(mode_y_true, mode_y_pred)), 6)
            sibling_models[candidate_name] = {
                "overall": cand_overall,
                "accuracy_by_mode": cand_by_mode,
            }

    errors = [r for r in records if not r["correct"]]

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False, encoding="utf-8")

    summary = {
        "benchmark_file": str(args.benchmark.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "benchmark_sha256": benchmark_sha,
        "manifest_sha256_verified": bool(manifest_sha == benchmark_sha) if manifest_sha else False,
        "note": "Authored development benchmark metrics (NOT independent test evaluation).",
        "selected_model_name": classifier.model_name,
        "selected_model_dir": str(args.model_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "device": args.device,
        "overall": overall,
        "by_input_mode": by_mode,
        "by_phenomenon": by_phenomenon,
        "parallel_arabic_franco_consistency": parallel_summary,
        "sibling_classical_models_on_processed_text": sibling_models,
        "latency_summary_ms": {
            "overall_mean": round(float(df["processing_time_ms"].mean()), 3),
            "arabic_only_mean": round(
                float(df[df["input_mode"] == "arabic"]["processing_time_ms"].mean()), 3
            ),
            "arabic_english_mean": round(
                float(df[df["input_mode"] == "arabic_english"]["processing_time_ms"].mean()), 3
            ),
            "franco_mean": round(
                float(df[df["input_mode"] == "franco"]["processing_time_ms"].mean()), 3
            ),
            "franco_english_mean": round(
                float(df[df["input_mode"] == "franco_english"]["processing_time_ms"].mean()), 3
            ),
        },
        "error_count": len(errors),
        "errors": errors,
    }
    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Evaluated {len(records)} authored benchmark items with model={classifier.model_name}: "
        f"accuracy={overall['accuracy']:.4f}, macro_f1={overall['macro_f1']:.4f}, "
        f"parallel_agreement={parallel_summary['exact_prediction_agreement_rate']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
