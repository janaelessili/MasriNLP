"""Evaluate exported AraBERTv02-Twitter sentiment classifier on frozen Phase 04A dev benchmark & simultaneous GPU VRAM."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import MasriNLPPipeline
from src.sentiment.preprocessing import CANONICAL_LABELS
from src.sentiment.transformer_classifier import TransformerSentimentClassifier

DEFAULT_BENCHMARK_PATH = PROJECT_ROOT / "data" / "custom" / "phase04a_sentiment_dev_benchmark.json"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "custom" / "phase04a_sentiment_dev_benchmark.manifest.json"
DEFAULT_CLASSICAL_EVAL_PATH = PROJECT_ROOT / "results" / "sentiment" / "franco_and_cs_dev_evaluation.json"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "results" / "sentiment_transformer" / "franco_and_cs_dev_evaluation.json"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "results" / "sentiment_transformer" / "franco_and_cs_dev_predictions.csv"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _compute_metrics(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict[str, Any]:
    if not y_true:
        return {"count": 0}
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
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
        "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
    }


def _measure_simultaneous_gpu_footprint(model_dir: Path) -> Dict[str, Any]:
    """Measure combined VRAM when ByT5 and fine-tuned AraBERT are both loaded on CUDA."""
    if not torch.cuda.is_available():
        return {"cuda_available": False, "both_fit_on_cuda": False}

    torch.cuda.init()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    free_before_b, total_b = torch.cuda.mem_get_info(0)

    # 1. Load ByT5 eagerly onto CUDA
    pipe = MasriNLPPipeline.from_config(device="cuda", lazy_load_model=False)
    byt5_alloc = torch.cuda.memory_allocated(0) / (1024**2)

    # 2. Load AraBERT onto CUDA alongside ByT5
    clf = TransformerSentimentClassifier(model_dir=model_dir, device="cuda", pipeline=pipe)
    both_alloc = torch.cuda.memory_allocated(0) / (1024**2)
    both_res = torch.cuda.memory_reserved(0) / (1024**2)

    # Run real Franco + code-switched forward pass with both resident on GPU
    sample = clf.predict("el app el gedeed saree3 gdn wel design bta3o gameel")
    peak_alloc = torch.cuda.max_memory_allocated(0) / (1024**2)
    peak_res = torch.cuda.max_memory_reserved(0) / (1024**2)
    free_after_b, _ = torch.cuda.mem_get_info(0)

    del clf, pipe
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "cuda_available": True,
        "device_name": torch.cuda.get_device_name(0),
        "total_vram_mib": round(total_b / (1024**2), 2),
        "free_vram_before_mib": round(free_before_b / (1024**2), 2),
        "byt5_only_allocated_mib": round(byt5_alloc, 2),
        "byt5_plus_arabert_allocated_mib": round(both_alloc, 2),
        "byt5_plus_arabert_reserved_mib": round(both_res, 2),
        "peak_combined_inference_allocated_mib": round(peak_alloc, 2),
        "peak_combined_inference_reserved_mib": round(peak_res, 2),
        "free_vram_with_both_resident_mib": round(free_after_b / (1024**2), 2),
        "both_fit_on_cuda": True,
        "sample_verified_output": sample.to_dict(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate AraBERTv02-Twitter on frozen Phase 04A dev benchmark.")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models" / "sentiment" / "arabert_twitter")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    args = parser.parse_args()

    benchmark_sha = _sha256(args.benchmark)
    manifest_data = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest_sha = manifest_data.get("sha256")
    if manifest_sha != benchmark_sha:
        raise ValueError(f"Benchmark SHA256 mismatch! manifest={manifest_sha}, actual={benchmark_sha}")

    payload = json.loads(args.benchmark.read_text(encoding="utf-8"))
    examples = payload["examples"]
    labels = list(CANONICAL_LABELS)

    gpu_coexistence = _measure_simultaneous_gpu_footprint(args.model_dir)

    clf = TransformerSentimentClassifier(model_dir=args.model_dir, device=args.device)
    records: List[Dict[str, Any]] = []
    for item in examples:
        res = clf.predict(item["text"])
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
    overall = _compute_metrics(df["expected_sentiment"].tolist(), df["predicted_sentiment"].tolist(), labels)

    by_mode: Dict[str, Any] = {}
    for mode, grp in df.groupby("input_mode", sort=False):
        m = _compute_metrics(grp["expected_sentiment"].tolist(), grp["predicted_sentiment"].tolist(), labels)
        m["mean_latency_ms"] = round(float(grp["processing_time_ms"].mean()), 3)
        by_mode[str(mode)] = m

    phenomenon_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        for tag in json.loads(rec["phenomena"]):
            phenomenon_rows[tag].append(rec)

    by_phenomenon = {
        tag: {
            "count": len(rows),
            "correct": sum(1 for r in rows if r["correct"]),
            "accuracy": round(sum(1 for r in rows if r["correct"]) / len(rows), 6),
        }
        for tag, rows in sorted(phenomenon_rows.items())
    }

    # Parallel Arabic vs Franco pair consistency
    pairs_by_id: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        if rec["pair_id"]:
            pairs_by_id[rec["pair_id"]][rec["input_mode"]] = rec

    pair_details: List[Dict[str, Any]] = []
    exact_agree = 0
    both_correct = 0
    ar_only = 0
    fr_only = 0
    both_wrong = 0
    for pid in sorted(pairs_by_id):
        ar = pairs_by_id[pid].get("arabic")
        fr = pairs_by_id[pid].get("franco")
        if not ar or not fr:
            continue
        agree = ar["predicted_sentiment"] == fr["predicted_sentiment"]
        if agree:
            exact_agree += 1
        if ar["correct"] and fr["correct"]:
            both_correct += 1
            status = "both_correct"
        elif ar["correct"] and not fr["correct"]:
            ar_only += 1
            status = "arabic_correct_franco_wrong"
        elif not ar["correct"] and fr["correct"]:
            fr_only += 1
            status = "franco_correct_arabic_wrong"
        else:
            both_wrong += 1
            status = "both_wrong"
        pair_details.append(
            {
                "pair_id": pid,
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
        "exact_prediction_agreement_count": exact_agree,
        "exact_prediction_agreement_rate": round(exact_agree / num_pairs, 6) if num_pairs else 0.0,
        "both_correct_count": both_correct,
        "both_correct_rate": round(both_correct / num_pairs, 6) if num_pairs else 0.0,
        "arabic_only_correct_count": ar_only,
        "franco_only_correct_count": fr_only,
        "both_wrong_count": both_wrong,
        "pairs": pair_details,
    }

    # Load Phase 04A classical dev benchmark comparison side-by-side
    classical_comparison: Dict[str, Any] = {}
    if DEFAULT_CLASSICAL_EVAL_PATH.is_file():
        c_eval = json.loads(DEFAULT_CLASSICAL_EVAL_PATH.read_text(encoding="utf-8"))
        classical_comparison["logistic_regression"] = {
            "overall": c_eval["overall"],
            "accuracy_by_mode": {k: v["accuracy"] for k, v in c_eval["by_input_mode"].items()},
            "parallel_agreement_rate": c_eval["parallel_arabic_franco_consistency"]["exact_prediction_agreement_rate"],
            "both_correct_count": c_eval["parallel_arabic_franco_consistency"]["both_correct_count"],
        }
        for cname, cdata in c_eval.get("sibling_classical_models_on_processed_text", {}).items():
            if cname != "logistic_regression":
                classical_comparison[cname] = {
                    "overall": cdata["overall"],
                    "accuracy_by_mode": cdata["accuracy_by_mode"],
                }

    errors = [r for r in records if not r["correct"]]
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False, encoding="utf-8")

    summary = {
        "benchmark_file": str(args.benchmark.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "benchmark_sha256": benchmark_sha,
        "manifest_sha256_verified": True,
        "note": "Authored Phase 04A development benchmark evaluated on Phase 04B AraBERTv02-Twitter (NOT independent test data).",
        "model_name": clf.model_name,
        "model_dir": str(args.model_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "device_used": clf.device_str,
        "simultaneous_gpu_footprint": gpu_coexistence,
        "overall": overall,
        "by_input_mode": by_mode,
        "by_phenomenon": by_phenomenon,
        "parallel_arabic_franco_consistency": parallel_summary,
        "latency_summary_ms": {
            "overall_mean": round(float(df["processing_time_ms"].mean()), 3),
            "arabic_only_mean": round(float(df[df["input_mode"] == "arabic"]["processing_time_ms"].mean()), 3),
            "arabic_english_mean": round(float(df[df["input_mode"] == "arabic_english"]["processing_time_ms"].mean()), 3),
            "franco_mean": round(float(df[df["input_mode"] == "franco"]["processing_time_ms"].mean()), 3),
            "franco_english_mean": round(float(df[df["input_mode"] == "franco_english"]["processing_time_ms"].mean()), 3),
        },
        "phase04a_classical_comparison": classical_comparison,
        "error_count": len(errors),
        "errors": errors,
    }
    args.output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"AraBERT Dev Benchmark Evaluation: acc={overall['accuracy']:.4f}, "
        f"macro_f1={overall['macro_f1']:.4f}, parallel_agree={parallel_summary['exact_prediction_agreement_rate']:.4f}, "
        f"both_correct={both_correct}/{num_pairs}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
