"""Evaluate the frozen Phase 03 development benchmark on CPU and CUDA using real ByT5 weights."""

from __future__ import annotations

import collections
import hashlib
import json
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

import torch
from rapidfuzz.distance import Levenshtein

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import MasriNLPPipeline

BENCHMARK_PATH = PROJECT_ROOT / "data" / "custom" / "phase03_dev_benchmark.json"
OUT_PATH = PROJECT_ROOT / "results" / "phase03_pipeline_benchmark.json"


def _norm_eval(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def _contains_token_exact(haystack: str, token: str, is_english: bool) -> bool:
    if is_english:
        return bool(
            re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", haystack)
        )
    return token in haystack


def _compute_text_metrics(refs: List[str], preds: List[str]) -> Dict[str, Any]:
    refs_n = [_norm_eval(r) for r in refs]
    preds_n = [_norm_eval(p) for p in preds]
    total_chars = sum(len(r) for r in refs_n)
    total_words = sum(len(r.split()) for r in refs_n)
    cer = sum(Levenshtein.distance(r, p) for r, p in zip(refs_n, preds_n)) / max(total_chars, 1)
    wer = sum(Levenshtein.distance(r.split(), p.split()) for r, p in zip(refs_n, preds_n)) / max(total_words, 1)
    exact_match = sum(r == p for r, p in zip(refs_n, preds_n)) / max(len(refs_n), 1)
    return {
        "samples": len(refs_n),
        "cer": round(cer, 6),
        "wer": round(wer, 6),
        "exact_match": round(exact_match, 6),
    }


def _compute_token_metrics(gold_pairs: List[tuple[str, str]], pred_pairs: List[tuple[str, str]]) -> Dict[str, Any]:
    total = len(gold_pairs)
    correct = sum(g == p for (_, g), (_, p) in zip(gold_pairs, pred_pairs))
    labels = sorted({g for _, g in gold_pairs} | {p for _, p in pred_pairs})
    per_label: Dict[str, Dict[str, Any]] = {}
    f1s: List[float] = []

    for lbl in labels:
        tp = sum(1 for (_, g), (_, p) in zip(gold_pairs, pred_pairs) if g == lbl and p == lbl)
        fp = sum(1 for (_, g), (_, p) in zip(gold_pairs, pred_pairs) if g != lbl and p == lbl)
        fn = sum(1 for (_, g), (_, p) in zip(gold_pairs, pred_pairs) if g == lbl and p != lbl)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if support > 0:
            f1s.append(f1)
        per_label[lbl] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    return {
        "total_tokens": total,
        "correct_tokens": correct,
        "accuracy": round(correct / max(total, 1), 6),
        "macro_f1_over_gold_labels": round(sum(f1s) / max(len(f1s), 1), 6),
        "per_category": per_label,
    }


def _run_placeholder_probe(pipe: MasriNLPPipeline) -> List[Dict[str, str]]:
    """Empirically verify how the trained ByT5 model handles injected placeholders."""
    probes = [
        "el __ENG_0__ msh sha8al",
        "3ayza a3ml <PH0>",
        "ana 3andy [ENG_0] bokra",
        "eb3at 3ala __URL_0__ please",
    ]
    outputs = pipe.transliterator.transliterate_batch(probes, batch_size=4)
    return [
        {
            "probe_input": p,
            "raw_byt5_output": o.prediction,
            "preserved_placeholder": any(ph in o.prediction for ph in ("__ENG_0__", "<PH0>", "[ENG_0]", "__URL_0__")),
        }
        for p, o in zip(probes, outputs)
    ]


def _run_device_eval(examples: List[Dict[str, Any]], device: str) -> Dict[str, Any]:
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    pipe = MasriNLPPipeline.from_config(device=device)
    load_s = round(pipe.transliterator.load_time_s, 3)

    # Warmup call (excluded from steady-state distribution, tracked separately)
    t_w = time.perf_counter()
    _ = pipe.process("ana msh fahma 7aga", include_raw_transliteration=False)
    warmup_ms = round((time.perf_counter() - t_w) * 1000.0, 2)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    records: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    franco_latencies_ms: List[float] = []
    non_franco_latencies_ms: List[float] = []

    for ex in examples:
        # Run pipeline without extra duplicate raw call for accurate production latency
        res = pipe.process(ex["input_text"], include_raw_transliteration=False)
        lat = round(res.processing_time_ms, 2)
        latencies_ms.append(lat)
        if res.model_used is not None:
            franco_latencies_ms.append(lat)
        else:
            non_franco_latencies_ms.append(lat)

        # Also evaluate naive raw ByT5 on every item for apples-to-apples comparison
        raw_byt5_res = pipe.transliterator.transliterate(ex["input_text"])

        records.append(
            {
                "id": ex["id"],
                "category": ex["category"],
                "input_text": ex["input_text"],
                "expected_sentence_language": ex["expected_sentence_language"],
                "predicted_sentence_language": res.detected_language,
                "dialect_assessment": res.dialect_assessment,
                "expected_model_invoked": ex["expected_model_invoked"],
                "actual_model_used": res.model_used,
                "raw_byt5_output": raw_byt5_res.prediction,
                "raw_byt5_reached_eos": raw_byt5_res.reached_eos,
                "code_switching_output": res.code_switching_output,
                "normalized_text": res.normalized_text,
                "warnings": list(res.warnings),
                "processing_time_ms": lat,
                "predicted_tokens": [
                    {"text": s["text"], "category": s["category"]} for s in res.language_spans
                ],
            }
        )

    gpu_stats = None
    if device == "cuda":
        free_b, total_b = torch.cuda.mem_get_info()
        gpu_stats = {
            "device_name": torch.cuda.get_device_name(0),
            "total_vram_mib": round(total_b / (1024**2), 2),
            "free_vram_mib": round(free_b / (1024**2), 2),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024**2), 2),
        }

    placeholder_probes = _run_placeholder_probe(pipe) if device == "cuda" or not torch.cuda.is_available() else []

    del pipe
    if device == "cuda":
        torch.cuda.empty_cache()

    sorted_lats = sorted(latencies_ms)
    p95_idx = max(0, min(len(sorted_lats) - 1, int(0.95 * len(sorted_lats)) - 1))
    return {
        "device": device,
        "load_time_s": load_s,
        "warmup_ms": warmup_ms,
        "all_items_latency_ms": {
            "count": len(latencies_ms),
            "mean": round(statistics.mean(latencies_ms), 2),
            "median": round(statistics.median(latencies_ms), 2),
            "p95": round(sorted_lats[p95_idx], 2),
            "min": round(min(latencies_ms), 2),
            "max": round(max(latencies_ms), 2),
        },
        "model_invoked_latency_ms": {
            "count": len(franco_latencies_ms),
            "mean": round(statistics.mean(franco_latencies_ms), 2) if franco_latencies_ms else 0.0,
            "median": round(statistics.median(franco_latencies_ms), 2) if franco_latencies_ms else 0.0,
        },
        "model_skipped_latency_ms": {
            "count": len(non_franco_latencies_ms),
            "mean": round(statistics.mean(non_franco_latencies_ms), 2) if non_franco_latencies_ms else 0.0,
        },
        "gpu_memory": gpu_stats,
        "placeholder_probes": placeholder_probes,
        "records": records,
    }


def _score_predictions(examples: List[Dict[str, Any]], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    sent_correct = 0
    model_routing_correct = 0
    tokenization_mismatches: List[Dict[str, Any]] = []
    gold_token_pairs: List[tuple[str, str]] = []
    pred_token_pairs: List[tuple[str, str]] = []

    eng_total = 0
    eng_preserved_raw = 0
    eng_preserved_pipe = 0
    eng_failures: List[Dict[str, Any]] = []

    struct_total = 0
    struct_preserved_raw = 0
    struct_preserved_pipe = 0
    struct_failures: List[Dict[str, Any]] = []

    ref_all: List[str] = []
    raw_all: List[str] = []
    cs_all: List[str] = []
    norm_all: List[str] = []

    by_category_refs: Dict[str, List[str]] = collections.defaultdict(list)
    by_category_raw: Dict[str, List[str]] = collections.defaultdict(list)
    by_category_norm: Dict[str, List[str]] = collections.defaultdict(list)

    sentence_errors: List[Dict[str, Any]] = []
    token_errors: List[Dict[str, Any]] = []
    norm_mismatches: List[Dict[str, Any]] = []

    for ex, rec in zip(examples, records):
        if rec["predicted_sentence_language"] == ex["expected_sentence_language"]:
            sent_correct += 1
        else:
            sentence_errors.append(
                {
                    "id": ex["id"],
                    "category": ex["category"],
                    "input_text": ex["input_text"],
                    "expected": ex["expected_sentence_language"],
                    "predicted": rec["predicted_sentence_language"],
                }
            )

        actual_invoked = rec["actual_model_used"] is not None
        if actual_invoked == ex["expected_model_invoked"]:
            model_routing_correct += 1

        # Token alignment check
        g_toks = ex["token_labels"]
        p_toks = rec["predicted_tokens"]
        if [t["text"] for t in g_toks] != [t["text"] for t in p_toks]:
            tokenization_mismatches.append(
                {
                    "id": ex["id"],
                    "gold_tokens": [t["text"] for t in g_toks],
                    "pred_tokens": [t["text"] for t in p_toks],
                }
            )
        else:
            for gt, pt in zip(g_toks, p_toks):
                gold_token_pairs.append((gt["text"], gt["category"]))
                pred_token_pairs.append((pt["text"], pt["category"]))
                if gt["category"] != pt["category"]:
                    token_errors.append(
                        {
                            "id": ex["id"],
                            "token": gt["text"],
                            "expected": gt["category"],
                            "predicted": pt["category"],
                            "input_text": ex["input_text"],
                        }
                    )

        # English preservation
        for tok in ex["protected_english_tokens"]:
            eng_total += 1
            if _contains_token_exact(rec["raw_byt5_output"], tok, is_english=True):
                eng_preserved_raw += 1
            if _contains_token_exact(rec["normalized_text"], tok, is_english=True):
                eng_preserved_pipe += 1
            else:
                eng_failures.append(
                    {
                        "id": ex["id"],
                        "token": tok,
                        "input_text": ex["input_text"],
                        "normalized_text": rec["normalized_text"],
                    }
                )

        # Structured preservation
        for tok in ex["protected_structured_tokens"]:
            struct_total += 1
            if _contains_token_exact(rec["raw_byt5_output"], tok, is_english=False):
                struct_preserved_raw += 1
            if _contains_token_exact(rec["normalized_text"], tok, is_english=False):
                struct_preserved_pipe += 1
            else:
                struct_failures.append(
                    {
                        "id": ex["id"],
                        "token": tok,
                        "input_text": ex["input_text"],
                        "normalized_text": rec["normalized_text"],
                    }
                )

        # Reference normalization metrics
        ref = ex.get("reference_normalized_arabic")
        if ref is not None:
            ref_all.append(ref)
            raw_all.append(rec["raw_byt5_output"])
            cs_all.append(rec["code_switching_output"])
            norm_all.append(rec["normalized_text"])

            by_category_refs[ex["category"]].append(ref)
            by_category_raw[ex["category"]].append(rec["raw_byt5_output"])
            by_category_norm[ex["category"]].append(rec["normalized_text"])

            if _norm_eval(rec["normalized_text"]) != _norm_eval(ref):
                norm_mismatches.append(
                    {
                        "id": ex["id"],
                        "category": ex["category"],
                        "input_text": ex["input_text"],
                        "reference": ref,
                        "raw_byt5": rec["raw_byt5_output"],
                        "code_switching": rec["code_switching_output"],
                        "normalized": rec["normalized_text"],
                    }
                )

    per_category_metrics = {
        cat: {
            "raw_byt5": _compute_text_metrics(by_category_refs[cat], by_category_raw[cat]),
            "enhanced_pipeline": _compute_text_metrics(by_category_refs[cat], by_category_norm[cat]),
        }
        for cat in sorted(by_category_refs.keys())
    }

    return {
        "example_count": len(examples),
        "sentence_language_accuracy": round(sent_correct / len(examples), 6),
        "sentence_language_correct": sent_correct,
        "model_routing_accuracy": round(model_routing_correct / len(examples), 6),
        "tokenization_mismatch_count": len(tokenization_mismatches),
        "tokenization_mismatches": tokenization_mismatches,
        "token_level_detection": _compute_token_metrics(gold_token_pairs, pred_token_pairs),
        "english_token_preservation": {
            "total": eng_total,
            "raw_byt5_preserved": eng_preserved_raw,
            "raw_byt5_rate": round(eng_preserved_raw / max(eng_total, 1), 6),
            "enhanced_pipeline_preserved": eng_preserved_pipe,
            "enhanced_pipeline_rate": round(eng_preserved_pipe / max(eng_total, 1), 6),
            "failures": eng_failures,
        },
        "structured_token_preservation": {
            "total": struct_total,
            "raw_byt5_preserved": struct_preserved_raw,
            "raw_byt5_rate": round(struct_preserved_raw / max(struct_total, 1), 6),
            "enhanced_pipeline_preserved": struct_preserved_pipe,
            "enhanced_pipeline_rate": round(struct_preserved_pipe / max(struct_total, 1), 6),
            "failures": struct_failures,
        },
        "normalization_and_text_quality": {
            "raw_byt5_vs_reference": _compute_text_metrics(ref_all, raw_all),
            "code_switching_only_vs_reference": _compute_text_metrics(ref_all, cs_all),
            "enhanced_normalized_vs_reference": _compute_text_metrics(ref_all, norm_all),
            "by_category": per_category_metrics,
        },
        "errors": {
            "sentence_language_errors": sentence_errors,
            "token_classification_errors": token_errors,
            "normalization_mismatches": norm_mismatches,
        },
    }


def main() -> None:
    raw_bytes = BENCHMARK_PATH.read_bytes()
    bench_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    benchmark = json.loads(raw_bytes.decode("utf-8"))
    examples = benchmark["examples"]

    devices_to_run = ["cpu"]
    if torch.cuda.is_available():
        devices_to_run.append("cuda")

    runs: Dict[str, Any] = {}
    for dev in devices_to_run:
        print(f"Running Phase 03 benchmark on {dev.upper()} ({len(examples)} examples)...", flush=True)
        runs[dev] = _run_device_eval(examples, dev)

    primary_dev = "cuda" if "cuda" in runs else "cpu"
    scores = _score_predictions(examples, runs[primary_dev]["records"])

    cpu_cuda_exact_match = None
    if "cpu" in runs and "cuda" in runs:
        cpu_norm = [r["normalized_text"] for r in runs["cpu"]["records"]]
        cuda_norm = [r["normalized_text"] for r in runs["cuda"]["records"]]
        cpu_cuda_exact_match = cpu_norm == cuda_norm

    # Strip duplicated full per-record arrays from secondary run to keep JSON concise
    summary_runs = {}
    for dev, info in runs.items():
        summary_runs[dev] = {k: v for k, v in info.items() if k != "records"}

    report = {
        "benchmark_name": benchmark["benchmark_name"],
        "provenance": benchmark["provenance"],
        "benchmark_sha256": bench_sha256,
        "locked_test_split_accessed": False,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "primary_scored_device": primary_dev,
        "cpu_cuda_exact_agreement": cpu_cuda_exact_match,
        "device_runs": summary_runs,
        "metrics": scores,
        "records": runs[primary_dev]["records"],
    }

    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Phase 03 benchmark results to: {OUT_PATH}")
    print(
        json.dumps(
            {
                "benchmark_sha256": bench_sha256,
                "examples": scores["example_count"],
                "sentence_language_accuracy": scores["sentence_language_accuracy"],
                "model_routing_accuracy": scores["model_routing_accuracy"],
                "token_accuracy": scores["token_level_detection"]["accuracy"],
                "token_macro_f1": scores["token_level_detection"]["macro_f1_over_gold_labels"],
                "english_preservation": scores["english_token_preservation"],
                "structured_preservation": scores["structured_token_preservation"],
                "text_quality": scores["normalization_and_text_quality"],
                "cpu_cuda_exact_agreement": cpu_cuda_exact_match,
                "device_runs": summary_runs,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
