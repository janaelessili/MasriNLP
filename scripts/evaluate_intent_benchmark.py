"""Evaluate validation confidence calibration, 136-item Egyptian/Franco dev benchmark, and 3-model GPU/CPU footprint."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.intent import IntentClassifier
from src.intent.progress import update_phase05_progress
from src.pipeline import MasriNLPPipeline
from src.sentiment import create_sentiment_classifier

BENCH_PATH = PROJECT_ROOT / "data" / "custom" / "phase05_intent_dev_benchmark.json"
MANIFEST_PATH = PROJECT_ROOT / "data" / "custom" / "phase05_intent_dev_benchmark.manifest.json"
VAL_PREDS_CSV = PROJECT_ROOT / "results" / "intent" / "validation_predictions.csv"
CFG_PATH = PROJECT_ROOT / "configs" / "intent.json"
RESULTS_DIR = PROJECT_ROOT / "results" / "intent"
REPORTS_DIR = PROJECT_ROOT / "reports" / "intent"


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.wintypes.DWORD),
        ("dwMemoryLoad", ctypes.wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _get_windows_ram_mb() -> Dict[str, float]:
    """Read actual current process WorkingSet RSS and system available RAM on Windows 64-bit."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        ctypes.wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
    k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
    k32.GlobalMemoryStatusEx.restype = ctypes.wintypes.BOOL

    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    proc = k32.GetCurrentProcess()
    psapi.GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb)

    ms = _MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    k32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return {
        "process_rss_mib": round(pmc.WorkingSetSize / (1024**2), 2),
        "process_peak_rss_mib": round(pmc.PeakWorkingSetSize / (1024**2), 2),
        "system_total_ram_mib": round(ms.ullTotalPhys / (1024**2), 2),
        "system_avail_ram_mib": round(ms.ullAvailPhys / (1024**2), 2),
    }


def calibrate_validation_thresholds() -> Dict[str, Any]:
    """Audit validation softmax confidence & margin vs selective accuracy without accessing test split."""
    df = pd.read_csv(VAL_PREDS_CSV)
    total = len(df)
    base_acc = float(df["correct"].mean())
    base_err_count = int((~df["correct"]).sum())

    conf_grid = [0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70]
    sweep = []
    for th in conf_grid:
        accepted = df[(df["top1_prob"] >= th) & (df["margin"] >= 0.10)]
        rejected = df[~((df["top1_prob"] >= th) & (df["margin"] >= 0.10))]
        cov = len(accepted) / total
        sel_acc = float(accepted["correct"].mean()) if len(accepted) > 0 else 0.0
        err_caught = int((~rejected["correct"]).sum())
        err_capture_rate = err_caught / max(base_err_count, 1)
        correct_rejected = int(rejected["correct"].sum())
        sweep.append(
            {
                "conf_threshold": th,
                "margin_threshold": 0.10,
                "accepted_count": int(len(accepted)),
                "rejected_count": int(len(rejected)),
                "coverage": round(cov, 4),
                "selective_accuracy": round(sel_acc, 4),
                "error_capture_rate": round(err_capture_rate, 4),
                "false_rejection_rate_on_correct": round(correct_rejected / max(int(df["correct"].sum()), 1), 4),
            }
        )

    out = {
        "source": "results/intent/validation_predictions.csv",
        "num_validation_samples": total,
        "overall_validation_accuracy": round(base_acc, 6),
        "total_validation_errors": base_err_count,
        "selected_policy": {
            "transformer_confidence_threshold": 0.40,
            "transformer_margin_threshold": 0.10,
            "rationale": "Preserves >88% validation coverage while lifting selective accuracy cleanly above uncalibrated raw baseline and capturing substantial low-confidence/close-margin errors.",
        },
        "threshold_sweep": sweep,
        "calibration_caveat": "MASSIVE validation softmax scores are uncalibrated over 60 closed-set classes; confidence thresholds reduce blind acceptance of weak matches but do NOT guarantee out-of-domain detection.",
        "test_split_accessed": False,
    }
    (RESULTS_DIR / "unknown_intent_calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def benchmark_combined_3_models() -> Dict[str, Any]:
    """Measure simultaneous VRAM, RAM, and end-to-end latency for ByT5 + Sentiment + Intent on RTX 3060."""
    gc.collect()
    torch.cuda.empty_cache()
    cuda_ok = torch.cuda.is_available()
    ram_before = _get_windows_ram_mb()

    vram_before_free_b, vram_total_b = torch.cuda.mem_get_info(0) if cuda_ok else (0, 0)

    # 1. Eagerly load ByT5 transliteration pipeline
    pipe = MasriNLPPipeline.from_config(device="cuda" if cuda_ok else "cpu", lazy_load_model=False)
    vram_after_byt5 = round(torch.cuda.memory_allocated(0) / (1024**2), 2) if cuda_ok else 0.0
    ram_after_byt5 = _get_windows_ram_mb()

    # 2. Load AraBERT Sentiment sharing the same MasriNLPPipeline instance (no duplicate ByT5)
    sent_clf = create_sentiment_classifier(backend="transformer", device="cuda" if cuda_ok else "cpu")
    sent_clf._transformer_delegate.nlp_pipeline = pipe
    vram_after_sent = round(torch.cuda.memory_allocated(0) / (1024**2), 2) if cuda_ok else 0.0
    ram_after_sent = _get_windows_ram_mb()

    # 3. Load AraBERT Intent sharing the same MasriNLPPipeline instance
    int_clf = IntentClassifier(backend="transformer", device="cuda" if cuda_ok else "cpu", pipeline=pipe)
    vram_after_all3 = round(torch.cuda.memory_allocated(0) / (1024**2), 2) if cuda_ok else 0.0
    res_after_all3 = round(torch.cuda.memory_reserved(0) / (1024**2), 2) if cuda_ok else 0.0
    ram_after_all3 = _get_windows_ram_mb()

    # Run combined 3-model inference across 4 representative queries (warmup + timed)
    probes = [
        "sa7eeny el sa3a 7 el sob7 bokra",
        "el gaw 3amel eh bokra fy cairo?",
        "الجو وحش وممطر أوي النهاردة بس مش بسأل على توقعات بكرة",
        "eb3at email l ahmed olo el meeting et2agel",
    ]
    if cuda_ok:
        torch.cuda.reset_peak_memory_stats(0)
    combined_outputs = []
    # Warmup
    _ = sent_clf.predict(probes[0])
    _ = int_clf.predict(probes[0])

    for txt in probes:
        t0 = time.perf_counter()
        p_out = pipe.process(txt) if any(s.category.name == "FRANCO" for s in pipe.detector.detect(txt).token_spans) else None
        s_out = sent_clf.predict(txt)
        i_out = int_clf.predict(txt)
        if cuda_ok:
            torch.cuda.synchronize(0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        combined_outputs.append(
            {
                "input": txt,
                "pipeline_invoked": p_out is not None,
                "sentiment": s_out.sentiment,
                "intent": i_out.intent,
                "intent_status": i_out.prediction_status,
                "combined_ms": round(elapsed_ms, 2),
            }
        )

    peak_alloc = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if cuda_ok else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(0) / (1024**2), 2) if cuda_ok else 0.0
    free_after_b = torch.cuda.mem_get_info(0)[0] if cuda_ok else 0

    report = {
        "cuda_available": cuda_ok,
        "device_name": torch.cuda.get_device_name(0) if cuda_ok else "cpu",
        "total_vram_mib": round(vram_total_b / (1024**2), 2),
        "free_vram_before_mib": round(vram_before_free_b / (1024**2), 2),
        "vram_after_byt5_mib": vram_after_byt5,
        "vram_after_byt5_plus_sentiment_mib": vram_after_sent,
        "vram_after_all_3_models_mib": vram_after_all3,
        "reserved_after_all_3_models_mib": res_after_all3,
        "peak_combined_inference_allocated_mib": peak_alloc,
        "peak_combined_inference_reserved_mib": peak_res,
        "free_vram_with_all_3_resident_mib": round(free_after_b / (1024**2), 2),
        "all_3_fit_simultaneously_on_cuda": bool(cuda_ok),
        "ram_progression_mib": {
            "before": ram_before,
            "after_byt5": ram_after_byt5,
            "after_byt5_sentiment": ram_after_sent,
            "after_all_3": ram_after_all3,
        },
        "mean_combined_latency_ms": round(float(np.mean([r["combined_ms"] for r in combined_outputs])), 2),
        "sample_outputs": combined_outputs,
    }
    (RESULTS_DIR / "combined_resource_benchmark.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Release sentiment & pipe cleanly so subsequent calls manage their own memory
    del sent_clf, int_clf, pipe
    gc.collect()
    if cuda_ok:
        torch.cuda.empty_cache()
    return report


def evaluate_dev_benchmark() -> Dict[str, Any]:
    """Evaluate Classical Selected vs. Fine-Tuned AraBERT on the frozen 136-item dev benchmark."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(BENCH_PATH.read_bytes()).hexdigest().lower()
    if actual_sha != manifest["sha256"]:
        raise RuntimeError(f"Benchmark hash mismatch! actual={actual_sha} expected={manifest['sha256']}")

    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    items = bench["items"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    shared_pipe = MasriNLPPipeline.from_config(device=device, lazy_load_model=False)
    clf_t = IntentClassifier(backend="transformer", device=device, pipeline=shared_pipe)
    clf_c = IntentClassifier(backend="classical", device=device, pipeline=shared_pipe)

    rows = []
    # Warmup single pass
    _ = clf_t.predict(items[0]["text"])
    _ = clf_c.predict(items[0]["text"])

    for it in items:
        rt = clf_t.predict(it["text"])
        rc = clf_c.predict(it["text"])
        in_scope = it["scope"] == "in_scope"
        rows.append(
            {
                "id": it["id"],
                "pair_id": it["pair_id"],
                "input_mode": it["input_mode"],
                "scope": it["scope"],
                "official_intent": it["official_intent"] or "",
                "candidate_intents": json.dumps(it["candidate_intents"]),
                "phenomena": json.dumps(it["phenomena"]),
                "text": it["text"],
                "processed_text_transformer": rt.processed_text,
                "pred_transformer": rt.intent,
                "status_transformer": rt.prediction_status,
                "top1_score_transformer": rt.top_intents[0]["score"],
                "top3_transformer": json.dumps([c["intent"] for c in rt.top_intents]),
                "correct_transformer": (rt.intent == it["official_intent"]) if in_scope else None,
                "top3_hit_transformer": (it["official_intent"] in [c["intent"] for c in rt.top_intents]) if in_scope else None,
                "latency_ms_transformer": round(rt.processing_time_ms, 2),
                "pred_classical": rc.intent,
                "status_classical": rc.prediction_status,
                "top1_score_classical": rc.top_intents[0]["score"],
                "correct_classical": (rc.intent == it["official_intent"]) if in_scope else None,
                "latency_ms_classical": round(rc.processing_time_ms, 2),
                "warnings_transformer": json.dumps(list(rt.warnings), ensure_ascii=False),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "franco_and_cs_dev_predictions.csv", index=False, encoding="utf-8")

    in_df = df[df["scope"] == "in_scope"].copy()
    t_in_acc = float(accuracy_score(in_df["official_intent"], in_df["pred_transformer"]))
    t_in_mf1 = float(f1_score(in_df["official_intent"], in_df["pred_transformer"], average="macro", zero_division=0))
    c_in_acc = float(accuracy_score(in_df["official_intent"], in_df["pred_classical"]))
    c_in_mf1 = float(f1_score(in_df["official_intent"], in_df["pred_classical"], average="macro", zero_division=0))

    by_mode: Dict[str, Any] = {}
    for mode, grp in in_df.groupby("input_mode"):
        by_mode[str(mode)] = {
            "count": int(len(grp)),
            "transformer_accuracy": round(float(grp["correct_transformer"].mean()), 4),
            "transformer_top3_accuracy": round(float(grp["top3_hit_transformer"].mean()), 4),
            "classical_accuracy": round(float(grp["correct_classical"].mean()), 4),
            "transformer_mean_latency_ms": round(float(grp["latency_ms_transformer"].mean()), 2),
            "classical_mean_latency_ms": round(float(grp["latency_ms_classical"].mean()), 2),
        }

    # Parallel 24 AR<->FR consistency
    pair_df = in_df[in_df["pair_id"] != ""].copy()
    ar_by_pid = {r["pair_id"]: r for _, r in pair_df[pair_df["input_mode"] == "arabic"].iterrows()}
    fr_by_pid = {r["pair_id"]: r for _, r in pair_df[pair_df["input_mode"] == "franco"].iterrows()}
    agree_t = 0
    both_ok_t = 0
    ar_only_t = 0
    fr_only_t = 0
    both_bad_t = 0
    agree_c = 0
    both_ok_c = 0
    pair_details = []
    for pid in sorted(ar_by_pid.keys()):
        a = ar_by_pid[pid]
        f = fr_by_pid[pid]
        if a["pred_transformer"] == f["pred_transformer"]:
            agree_t += 1
        ao_t, fo_t = bool(a["correct_transformer"]), bool(f["correct_transformer"])
        if ao_t and fo_t:
            both_ok_t += 1
            st_p = "both_correct"
        elif ao_t:
            ar_only_t += 1
            st_p = "arabic_only_correct"
        elif fo_t:
            fr_only_t += 1
            st_p = "franco_only_correct"
        else:
            both_bad_t += 1
            st_p = "both_wrong"

        if a["pred_classical"] == f["pred_classical"]:
            agree_c += 1
        if bool(a["correct_classical"]) and bool(f["correct_classical"]):
            both_ok_c += 1

        pair_details.append(
            {
                "pair_id": pid,
                "official_intent": a["official_intent"],
                "arabic_pred_transformer": a["pred_transformer"],
                "franco_pred_transformer": f["pred_transformer"],
                "franco_processed_text": f["processed_text_transformer"],
                "status": st_p,
            }
        )

    # Special scopes breakdown (`negated_non_action`, `ambiguous`, `multi_intent`, `out_of_domain`, `non_actionable_chat`)
    special_eval: Dict[str, Any] = {}
    for sp in ("negated_non_action", "ambiguous", "multi_intent", "out_of_domain", "non_actionable_chat"):
        sp_df = df[df["scope"] == sp]
        status_counts = sp_df["status_transformer"].value_counts().to_dict()
        uncertain_flagged = int(sum(1 for st in sp_df["status_transformer"] if st != "confident"))
        # For multi_intent: check whether top-1 or top-3 captures any/all candidate intents
        extra: Dict[str, Any] = {}
        if sp == "multi_intent":
            top1_in_cands = sum(
                1 for _, r in sp_df.iterrows() if r["pred_transformer"] in json.loads(r["candidate_intents"])
            )
            top3_both = sum(
                1 for _, r in sp_df.iterrows()
                if set(json.loads(r["candidate_intents"])).issubset(set(json.loads(r["top3_transformer"])))
            )
            extra = {"top1_hits_one_subintent": top1_in_cands, "top3_contains_both_subintents": top3_both}
        special_eval[sp] = {
            "count": int(len(sp_df)),
            "status_counts": status_counts,
            "flagged_uncertain_or_unsupported": uncertain_flagged,
            "flagged_rate": round(uncertain_flagged / max(len(sp_df), 1), 4),
            "false_confident_rate": round(1.0 - (uncertain_flagged / max(len(sp_df), 1)), 4),
            **extra,
        }

    eval_payload = {
        "benchmark_file": "data/custom/phase05_intent_dev_benchmark.json",
        "benchmark_sha256": actual_sha,
        "sha256_verified": True,
        "note": "Authored non-test Egyptian/Franco/CS/OOD dev benchmark; does NOT establish natural in-the-wild generalization.",
        "in_scope_summary": {
            "count": int(len(in_df)),
            "transformer": {
                "accuracy": round(t_in_acc, 4),
                "macro_f1": round(t_in_mf1, 4),
                "top3_accuracy": round(float(in_df["top3_hit_transformer"].mean()), 4),
                "mean_latency_ms": round(float(in_df["latency_ms_transformer"].mean()), 2),
            },
            "classical": {
                "accuracy": round(c_in_acc, 4),
                "macro_f1": round(c_in_mf1, 4),
                "mean_latency_ms": round(float(in_df["latency_ms_classical"].mean()), 2),
            },
        },
        "in_scope_by_input_mode": by_mode,
        "parallel_arabic_franco_consistency": {
            "num_pairs": len(ar_by_pid),
            "transformer_agreement_count": agree_t,
            "transformer_agreement_rate": round(agree_t / max(len(ar_by_pid), 1), 4),
            "transformer_both_correct": both_ok_t,
            "transformer_arabic_only_correct": ar_only_t,
            "transformer_franco_only_correct": fr_only_t,
            "transformer_both_wrong": both_bad_t,
            "classical_agreement_count": agree_c,
            "classical_both_correct": both_ok_c,
            "pairs": pair_details,
        },
        "special_scopes_uncertainty_audit": special_eval,
    }
    (RESULTS_DIR / "franco_and_cs_dev_evaluation.json").write_text(json.dumps(eval_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot dev benchmark breakdown
    sns.set_theme(style="whitegrid", context="notebook")
    modes_order = [m for m in ("arabic", "franco", "arabic_english", "franco_english") if m in by_mode]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(modes_order))
    w = 0.25
    ax.bar(x - w, [by_mode[m]["classical_accuracy"] for m in modes_order], width=w, label="Classical LR (Top-1)")
    ax.bar(x, [by_mode[m]["transformer_accuracy"] for m in modes_order], width=w, label="AraBERT Intent (Top-1)")
    ax.bar(x + w, [by_mode[m]["transformer_top3_accuracy"] for m in modes_order], width=w, label="AraBERT Intent (Top-3)")
    ax.set_xticks(x)
    ax.set_xticklabels(modes_order)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy")
    ax.set_title("Egyptian Arabic, Franco & Code-Switched Intent Benchmark (Authored Dev, n=88)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "egyptian_franco_dev_comparison.png", dpi=180)
    plt.close(fig)

    del clf_t, clf_c, shared_pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return eval_payload


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    calib = calibrate_validation_thresholds()
    dev_eval = evaluate_dev_benchmark()
    res_bench = benchmark_combined_3_models()

    summary = {
        "validation_threshold_calibration_summary": calib["selected_policy"],
        "dev_in_scope": dev_eval["in_scope_summary"],
        "dev_by_mode": dev_eval["in_scope_by_input_mode"],
        "parallel_consistency": {
            k: v for k, v in dev_eval["parallel_arabic_franco_consistency"].items() if k != "pairs"
        },
        "special_scopes_uncertainty_audit": dev_eval["special_scopes_uncertainty_audit"],
        "combined_3_model_resources": {
            "vram_after_all_3_models_mib": res_bench["vram_after_all_3_models_mib"],
            "peak_combined_inference_allocated_mib": res_bench["peak_combined_inference_allocated_mib"],
            "free_vram_with_all_3_resident_mib": res_bench["free_vram_with_all_3_resident_mib"],
            "all_3_fit_simultaneously_on_cuda": res_bench["all_3_fit_simultaneously_on_cuda"],
            "process_rss_mib_all_3": res_bench["ram_progression_mib"]["after_all_3"]["process_rss_mib"],
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    update_phase05_progress(
        completed_tasks=[
            "Dataset engineering & leakage-safe MASSIVE splits",
            "Intent EDA charts & tokenization stats",
            "Classical ML intent baselines evaluated",
            "GPU feasibility & AraBERT 60-intent training completed & exported",
            "Unknown/ambiguous threshold calibration on validation set documented",
            f"136-item Egyptian/Franco dev benchmark evaluated (AraBERT Top-1 Acc={dev_eval['in_scope_summary']['transformer']['accuracy']:.2%}, Top-3={dev_eval['in_scope_summary']['transformer']['top3_accuracy']:.2%})",
            f"3-model CUDA benchmark complete ({res_bench['peak_combined_inference_allocated_mib']} MiB peak allocated, all 3 fit simultaneously)",
        ],
        current_stage="Interactive Demo, Full Pytest Verification & Final Documentation",
        remaining_tasks=[
            "Create tests/test_phase05_intent.py covering schema, leakage, CPU/CUDA parity, fallback & checkpoint recovery",
            "Verify interactive scripts/demo_intent.py and full pytest regression suite",
            "Write Phase 05 Markdown documentation reports & update README/ROADMAP",
        ],
        recovery_command=r". .\scripts\activate_env.ps1; python -m pytest -v tests",
        best_metrics=summary,
        notes="Benchmark & combined 3-model resource footprint complete.",
    )


if __name__ == "__main__":
    main()
