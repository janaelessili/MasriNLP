"""Verify exported validation metrics and run CPU/CUDA smoke tests on local ByT5 weights."""

from __future__ import annotations

import csv
import ctypes
import ctypes.wintypes
import json
import os
import sys
import time
from pathlib import Path

import torch
from rapidfuzz.distance import Levenshtein

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.transliteration import ByT5Transliterator, normalize_franco_text

SMOKE_TEST_INPUTS = [
    "ana msh fahma 7aga",
    "ana 3ayza aroo7 el gam3a",
    "enta 3amel eh",
    "momken tsa3edny",
    "ana ba7eb masr",
    "el app msh sha8al",
    "3ayza a3ml cancel",
    "delwa2ty ana kwayesa",
    "el mawdo3 da gamed bgd",
    "ana mesh 3arfa a3mel eh",
]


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


def get_process_memory_mb() -> dict[str, float] | None:
    """Return current and peak Windows process RSS in MiB using kernel32/psapi."""
    if os.name != "nt":
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    k32_get_mem = getattr(kernel32, "K32GetProcessMemoryInfo", None)
    if k32_get_mem is None:
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        k32_get_mem = psapi.GetProcessMemoryInfo
    k32_get_mem.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        ctypes.wintypes.DWORD,
    ]
    k32_get_mem.restype = ctypes.wintypes.BOOL

    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    handle = kernel32.GetCurrentProcess()
    ok = k32_get_mem(handle, ctypes.byref(counters), counters.cb)
    if not ok:
        return None
    return {
        "working_set_mib": round(counters.WorkingSetSize / (1024**2), 2),
        "peak_working_set_mib": round(counters.PeakWorkingSetSize / (1024**2), 2),
        "private_pagefile_mib": round(counters.PagefileUsage / (1024**2), 2),
    }


def verify_exported_validation_metrics() -> dict:
    """Independently recompute validation metrics from exported CSV and compare to summary.json."""
    results_dir = PROJECT_ROOT / "results" / "byt5_short_expanded_v1"
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    pred_csv = results_dir / "selected_full_validation_predictions.csv"

    refs: list[str] = []
    preds: list[str] = []
    eos_flags: list[bool] = []
    with pred_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            refs.append(normalize_franco_text(row["arabic"]))
            preds.append(normalize_franco_text(row["prediction"]))
            eos_flags.append(str(row["reached_eos"]).strip().lower() == "true")

    cer = sum(Levenshtein.distance(r, p) for r, p in zip(refs, preds)) / sum(
        len(r) for r in refs
    )
    wer = sum(
        Levenshtein.distance(r.split(), p.split()) for r, p in zip(refs, preds)
    ) / sum(len(r.split()) for r in refs)
    exact_match = sum(r == p for r, p in zip(refs, preds)) / len(refs)
    eos_count = sum(eos_flags)
    eos_rate = eos_count / len(eos_flags)

    selected = summary["selected"]
    assert len(refs) == selected["Samples"] == 1692
    assert abs(cer - selected["CER"]) < 1e-12
    assert abs(wer - selected["WER"]) < 1e-12
    assert abs(exact_match - selected["Exact_Match"]) < 1e-12
    assert eos_count == selected["EOS_count"]
    assert abs(eos_rate - selected["EOS_rate"]) < 1e-12
    assert summary["test_loaded"] is False

    return {
        "samples": len(refs),
        "cer": cer,
        "wer": wer,
        "exact_match": exact_match,
        "eos_count": eos_count,
        "eos_rate": eos_rate,
        "matches_summary_json": True,
    }


def run_device_benchmark(device_name: str) -> dict:
    """Run single-item and batch inference checks on the requested device."""
    if device_name == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    mem_before = get_process_memory_mb()
    inferencer = ByT5Transliterator.from_config(device=device_name)
    load_time_s = round(inferencer.load_time_s, 3)
    mem_after_load = get_process_memory_mb()

    gpu_after_load = None
    if device_name == "cuda":
        gpu_after_load = {
            "allocated_mib": round(torch.cuda.memory_allocated() / (1024**2), 2),
            "reserved_mib": round(torch.cuda.memory_reserved() / (1024**2), 2),
        }

    # Warmup pass (excluded from single-item average, reported separately)
    t_warm = time.perf_counter()
    _ = inferencer.transliterate(SMOKE_TEST_INPUTS[0])
    warmup_ms = (time.perf_counter() - t_warm) * 1000.0

    if device_name == "cuda":
        torch.cuda.reset_peak_memory_stats()

    single_results = []
    for text in SMOKE_TEST_INPUTS:
        res = inferencer.transliterate(text)
        single_results.append(
            {
                "input": res.input_text,
                "prediction": res.prediction,
                "reached_eos": res.reached_eos,
                "latency_ms": round(res.latency_ms, 2),
                "input_tokens": res.input_token_count,
                "generated_tokens": res.generated_token_count,
            }
        )

    t_batch = time.perf_counter()
    batch_results = inferencer.transliterate_batch(SMOKE_TEST_INPUTS, batch_size=4)
    batch_total_ms = (time.perf_counter() - t_batch) * 1000.0

    batch_matches_single = all(
        s["prediction"] == b.prediction and s["reached_eos"] == b.reached_eos
        for s, b in zip(single_results, batch_results)
    )

    gpu_peak = None
    if device_name == "cuda":
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        gpu_peak = {
            "device_name": torch.cuda.get_device_name(0),
            "total_vram_mib": round(total_bytes / (1024**2), 2),
            "free_vram_after_run_mib": round(free_bytes / (1024**2), 2),
            "allocated_after_load_mib": gpu_after_load["allocated_mib"],
            "reserved_after_load_mib": gpu_after_load["reserved_mib"],
            "peak_allocated_inference_mib": round(
                torch.cuda.max_memory_allocated() / (1024**2), 2
            ),
            "peak_reserved_inference_mib": round(
                torch.cuda.max_memory_reserved() / (1024**2), 2
            ),
        }

    mem_after_run = get_process_memory_mb()

    del inferencer
    if device_name == "cuda":
        torch.cuda.empty_cache()

    latencies = [r["latency_ms"] for r in single_results]
    return {
        "device": device_name,
        "load_time_s": load_time_s,
        "warmup_ms": round(warmup_ms, 2),
        "single_mean_ms": round(sum(latencies) / len(latencies), 2),
        "single_min_ms": round(min(latencies), 2),
        "single_max_ms": round(max(latencies), 2),
        "batch4_total_ms": round(batch_total_ms, 2),
        "batch4_per_item_ms": round(batch_total_ms / len(SMOKE_TEST_INPUTS), 2),
        "batch_matches_single": batch_matches_single,
        "all_reached_eos": all(r["reached_eos"] for r in single_results),
        "process_memory_before": mem_before,
        "process_memory_after_load": mem_after_load,
        "process_memory_after_run": mem_after_run,
        "gpu_memory": gpu_peak,
        "predictions": single_results,
    }


def main() -> None:
    metrics_check = verify_exported_validation_metrics()
    print("=== EXPORTED VALIDATION METRICS VERIFIED ===")
    print(json.dumps(metrics_check, indent=2))

    report: dict = {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "exported_validation_check": metrics_check,
        "runs": {},
    }

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")

    for dev in devices:
        print(f"\n=== RUNNING {dev.upper()} SMOKE TEST ===")
        run_info = run_device_benchmark(dev)
        report["runs"][dev] = run_info
        print(json.dumps({k: v for k, v in run_info.items() if k != "predictions"}, indent=2))
        for item in run_info["predictions"]:
            print(
                f"  [{item['latency_ms']:>7.2f} ms | eos={item['reached_eos']}] "
                f"{item['input']} -> {item['prediction']}"
            )

    if "cpu" in report["runs"] and "cuda" in report["runs"]:
        cpu_preds = [x["prediction"] for x in report["runs"]["cpu"]["predictions"]]
        cuda_preds = [x["prediction"] for x in report["runs"]["cuda"]["predictions"]]
        report["cpu_cuda_exact_agreement"] = cpu_preds == cuda_preds
        print("\nCPU vs CUDA exact agreement:", report["cpu_cuda_exact_agreement"])

    out_path = PROJECT_ROOT / "results" / "byt5_short_expanded_v1" / "local_smoke_test_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved smoke test report to: {out_path}")


if __name__ == "__main__":
    main()
