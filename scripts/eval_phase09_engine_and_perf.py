"""Stages 4 & 5: Frozen MasriEngine integrated evaluation, oracle propagation, and CUDA/CPU performance."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import platform
import re
import statistics
import sys
import time
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine import MasriEngine, create_engine, get_process_and_system_memory
from src.sentiment.preprocessing import CANONICAL_LABELS

OUT_DIR = PROJECT_ROOT / "results" / "final_evaluation"
CUSTOM_DIR = PROJECT_ROOT / "data" / "custom"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _lat_stats(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    s = sorted(vals)
    idx95 = max(0, min(len(s) - 1, int(0.95 * len(s)) - 1))
    return {
        "count": len(vals),
        "mean": round(statistics.mean(vals), 2),
        "median": round(statistics.median(vals), 2),
        "p95": round(s[idx95], 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }


def _contains_token_exact(haystack: str, token: str) -> bool:
    if re.search(r"[A-Za-z]", token):
        return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", haystack))
    return token in haystack


def evaluate_supplementary_challenge(eng: MasriEngine) -> Dict[str, Any]:
    chal_path = CUSTOM_DIR / "phase09_supplementary_challenge.json"
    man_path = CUSTOM_DIR / "phase09_supplementary_challenge.manifest.json"
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    assert _sha256(chal_path) == manifest["sha256"], "Challenge file changed after manifest freeze!"
    items = json.loads(chal_path.read_text(encoding="utf-8"))["items"]

    records: List[Dict[str, Any]] = []
    oracle_pairs: List[Dict[str, Any]] = []
    lang_ok = 0
    prot_total = 0
    prot_kept = 0
    offset_errs = 0
    sent_true: List[str] = []
    sent_pred: List[str] = []
    sent_statuses: List[str] = []
    intent_true: List[str] = []
    intent_pred: List[str] = []
    scope_ok = 0
    scope_tot = 0
    actionable_ok = 0
    actionable_tot = 0

    for it in items:
        res = eng.analyze(it["text"]).to_dict()
        for sp in res["language_spans"]:
            if res["original_text"][sp["start"] : sp["end"]] != sp["text"]:
                offset_errs += 1
        l_match = res["detected_language"] == it["expected_lang"]
        if l_match:
            lang_ok += 1

        check_str = res["normalized_text"] or res["original_text"]
        lost_tokens: List[str] = []
        for sub in it["protected_substrings"]:
            prot_total += 1
            if _contains_token_exact(check_str, sub):
                prot_kept += 1
            else:
                lost_tokens.append(sub)

        if it["expected_sentiment"] is not None:
            sent_true.append(it["expected_sentiment"])
            sent_pred.append(res["sentiment"]["sentiment"])
            sent_statuses.append(str(res["sentiment"].get("prediction_status", "confident")))

        if it["expected_intent"] is not None:
            intent_true.append(it["expected_intent"])
            intent_pred.append(res["intent"]["intent"])

        ps = res["prediction_status"]
        act_match: Any = None
        if it["expected_actionable"] is not None:
            actionable_tot += 1
            act_match = bool(ps["is_actionable_candidate"]) == bool(it["expected_actionable"])
            if act_match:
                actionable_ok += 1

        sg = it["expected_scope_group"]
        if sg in {"actionable", "non_actionable", "out_of_scope", "multi_intent"}:
            scope_tot += 1
            st = ps["scope_status"]
            sg_hit = (
                (sg == "actionable" and bool(ps["is_actionable_candidate"]) and st == "in_scope_candidate")
                or (sg == "non_actionable" and not bool(ps["is_actionable_candidate"]))
                or (sg == "out_of_scope" and not bool(ps["is_actionable_candidate"]) and st in {"possible_out_of_scope", "uncertain", "ambiguous"})
                or (sg == "multi_intent" and st == "possible_multi_intent")
            )
            if sg_hit:
                scope_ok += 1

        records.append(
            {
                "id": it["id"],
                "category": it["category"],
                "input_text": it["text"],
                "expected_lang": it["expected_lang"],
                "detected_lang": res["detected_language"],
                "lang_match": l_match,
                "normalized_text": res["normalized_text"],
                "lost_protected_tokens": lost_tokens,
                "expected_sentiment": it["expected_sentiment"],
                "pred_sentiment": res["sentiment"]["sentiment"],
                "sentiment_status": res["sentiment"].get("prediction_status"),
                "sentiment_margin": res["sentiment"].get("score_margin"),
                "expected_intent": it["expected_intent"],
                "pred_intent": res["intent"]["intent"],
                "top3_intents": [c["intent"] for c in res["top_intents"]],
                "intent_model_status": ps["model_prediction_status"],
                "scope_status": ps["scope_status"],
                "is_actionable_candidate": ps["is_actionable_candidate"],
                "expected_actionable": it["expected_actionable"],
                "actionable_match": act_match,
                "total_ms": res["total_processing_time_ms"],
            }
        )

        # Paired Oracle Arabic vs Pipeline Franco/Code-Switched comparison
        if it.get("oracle_arabic_text"):
            ora = eng.analyze(it["oracle_arabic_text"]).to_dict()
            oracle_pairs.append(
                {
                    "id": it["id"],
                    "franco_or_cs_input": it["text"],
                    "pipeline_output": res["normalized_text"],
                    "oracle_arabic": it["oracle_arabic_text"],
                    "expected_sentiment": it["expected_sentiment"],
                    "pipeline_sentiment": res["sentiment"]["sentiment"],
                    "oracle_sentiment": ora["sentiment"]["sentiment"],
                    "sentiment_propagated_agreement": res["sentiment"]["sentiment"] == ora["sentiment"]["sentiment"],
                    "expected_intent": it["expected_intent"],
                    "pipeline_intent": res["intent"]["intent"],
                    "oracle_intent": ora["intent"]["intent"],
                    "intent_propagated_agreement": res["intent"]["intent"] == ora["intent"]["intent"],
                    "pipeline_scope": res["prediction_status"]["scope_status"],
                    "oracle_scope": ora["prediction_status"]["scope_status"],
                }
            )

    # Validation checks on invalid/boundary inputs
    guard_checks: Dict[str, bool] = {}
    for gname, bad_txt in [("empty_string", ""), ("whitespace_only", "   "), ("oversized_2005_chars", "a" * 2005)]:
        try:
            eng.analyze(bad_txt)
            guard_checks[gname] = False
        except ValueError:
            guard_checks[gname] = True

    return {
        "benchmark_sha256": manifest["sha256"],
        "num_items": len(items),
        "language_detection_accuracy": round(lang_ok / max(len(items), 1), 6),
        "protected_token_preservation_rate": round(prot_kept / max(prot_total, 1), 6),
        "protected_tokens_kept": prot_kept,
        "protected_tokens_total": prot_total,
        "offset_invariance_errors": offset_errs,
        "sentiment_accuracy": round(float(accuracy_score(sent_true, sent_pred)), 6) if sent_true else None,
        "sentiment_macro_f1": round(float(f1_score(sent_true, sent_pred, labels=list(CANONICAL_LABELS), average="macro", zero_division=0)), 6) if sent_true else None,
        "sentiment_uncertain_flagged_count": sum(1 for s in sent_statuses if s == "uncertain"),
        "intent_actionable_subset_accuracy": round(float(accuracy_score(intent_true, intent_pred)), 6) if intent_true else None,
        "intent_actionable_subset_count": len(intent_true),
        "actionability_accuracy": round(actionable_ok / max(actionable_tot, 1), 6),
        "scope_group_accuracy": round(scope_ok / max(scope_tot, 1), 6),
        "input_validation_guards": guard_checks,
        "oracle_propagation_summary": {
            "num_paired_cases": len(oracle_pairs),
            "sentiment_pipeline_matches_oracle": sum(1 for p in oracle_pairs if p["sentiment_propagated_agreement"]),
            "intent_pipeline_matches_oracle": sum(1 for p in oracle_pairs if p["intent_propagated_agreement"]),
        },
        "oracle_propagation_pairs": oracle_pairs,
        "item_results": records,
    }


def evaluate_frozen_p06_dev(eng: MasriEngine) -> Dict[str, Any]:
    path = CUSTOM_DIR / "phase06_eval_benchmark.json"
    man = json.loads((CUSTOM_DIR / "phase06_eval_benchmark.manifest.json").read_text(encoding="utf-8"))
    assert _sha256(path) == man["sha256"]
    examples = json.loads(path.read_text(encoding="utf-8"))["examples"]

    lang_ok = 0
    eng_kept = 0
    eng_tot = 0
    st_kept = 0
    st_tot = 0
    s_true: List[str] = []
    s_pred: List[str] = []
    i_true: List[str] = []
    i_pred: List[str] = []
    special_tot = 0
    special_fa = 0

    for ex in examples:
        res = eng.analyze(ex["text"]).to_dict()
        if res["detected_language"] == ex["expected_language"]:
            lang_ok += 1
        check_t = res["normalized_text"] or res["original_text"]
        for tok in ex["protected_english"]:
            eng_tot += 1
            if _contains_token_exact(check_t, tok):
                eng_kept += 1
        for tok in ex["protected_structured"]:
            st_tot += 1
            if _contains_token_exact(check_t, tok):
                st_kept += 1
        if ex["expected_sentiment"] is not None:
            s_true.append(ex["expected_sentiment"])
            s_pred.append(res["sentiment"]["sentiment"])
        ps = res["prediction_status"]
        if ex["scope"] == "in_scope" and ex["official_intent"] is not None:
            i_true.append(ex["official_intent"])
            i_pred.append(res["intent"]["intent"])
        elif ex["scope"] in {"negated_non_action", "non_actionable", "out_of_scope", "multi_intent", "ambiguous"}:
            special_tot += 1
            if ps["is_actionable_candidate"] and ps["scope_status"] == "in_scope_candidate":
                special_fa += 1

    return {
        "disclosure": "Authored Phase 06 development benchmark (disjoint from Phase 03-05 & locked tests); NOT independent test data.",
        "n": len(examples),
        "sentence_language_accuracy": round(lang_ok / max(len(examples), 1), 6),
        "english_preservation_rate": round(eng_kept / max(eng_tot, 1), 6),
        "structured_preservation_rate": round(st_kept / max(st_tot, 1), 6),
        "sentiment_accuracy": round(float(accuracy_score(s_true, s_pred)), 6),
        "sentiment_macro_f1": round(float(f1_score(s_true, s_pred, labels=list(CANONICAL_LABELS), average="macro", zero_division=0)), 6),
        "intent_in_scope_accuracy": round(float(accuracy_score(i_true, i_pred)), 6),
        "special_false_acceptance_rate": round(special_fa / max(special_tot, 1), 6),
    }


def benchmark_device(device: str) -> Dict[str, Any]:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.init()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

    t_eng0 = time.perf_counter()
    eng = create_engine(pipeline_profile="improved", device=device)
    init_ms = round((time.perf_counter() - t_eng0) * 1000.0, 2)

    ar_prompts = [
        "الأكل وصل بسرعة وطعمه حلو جدا",
        "صحيني بكرة الساعة 6 الصبح",
        "عايز أحول 2000 جنيه من حسابي البنكي",
        "التطبيق بطيء شوية بس التصميم مرتب",
        "طفي النور لو سمحت",
    ]
    fr_prompts = [
        "ana far7ana awy bel natiga",
        "ana 3andy meeting bokra el sa3a 8",
        "el khedma batee2a gdn w msh sha8ala",
        "eb3at el report lel manager 3al email",
        "zabot el alarm el sa3a 7 el sob7",
    ]

    # Cold Arabic call (triggers lazy AraBERT sentiment + intent load, skips ByT5)
    t_c_ar0 = time.perf_counter()
    _ = eng.analyze(ar_prompts[0])
    cold_arabic_plus_models_ms = round((time.perf_counter() - t_c_ar0) * 1000.0, 2)

    # Cold Franco call (triggers lazy ByT5 load)
    t_c_fr0 = time.perf_counter()
    _ = eng.analyze(fr_prompts[0])
    cold_franco_plus_byt5_ms = round((time.perf_counter() - t_c_fr0) * 1000.0, 2)

    # Warm Arabic benchmark (10 iterations)
    ar_warm: List[float] = []
    for i in range(10):
        res = eng.analyze(ar_prompts[i % len(ar_prompts)])
        ar_warm.append(res.total_processing_time_ms)

    # Warm Franco/Code-Switching benchmark without 2nd raw pass (default) vs with opt-in raw pass
    fr_warm_no_raw: List[float] = []
    fr_warm_with_raw: List[float] = []
    for i in range(10):
        p = fr_prompts[i % len(fr_prompts)]
        res1 = eng.analyze(p, include_raw_transliteration=False)
        res2 = eng.analyze(p, include_raw_transliteration=True)
        fr_warm_no_raw.append(res1.total_processing_time_ms)
        fr_warm_with_raw.append(res2.total_processing_time_ms)

    # Concurrent safe test (4 workers, 8 mixed requests)
    mix_inputs = ar_prompts[:4] + fr_prompts[:4]
    t_conc0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        conc_results = list(pool.map(lambda s: eng.analyze(s).to_dict(), mix_inputs))
    conc_wall_ms = round((time.perf_counter() - t_conc0) * 1000.0, 2)

    reg_loaded = eng.registry.loaded_components()
    reg_fallbacks = eng.registry.fallback_history()
    mem = get_process_and_system_memory()
    peak_vram_alloc = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if device == "cuda" and torch.cuda.is_available() else 0.0
    peak_vram_res = round(torch.cuda.max_memory_reserved(0) / (1024**2), 2) if device == "cuda" and torch.cuda.is_available() else 0.0

    extra_evals: Dict[str, Any] = {}
    if device == "cuda":
        extra_evals["supplementary_challenge"] = evaluate_supplementary_challenge(eng)
        extra_evals["phase06_dev_benchmark"] = evaluate_frozen_p06_dev(eng)

    del eng
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "device": device,
        "engine_shell_init_ms": init_ms,
        "cold_arabic_with_arabert_load_ms": cold_arabic_plus_models_ms,
        "cold_franco_with_byt5_load_ms": cold_franco_plus_byt5_ms,
        "warm_arabic_no_byt5_ms": _lat_stats(ar_warm),
        "warm_franco_cs_default_no_raw_ms": _lat_stats(fr_warm_no_raw),
        "warm_franco_cs_optin_with_raw_ms": _lat_stats(fr_warm_with_raw),
        "combined_warm_20_requests_ms": _lat_stats(ar_warm + fr_warm_no_raw),
        "raw_diagnostic_overhead_mean_ms": round(statistics.mean(fr_warm_with_raw) - statistics.mean(fr_warm_no_raw), 2),
        "concurrent_8req_4workers_wall_ms": conc_wall_ms,
        "concurrent_all_ok": len(conc_results) == 8 and all(not r["is_simulation"] for r in conc_results),
        "model_load_counts": dict(reg_loaded["load_counts"]),
        "fallback_count": len(reg_fallbacks),
        "peak_process_rss_mib": mem.get("process_peak_rss_mib"),
        "process_rss_mib": mem.get("process_rss_mib"),
        "peak_cuda_allocated_mib": peak_vram_alloc,
        "peak_cuda_reserved_mib": peak_vram_res,
        **extra_evals,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cuda_res = benchmark_device("cuda") if torch.cuda.is_available() else None
    cpu_res = benchmark_device("cpu")

    now_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    # Also incorporate historical dev benchmark summary file pointers cleanly
    p03_hist = json.loads((PROJECT_ROOT / "results/phase03_pipeline_benchmark.json").read_text(encoding="utf-8")) if (PROJECT_ROOT / "results/phase03_pipeline_benchmark.json").is_file() else {}
    p06_hist = json.loads((PROJECT_ROOT / "results/engine/phase06_eval_results.json").read_text(encoding="utf-8")) if (PROJECT_ROOT / "results/engine/phase06_eval_results.json").is_file() else {}

    integrated_payload = {
        "evaluated_utc": now_utc,
        "population_separation_notice": "Development benchmarks and Phase 09 supplementary challenge are strictly distinct from locked independent test splits (Egyptian-SFT 1,800; ASTD 997; MASSIVE 2,974).",
        "supplementary_challenge_24": cuda_res.pop("supplementary_challenge", None) if cuda_res else None,
        "phase06_dev_64_live_recheck": cuda_res.pop("phase06_dev_benchmark", None) if cuda_res else None,
        "historical_dev_benchmarks_summary": {
            "phase03_dev_92": p03_hist.get("enhanced_pipeline") or p03_hist.get("metrics"),
            "phase06_before_after_phase03": p06_hist.get("before_after_phase03"),
        },
    }
    (OUT_DIR / "integrated_engine_evaluation.json").write_text(
        json.dumps(integrated_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    perf_payload = {
        "evaluated_utc": now_utc,
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "total_vram_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 2) if torch.cuda.is_available() else 0.0,
        },
        "cuda_engine": cuda_res,
        "cpu_engine": cpu_res,
        "historical_phase07_http_latency_ref": json.loads(
            (PROJECT_ROOT / "results/refinement/after_live_http_comparison.json").read_text(encoding="utf-8")
        )["comparisons"],
    }
    (OUT_DIR / "computational_performance.json").write_text(
        json.dumps(perf_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        "ENGINE_PERF_OK",
        "chal_lang=", integrated_payload["supplementary_challenge_24"]["language_detection_accuracy"] if integrated_payload["supplementary_challenge_24"] else None,
        "chal_prot=", integrated_payload["supplementary_challenge_24"]["protected_token_preservation_rate"] if integrated_payload["supplementary_challenge_24"] else None,
        "cuda_warm_ar=", cuda_res["warm_arabic_no_byt5_ms"]["mean"] if cuda_res else None,
        "cuda_warm_fr=", cuda_res["warm_franco_cs_default_no_raw_ms"]["mean"] if cuda_res else None,
        "cpu_warm_fr=", cpu_res["warm_franco_cs_default_no_raw_ms"]["mean"],
    )


if __name__ == "__main__":
    main()
