"""Live HTTP verification, OpenAPI export, and API latency/concurrency benchmark against http://127.0.0.1:8000."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results" / "backend"
DOCS_DIR = PROJECT_ROOT / "docs"
BASE_URL = "http://127.0.0.1:8000"


def _percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = max(0, min(len(s) - 1, int(p * len(s)) - 1))
    return round(s[idx], 2)


def _stats(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": len(vals),
        "mean": round(statistics.mean(vals), 2),
        "median": round(statistics.median(vals), 2),
        "p95": _percentile(vals, 0.95),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }


def _http_call(client: httpx.Client, method: str, path: str, json_body: Any = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    resp = client.request(method, f"{BASE_URL}{path}", json=json_body, timeout=60.0)
    http_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "status_code": resp.status_code,
        "http_latency_ms": http_ms,
        "headers": {
            "x-request-id": resp.headers.get("x-request-id"),
            "x-process-time-ms": resp.headers.get("x-process-time-ms"),
        },
        "body": resp.json(),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    with httpx.Client() as client:
        # 1. Initial discovery & lazy check + OpenAPI export
        health = _http_call(client, "GET", "/api/v1/health")
        ready_initial = _http_call(client, "GET", "/api/v1/ready")
        models_initial = _http_call(client, "GET", "/api/v1/models")
        capabilities = _http_call(client, "GET", "/api/v1/capabilities")
        intents = _http_call(client, "GET", "/api/v1/intents")
        openapi = _http_call(client, "GET", "/openapi.json")

        assert health["status_code"] == 200
        assert ready_initial["status_code"] == 200
        assert ready_initial["body"]["ready"] is True
        assert ready_initial["body"]["components"]["byt5_transliteration"]["state"] == "unloaded_lazy"
        assert ready_initial["body"]["components"]["sentiment_transformer"]["state"] == "unloaded_lazy"
        assert ready_initial["body"]["components"]["intent_transformer"]["state"] == "unloaded_lazy"

        openapi_text = json.dumps(openapi["body"], indent=2, ensure_ascii=False) + "\n"
        (DOCS_DIR / "openapi_v1.json").write_text(openapi_text, encoding="utf-8")
        (RESULTS_DIR / "openapi_v1.json").write_text(openapi_text, encoding="utf-8")

        # 2. First pure-Arabic cold request -> verify ByT5 stays unloaded_lazy!
        cold_arabic = _http_call(client, "POST", "/api/v1/analyze", {"text": "انا مبسوطة أوي بالنتيجة"})
        ready_after_arabic = _http_call(client, "GET", "/api/v1/ready")

        # 3. Execute all 12 required live examples cleanly
        example_specs = [
            ("ex_01_arabic_positive", "POST", "/api/v1/analyze", {"text": "انا مبسوطة أوي بالنتيجة"}),
            ("ex_02_franco_translit", "POST", "/api/v1/transliterate", {"text": "ana msh fahma 7aga"}),
            ("ex_03_franco_cs_meeting", "POST", "/api/v1/analyze", {"text": "ana 3andy meeting bokra"}),
            ("ex_04_franco_alarm", "POST", "/api/v1/analyze", {"text": "zabot el alarm el sa3a 8"}),
            ("ex_05_franco_app_down", "POST", "/api/v1/analyze", {"text": "el app msh sha8al"}),
            ("ex_06_arabic_mixed_sent", "POST", "/api/v1/sentiment", {"text": "الموبايل حلو بس البطارية ضعيفة"}),
            ("ex_07_english_cancel", "POST", "/api/v1/intent", {"text": "Please cancel my meeting tomorrow."}),
            (
                "ex_08_structured_url_email_num",
                "POST",
                "/api/v1/analyze",
                {"text": "eb3at el file 3ala sara@masrinlp.eg aw https://masrinlp.eg/v1 el sa3a 9"},
            ),
            (
                "ex_09_negated_non_actionable",
                "POST",
                "/api/v1/intent",
                {"text": "الجو وحش النهاردة بس أنا مش بسأل على توقعات الطقس دلوقتي"},
            ),
            (
                "ex_10_unsupported_ood_bank",
                "POST",
                "/api/v1/intent",
                {"text": "عايز أحول 2000 جنيه من حسابي البنكي لكريدت كارد تاني"},
            ),
            ("ex_11_empty_invalid", "POST", "/api/v1/analyze", {"text": ""}),
            ("ex_12_oversized_invalid", "POST", "/api/v1/analyze", {"text": "a" * 2005}),
        ]

        live_examples: List[Dict[str, Any]] = []
        byt5_before_single_pass = _http_call(client, "GET", "/api/v1/models")["body"]["resources"]["pipeline_stats"]["improved"]["byt5_invocation_count"]
        sp_call = _http_call(client, "POST", "/api/v1/analyze", {"text": "el alarm bokra el sa3a 8"})
        byt5_after_single_pass = _http_call(client, "GET", "/api/v1/models")["body"]["resources"]["pipeline_stats"]["improved"]["byt5_invocation_count"]
        single_pass_byt5_delta = byt5_after_single_pass - byt5_before_single_pass

        for label, method, path, payload in example_specs:
            if label == "ex_01_arabic_positive":
                res = cold_arabic
            else:
                res = _http_call(client, method, path, payload)
            live_examples.append({"label": label, "endpoint": path, "request": payload, "response": res})

        (RESULTS_DIR / "live_http_examples.json").write_text(
            json.dumps(
                {
                    "health": health,
                    "ready_initial": ready_initial,
                    "ready_after_first_arabic": ready_after_arabic,
                    "models_initial": models_initial["body"],
                    "capabilities": capabilities["body"],
                    "intents_summary": {
                        "total_intents": intents["body"]["total_intents"],
                        "total_scenarios": intents["body"]["total_scenarios"],
                    },
                    "single_pass_analyze_byt5_increment": single_pass_byt5_delta,
                    "examples": live_examples,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        # 4. Performance Benchmarks
        arabic_probes = [
            "انا مبسوطة أوي بالنتيجة",
            "الموبايل حلو بس البطارية ضعيفة",
            "صحيني الساعة سبعة الصبح بكرة",
            "الجو وحش النهاردة بس مش بسأل على الطقس",
            "ابعت الإيميل للتيم دلوقتي",
            "Please cancel my meeting tomorrow.",
        ]
        franco_probes = [
            "ana msh fahma 7aga",
            "ana 3andy meeting bokra",
            "zabot el alarm el sa3a 8",
            "el app msh sha8al",
            "etfa el lights fel bedroom",
            "eb3at el report lel manager 3al email",
        ]

        # Warm CUDA Sequential (2 passes x 12 = 24 requests)
        cuda_all_http: List[float] = []
        cuda_ar_http: List[float] = []
        cuda_fr_http: List[float] = []
        for p in arabic_probes * 2:
            r = _http_call(client, "POST", "/api/v1/analyze", {"text": p, "device": "cuda"})
            cuda_all_http.append(r["http_latency_ms"])
            cuda_ar_http.append(r["http_latency_ms"])
        for p in franco_probes * 2:
            r = _http_call(client, "POST", "/api/v1/analyze", {"text": p, "device": "cuda"})
            cuda_all_http.append(r["http_latency_ms"])
            cuda_fr_http.append(r["http_latency_ms"])

        cuda_only_models_snap = _http_call(client, "GET", "/api/v1/models")["body"]

        # CPU vs CUDA HTTP comparison (4 Arabic + 4 Franco)
        cpu_probes = arabic_probes[:4] + franco_probes[:4]
        cpu_http: List[float] = []
        for p in cpu_probes:
            r = _http_call(client, "POST", "/api/v1/analyze", {"text": p, "device": "cpu"})
            cpu_http.append(r["http_latency_ms"])

        # Single-Task vs Full-Analysis HTTP comparison (CUDA default)
        detect_lats = [_http_call(client, "POST", "/api/v1/detect-language", {"text": p})["http_latency_ms"] for p in franco_probes]
        norm_lats = [_http_call(client, "POST", "/api/v1/normalize", {"text": p})["http_latency_ms"] for p in arabic_probes]
        sent_ar_lats = [_http_call(client, "POST", "/api/v1/sentiment", {"text": p})["http_latency_ms"] for p in arabic_probes]
        int_ar_lats = [_http_call(client, "POST", "/api/v1/intent", {"text": p})["http_latency_ms"] for p in arabic_probes]
        trans_fr_lats = [_http_call(client, "POST", "/api/v1/transliterate", {"text": p})["http_latency_ms"] for p in franco_probes]

    # 5. Concurrent Safe Load (8 concurrent requests matching queue capacity 4+4=8)
    def _post_worker(txt: str) -> Dict[str, Any]:
        with httpx.Client() as c:
            return _http_call(c, "POST", "/api/v1/analyze", {"text": txt})

    conc_8_inputs = (arabic_probes[:4] + franco_probes[:4])
    t_c0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        conc_8_res = list(pool.map(_post_worker, conc_8_inputs))
    conc_8_wall_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)

    # 6. Overload Stress Test (20 simultaneous Franco requests -> exceed max_concurrent=4 + max_queued=4 = 8 -> expect real 503s!)
    overload_inputs = franco_probes * 3 + franco_probes[:2]  # 20 heavy requests
    t_ov0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=20) as pool:
        ov_res = list(pool.map(_post_worker, overload_inputs))
    ov_wall_ms = round((time.perf_counter() - t_ov0) * 1000.0, 2)
    ov_200 = sum(1 for r in ov_res if r["status_code"] == 200)
    ov_503 = sum(1 for r in ov_res if r["status_code"] == 503)

    with httpx.Client() as client:
        models_final = _http_call(client, "GET", "/api/v1/models")["body"]
        ready_final = _http_call(client, "GET", "/api/v1/ready")["body"]

    # Load Phase 06 direct engine reference for clean apples-to-apples context
    p06_perf = {}
    p06_perf_path = PROJECT_ROOT / "results" / "engine" / "performance_and_concurrency_benchmark.json"
    if p06_perf_path.is_file():
        p06_perf = json.loads(p06_perf_path.read_text(encoding="utf-8"))

    perf_payload = {
        "cold_and_lazy_verification": {
            "ready_before_first_inference": ready_initial["body"]["components"],
            "first_arabic_cold_http_ms": cold_arabic["http_latency_ms"],
            "byt5_state_after_arabic_only": ready_after_arabic["body"]["components"]["byt5_transliteration"]["state"],
            "first_franco_load_http_ms": live_examples[1]["response"]["http_latency_ms"],
            "single_pass_analyze_byt5_increment": single_pass_byt5_delta,
        },
        "cuda_http_warm": {
            "overall_ms": _stats(cuda_all_http),
            "arabic_english_no_byt5_ms": _stats(cuda_ar_http),
            "franco_with_byt5_ms": _stats(cuda_fr_http),
        },
        "cpu_http_warm": {
            "overall_8_items_ms": _stats(cpu_http),
            "arabic_4_items_ms": _stats(cpu_http[:4]),
            "franco_4_items_ms": _stats(cpu_http[4:]),
        },
        "single_task_vs_full_http_ms": {
            "detect_language_franco_6": _stats(detect_lats),
            "normalize_arabic_6": _stats(norm_lats),
            "sentiment_arabic_6": _stats(sent_ar_lats),
            "intent_arabic_6": _stats(int_ar_lats),
            "transliterate_franco_6": _stats(trans_fr_lats),
            "full_analyze_arabic_12": _stats(cuda_ar_http),
            "full_analyze_franco_12": _stats(cuda_fr_http),
        },
        "concurrency_within_limit": {
            "workers": 8,
            "requests": len(conc_8_res),
            "http_200_count": sum(1 for r in conc_8_res if r["status_code"] == 200),
            "wall_time_ms": conc_8_wall_ms,
            "latency_ms": _stats([r["http_latency_ms"] for r in conc_8_res]),
        },
        "overload_behavior_test": {
            "workers": 20,
            "requests": len(ov_res),
            "http_200_count": ov_200,
            "http_503_overloaded_count": ov_503,
            "wall_time_ms": ov_wall_ms,
            "sample_503_error": next((r["body"] for r in ov_res if r["status_code"] == 503), None),
        },
        "server_resources_cuda_only": cuda_only_models_snap.get("resources"),
        "server_resources_final": {
            "ready": ready_final,
            "models_inventory": models_final,
        },
        "direct_masri_engine_phase06_reference": {
            "cuda_warm_overall_mean_ms": p06_perf.get("cuda_engine", {}).get("warm_overall_ms", {}).get("mean"),
            "cuda_arabic_mean_ms": p06_perf.get("cuda_engine", {}).get("warm_arabic_english_no_byt5_ms", {}).get("mean"),
            "cuda_franco_mean_ms": p06_perf.get("cuda_engine", {}).get("warm_franco_with_byt5_ms", {}).get("mean"),
            "note": "Direct engine numbers reflect Phase 06 mixed probe set; HTTP numbers reflect FastAPI JSON/Pydantic + Uvicorn localhost overhead on this benchmark's probe sets.",
        },
    }
    (RESULTS_DIR / "http_performance_benchmark.json").write_text(
        json.dumps(perf_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"HTTP_BENCH_OK | CUDA warm ar/fr mean: {perf_payload['cuda_http_warm']['arabic_english_no_byt5_ms']['mean']} / {perf_payload['cuda_http_warm']['franco_with_byt5_ms']['mean']} ms | overload 200/503={ov_200}/{ov_503} | single_pass_delta={single_pass_byt5_delta}")


if __name__ == "__main__":
    main()
