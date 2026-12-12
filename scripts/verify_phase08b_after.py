"""Measure Phase 08B 'after' live HTTP outputs & latencies and compare against the baseline before snapshot."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

BACKEND_URL = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[1]
BEFORE_PATH = ROOT / "results" / "refinement" / "before_live_http_baseline.json"
OUT_PATH = ROOT / "results" / "refinement" / "after_live_http_comparison.json"


def main() -> int:
    before = json.loads(BEFORE_PATH.read_text(encoding="utf-8"))
    before_by_id = {c["id"]: c for c in before["cases"]}

    cases = [
        {"id": "franco_positive_natiga", "endpoint": "/api/v1/analyze", "text": "ana far7ana awy bel natiga"},
        {"id": "franco_only_natiga", "endpoint": "/api/v1/transliterate", "text": "ana far7ana awy bel natiga"},
        {"id": "franco_alarm_zabat", "endpoint": "/api/v1/analyze", "text": "zabat el alarm el sa3a 8"},
        {"id": "franco_alarm_only", "endpoint": "/api/v1/transliterate", "text": "zabat el alarm el sa3a 8"},
        {"id": "franco_meeting_cs", "endpoint": "/api/v1/analyze", "text": "ana 3andy meeting bokra"},
        {"id": "franco_pure_short", "endpoint": "/api/v1/analyze", "text": "ana msh fahma 7aga"},
        {"id": "mixed_sentiment_product", "endpoint": "/api/v1/analyze", "text": "الموبايل حلو بس البطارية ضعيفة"},
        {"id": "mixed_sentiment_only", "endpoint": "/api/v1/sentiment", "text": "الموبايل حلو بس البطارية ضعيفة"},
        {"id": "ood_banking_ar", "endpoint": "/api/v1/analyze", "text": "عايز أحول 2000 جنيه من حسابي البنكي"},
    ]

    comparisons = []
    with httpx.Client(timeout=60.0) as client:
        # Warm-up all 3 GPU singletons cleanly before comparable timing measurements
        client.post(f"{BACKEND_URL}/api/v1/analyze", json={"text": "ana kwayesa", "device": "auto", "pipeline_profile": "improved"}).raise_for_status()

        for case in cases:
            http_runs = []
            engine_runs = []
            sample: dict[str, Any] = {}
            for _ in range(3):
                t0 = time.perf_counter()
                r = client.post(
                    f"{BACKEND_URL}{case['endpoint']}",
                    json={"text": case["text"], "device": "auto", "pipeline_profile": "improved"},
                )
                elapsed = (time.perf_counter() - t0) * 1000.0
                r.raise_for_status()
                sample = r.json()
                http_runs.append(round(elapsed, 2))
                engine_runs.append(round(float(sample["total_processing_time_ms"]), 2))

            after_http = round(statistics.mean(http_runs), 2)
            after_eng = round(statistics.mean(engine_runs), 2)
            b = before_by_id[case["id"]]
            comparisons.append(
                {
                    "id": case["id"],
                    "endpoint": case["endpoint"],
                    "text": case["text"],
                    "before_http_mean_ms": b["http_mean_ms"],
                    "after_http_mean_ms": after_http,
                    "http_delta_ms": round(after_http - b["http_mean_ms"], 2),
                    "before_engine_mean_ms": b["engine_mean_ms"],
                    "after_engine_mean_ms": after_eng,
                    "engine_delta_ms": round(after_eng - b["engine_mean_ms"], 2),
                    "before_pipe_ms": b["timing_breakdown_ms"].get("transliteration_and_code_switching", 0.0),
                    "after_pipe_ms": sample.get("timing_breakdown_ms", {}).get("transliteration_and_code_switching", 0.0),
                    "normalized_text": sample.get("normalized_text"),
                    "raw_transliteration": sample.get("raw_transliteration"),
                    "sentiment_label": sample.get("sentiment", {}).get("sentiment"),
                    "sentiment_prediction_status": sample.get("sentiment", {}).get("prediction_status"),
                    "sentiment_margin": sample.get("sentiment", {}).get("score_margin"),
                    "intent_label": sample.get("intent", {}).get("intent"),
                    "scope_status": sample.get("prediction_status", {}).get("scope_status"),
                }
            )
            print(
                f"{case['id']:25} | before={b['http_mean_ms']:6.2f}ms -> after={after_http:6.2f}ms | delta={after_http - b['http_mean_ms']:+7.2f}ms | sent_status={sample.get('sentiment', {}).get('prediction_status')}"
            )

        # Verify opt-in raw comparison and -eer Franco fix live
        raw_optin = client.post(
            f"{BACKEND_URL}/api/v1/analyze",
            json={"text": "zabat el alarm el sa3a 8", "include_raw_transliteration": True},
        ).json()
        modeer_res = client.post(
            f"{BACKEND_URL}/api/v1/transliterate",
            json={"text": "ba3at el file lel modeer"},
        ).json()
        models_after = client.get(f"{BACKEND_URL}/api/v1/models").json()

    assert len(raw_optin["raw_transliteration"]) > 0
    assert "مدير" in modeer_res["normalized_text"]

    out = {
        "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase": "after_phase_08b",
        "comparisons": comparisons,
        "optin_raw_verification": {
            "text": "zabat el alarm el sa3a 8",
            "raw_transliteration": raw_optin["raw_transliteration"],
            "normalized_text": raw_optin["normalized_text"],
        },
        "modeer_fix_verification": {
            "text": "ba3at el file lel modeer",
            "normalized_text": modeer_res["normalized_text"],
            "spans": [s["category"] for s in modeer_res["language_spans"]],
        },
        "models_after": [
            {"key": m["model_key"], "state": m["state"], "load_count": m["load_count"], "device": m["device"]}
            for m in models_after.get("models", [])
        ],
        "resources": models_after.get("resources", {}),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"AFTER_COMPARISON_SAVED: {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
