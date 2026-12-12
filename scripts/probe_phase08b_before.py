"""Measure unmodified Phase 08 live HTTP baseline outputs and timing breakdowns before Phase 08B changes."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

BACKEND_URL = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "refinement" / "before_live_http_baseline.json"

CASES = [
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


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with httpx.Client(timeout=60.0) as client:
        # Warm-up pass
        warmup = client.post(
            f"{BACKEND_URL}/api/v1/analyze",
            json={"text": "ana kwayesa", "device": "auto", "pipeline_profile": "improved"},
        )
        warmup.raise_for_status()

        for case in CASES:
            http_ms_list = []
            engine_ms_list = []
            sample_payload: dict[str, Any] = {}
            for _ in range(3):
                t0 = time.perf_counter()
                r = client.post(
                    f"{BACKEND_URL}{case['endpoint']}",
                    json={"text": case["text"], "device": "auto", "pipeline_profile": "improved"},
                )
                elapsed = (time.perf_counter() - t0) * 1000.0
                r.raise_for_status()
                payload = r.json()
                http_ms_list.append(round(elapsed, 2))
                engine_ms_list.append(round(float(payload["total_processing_time_ms"]), 2))
                sample_payload = payload

            records.append(
                {
                    "id": case["id"],
                    "endpoint": case["endpoint"],
                    "text": case["text"],
                    "http_ms_runs": http_ms_list,
                    "http_mean_ms": round(statistics.mean(http_ms_list), 2),
                    "engine_ms_runs": engine_ms_list,
                    "engine_mean_ms": round(statistics.mean(engine_ms_list), 2),
                    "timing_breakdown_ms": sample_payload.get("timing_breakdown_ms"),
                    "detected_language": sample_payload.get("detected_language"),
                    "raw_transliteration": sample_payload.get("raw_transliteration"),
                    "code_switching_output": sample_payload.get("code_switching_output"),
                    "normalized_text": sample_payload.get("normalized_text"),
                    "language_spans": sample_payload.get("language_spans"),
                    "sentiment": sample_payload.get("sentiment"),
                    "intent": {
                        k: sample_payload.get("intent", {}).get(k)
                        for k in ("status", "intent", "scenario", "model_name", "processed_text")
                    },
                    "top_intents": sample_payload.get("top_intents"),
                    "prediction_status": sample_payload.get("prediction_status"),
                    "warnings": sample_payload.get("warnings"),
                    "models_used": sample_payload.get("models_used"),
                    "devices_used": sample_payload.get("devices_used"),
                }
            )
            print(
                f"{case['id']:25} | http={round(statistics.mean(http_ms_list),2):7.2f}ms | engine={round(statistics.mean(engine_ms_list),2):7.2f}ms | pipe={sample_payload.get('timing_breakdown_ms',{}).get('transliteration_and_code_switching',0):7.2f}ms | norm={sample_payload.get('normalized_text')}"
            )

        models_info = client.get(f"{BACKEND_URL}/api/v1/models").json()

    out = {
        "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase": "before_phase_08b",
        "cases": records,
        "models_resources": models_info.get("resources", {}),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
