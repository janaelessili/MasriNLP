"""Live full-stack HTTP end-to-end verification script for MasriNLP Phase 08.

Requires both local servers running:
  - Backend: http://127.0.0.1:8000
  - Frontend: http://localhost:5173

Writes verified structured evidence to results/frontend/live_fullstack_e2e.json
without modifying models, datasets, or user privacy defaults.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx

FRONTEND_URL = "http://localhost:5173"
BACKEND_URL = "http://127.0.0.1:8000"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "results" / "frontend" / "live_fullstack_e2e.json"

REPRESENTATIVE_INPUTS = [
    {"id": "franco_basic", "category": "franco", "text": "ana msh fahma 7aga"},
    {"id": "cs_meeting", "category": "code_switching", "text": "ana 3andy meeting bokra"},
    {"id": "franco_alarm", "category": "code_switching", "text": "zabot el alarm el sa3a 8"},
    {"id": "cs_app_down", "category": "code_switching", "text": "el app msh sha8al"},
    {"id": "franco_happy", "category": "franco", "text": "ana far7ana awy"},
    {"id": "arabic_positive", "category": "arabic", "text": "أنا مبسوطة أوي بالنتيجة"},
    {"id": "arabic_mixed", "category": "arabic", "text": "الموبايل حلو بس البطارية ضعيفة"},
    {"id": "cs_email", "category": "code_switching", "text": "eb3at el report lel manager 3al email"},
    {
        "id": "structured_tokens",
        "category": "structured",
        "text": "eb3at el file 3ala sara@masrinlp.eg aw https://masrinlp.eg/v1 el sa3a 9",
    },
    {
        "id": "negated_non_action",
        "category": "scope_edge",
        "text": "الجو وحش النهاردة بس أنا مش بسأل على توقعات الطقس دلوقتي",
    },
    {
        "id": "ood_banking",
        "category": "scope_edge",
        "text": "عايز أحول 2000 جنيه من حسابي البنكي لكريدت كارد تاني",
    },
    {"id": "english_only", "category": "english", "text": "Please cancel my meeting tomorrow."},
    {"id": "ambiguous_short", "category": "scope_edge", "text": "بكرة"},
]


def main() -> int:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frontend_url": FRONTEND_URL,
        "backend_url": BACKEND_URL,
        "frontend_checks": {},
        "system_endpoints": {},
        "cors_preflight": {},
        "validation_checks": {},
        "representative_analyses": [],
        "task_specific_checks": {},
        "cpu_override_check": {},
        "post_inference_resources": {},
        "assertions": [],
        "passed": False,
    }

    assertions: list[dict[str, Any]] = []

    def check(name: str, condition: bool, detail: Any = None) -> None:
        assertions.append({"name": name, "passed": bool(condition), "detail": detail})
        if not condition:
            raise AssertionError(f"Check failed [{name}]: {detail}")

    with httpx.Client(timeout=120.0) as client:
        # 1. Frontend Vite SPA routes
        spa_routes = [
            "/",
            "/workspace",
            "/franco",
            "/text-processing",
            "/sentiment",
            "/intent",
            "/laboratory",
            "/settings",
        ]
        route_results: dict[str, Any] = {}
        for route in spa_routes:
            r = client.get(f"{FRONTEND_URL}{route}")
            route_results[route] = {
                "status_code": r.status_code,
                "has_title": "<title>MasriNLP" in r.text,
                "has_root_div": 'id="root"' in r.text,
            }
            check(f"frontend_route_{route}", r.status_code == 200 and route_results[route]["has_root_div"], route_results[route])
        report["frontend_checks"] = route_results

        # 2. CORS preflight for exact Vite origin
        preflight = client.options(
            f"{BACKEND_URL}/api/v1/analyze",
            headers={
                "Origin": FRONTEND_URL,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        allow_origin = preflight.headers.get("access-control-allow-origin")
        report["cors_preflight"] = {
            "status_code": preflight.status_code,
            "access_control_allow_origin": allow_origin,
        }
        check("cors_exact_origin", preflight.status_code == 200 and allow_origin == FRONTEND_URL, report["cors_preflight"])

        # 3. System endpoints
        health = client.get(f"{BACKEND_URL}/api/v1/health", headers={"Origin": FRONTEND_URL}).json()
        ready_before = client.get(f"{BACKEND_URL}/api/v1/ready", headers={"Origin": FRONTEND_URL}).json()
        models_before = client.get(f"{BACKEND_URL}/api/v1/models", headers={"Origin": FRONTEND_URL}).json()
        caps = client.get(f"{BACKEND_URL}/api/v1/capabilities", headers={"Origin": FRONTEND_URL}).json()
        intents = client.get(f"{BACKEND_URL}/api/v1/intents", headers={"Origin": FRONTEND_URL}).json()

        check("health_ok", health.get("status") == "ok", health)
        check("ready_ok", ready_before.get("ready") is True, ready_before)
        check("caps_limits", caps.get("max_input_chars") == 2000 and caps.get("execute_external_actions") is False and caps.get("scores_calibrated") is False, caps)
        check("intents_60_18", intents.get("total_intents") == 60 and intents.get("total_scenarios") == 18, {"intents": intents.get("total_intents"), "scenarios": intents.get("total_scenarios")})

        report["system_endpoints"] = {
            "health": health,
            "ready_before": ready_before,
            "models_before_count": len(models_before.get("models", {})),
            "capabilities": caps,
            "intents_summary": {
                "total_intents": intents.get("total_intents"),
                "total_scenarios": intents.get("total_scenarios"),
            },
        }

        # 4. Input validation errors
        empty_resp = client.post(
            f"{BACKEND_URL}/api/v1/analyze",
            headers={"Origin": FRONTEND_URL},
            json={"text": "   "},
        )
        oversized_resp = client.post(
            f"{BACKEND_URL}/api/v1/analyze",
            headers={"Origin": FRONTEND_URL},
            json={"text": "a" * 2001},
        )
        bad_device_resp = client.post(
            f"{BACKEND_URL}/api/v1/analyze",
            headers={"Origin": FRONTEND_URL},
            json={"text": "ana kwayesa", "device": "tpu"},
        )
        report["validation_checks"] = {
            "empty_status": empty_resp.status_code,
            "oversized_status": oversized_resp.status_code,
            "invalid_device_status": bad_device_resp.status_code,
        }
        check("validation_empty_422", empty_resp.status_code == 422, empty_resp.text)
        check("validation_oversized_422", oversized_resp.status_code == 422, oversized_resp.text)
        check("validation_invalid_device_422", bad_device_resp.status_code == 422, bad_device_resp.text)

        # 5. All 13 representative live analyses
        for item in REPRESENTATIVE_INPUTS:
            t0 = time.perf_counter()
            r = client.post(
                f"{BACKEND_URL}/api/v1/analyze",
                headers={"Origin": FRONTEND_URL},
                json={
                    "text": item["text"],
                    "tasks": [
                        "language_detection",
                        "transliteration",
                        "normalization",
                        "sentiment",
                        "intent",
                    ],
                    "device": "auto",
                    "sentiment_backend": "auto",
                    "intent_backend": "auto",
                    "pipeline_profile": "improved",
                },
            )
            http_ms = round((time.perf_counter() - t0) * 1000, 2)
            check(f"analyze_{item['id']}_200", r.status_code == 200, r.text)
            payload = r.json()
            check(f"analyze_{item['id']}_no_sim", payload.get("is_simulation") is False, payload.get("is_simulation"))
            check(
                f"analyze_{item['id']}_cors",
                r.headers.get("access-control-allow-origin") == FRONTEND_URL,
                r.headers.get("access-control-allow-origin"),
            )

            if item["id"] in {"arabic_positive", "arabic_mixed", "ood_banking", "english_only"}:
                check(
                    f"skip_byt5_on_{item['id']}",
                    payload.get("models_used", {}).get("transliteration") is None,
                    payload.get("models_used"),
                )

            if item["id"] == "structured_tokens":
                protected_texts = [p["text"] for p in payload.get("protected_tokens", [])]
                check(
                    "structured_preserved",
                    "sara@masrinlp.eg" in payload.get("normalized_text", "")
                    and "https://masrinlp.eg/v1" in payload.get("normalized_text", ""),
                    {"protected_tokens": protected_texts, "normalized": payload.get("normalized_text")},
                )

            report["representative_analyses"].append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "input": item["text"],
                    "http_roundtrip_ms": http_ms,
                    "engine_total_ms": payload.get("total_processing_time_ms"),
                    "detected_language": payload.get("detected_language"),
                    "normalized_text": payload.get("normalized_text"),
                    "protected_tokens": [p.get("text") for p in payload.get("protected_tokens", [])],
                    "sentiment": {
                        "label": payload.get("sentiment", {}).get("sentiment"),
                        "score_type": payload.get("sentiment", {}).get("score_type"),
                        "model": payload.get("sentiment", {}).get("model_name"),
                    },
                    "intent": {
                        "label": payload.get("intent", {}).get("intent"),
                        "arabic": payload.get("intent", {}).get("intent_arabic"),
                        "english": payload.get("intent", {}).get("intent_english"),
                        "scenario": payload.get("scenario"),
                        "scope_status": payload.get("prediction_status", {}).get("scope_status"),
                        "is_actionable_candidate": payload.get("prediction_status", {}).get("is_actionable_candidate"),
                        "top_intents": payload.get("top_intents", []),
                    },
                    "models_used": payload.get("models_used"),
                    "devices_used": payload.get("devices_used"),
                    "warnings": payload.get("warnings"),
                    "fallback_events": payload.get("fallback_events"),
                }
            )

        # 6. Dedicated single-task endpoints & backend comparison
        translit = client.post(
            f"{BACKEND_URL}/api/v1/transliterate",
            json={"text": "ana 3andy meeting bokra", "device": "auto", "pipeline_profile": "improved"},
        ).json()
        detect = client.post(
            f"{BACKEND_URL}/api/v1/detect-language",
            json={"text": "انا عايزه القلم بتاع el meeting", "pipeline_profile": "improved"},
        ).json()
        norm = client.post(
            f"{BACKEND_URL}/api/v1/normalize",
            json={"text": "انا عايزه القلم", "pipeline_profile": "improved"},
        ).json()
        sent_trans = client.post(
            f"{BACKEND_URL}/api/v1/sentiment",
            json={"text": "الموبايل حلو بس البطارية ضعيفة", "sentiment_backend": "transformer", "device": "auto"},
        ).json()
        sent_cls = client.post(
            f"{BACKEND_URL}/api/v1/sentiment",
            json={"text": "الموبايل حلو بس البطارية ضعيفة", "sentiment_backend": "classical", "device": "auto"},
        ).json()
        int_trans = client.post(
            f"{BACKEND_URL}/api/v1/intent",
            json={"text": "zabot el alarm el sa3a 8", "intent_backend": "transformer", "device": "auto"},
        ).json()
        int_cls = client.post(
            f"{BACKEND_URL}/api/v1/intent",
            json={"text": "zabot el alarm el sa3a 8", "intent_backend": "classical", "device": "auto"},
        ).json()
        cpu_run = client.post(
            f"{BACKEND_URL}/api/v1/analyze",
            json={"text": "ana msh fahma 7aga", "device": "cpu", "pipeline_profile": "improved"},
        ).json()

        check("transliterate_skips_sentiment_intent", translit["sentiment"]["status"] == "skipped" and translit["intent"]["status"] == "skipped", translit["task_statuses"])
        check("detect_zero_neural", all(v is None for v in detect["models_used"].values()), detect["models_used"])
        check("normalize_zero_neural", all(v is None for v in norm["models_used"].values()) and norm["normalized_text"] == "أنا عايزة القلم", norm)
        check("sent_transformer_vs_classical", sent_trans["sentiment"]["status"] == "completed" and sent_cls["sentiment"]["status"] == "completed", {"trans": sent_trans["sentiment"], "cls": sent_cls["sentiment"]})
        check("intent_transformer_vs_classical", int_trans["intent"]["status"] == "completed" and int_cls["intent"]["status"] == "completed", {"trans": int_trans["intent"], "cls": int_cls["intent"]})

        report["task_specific_checks"] = {
            "transliterate": {
                "normalized_text": translit["normalized_text"],
                "raw_transliteration": translit["raw_transliteration"],
                "total_ms": translit["total_processing_time_ms"],
            },
            "detect_language": {
                "detected_language": detect["detected_language"],
                "spans_count": len(detect["language_spans"]),
                "total_ms": detect["total_processing_time_ms"],
            },
            "normalize": {
                "normalized_text": norm["normalized_text"],
                "total_ms": norm["total_processing_time_ms"],
            },
            "sentiment_compare": {
                "transformer": sent_trans["sentiment"],
                "classical": sent_cls["sentiment"],
            },
            "intent_compare": {
                "transformer": int_trans["intent"],
                "classical": int_cls["intent"],
            },
        }
        report["cpu_override_check"] = {
            "input": cpu_run["original_text"],
            "normalized_text": cpu_run["normalized_text"],
            "devices_used": cpu_run["devices_used"],
            "total_ms": cpu_run["total_processing_time_ms"],
        }

        # 7. Post-inference resource & single-load check
        ready_after = client.get(f"{BACKEND_URL}/api/v1/ready").json()
        models_after = client.get(f"{BACKEND_URL}/api/v1/models").json()
        models_summary = {}
        for minfo in models_after.get("models", []):
            model_key = minfo.get("model_key", "unknown")
            load_count = minfo.get("load_count", 0)
            check(f"single_load_{model_key}", load_count <= 1, {"model": model_key, "load_count": load_count})
            models_summary[model_key] = {
                "state": minfo.get("state"),
                "load_count": load_count,
                "device": minfo.get("device"),
            }

        report["post_inference_resources"] = {
            "ready_after": ready_after,
            "models_after": models_summary,
            "resources": models_after.get("resources", {}),
        }
        report["assertions"] = assertions
        report["passed"] = True

    OUTPUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"E2E_PASSED assertions={len(assertions)} output={OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
