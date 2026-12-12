"""Unit and integration tests for MasriNLP Phase 07 FastAPI Backend."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading
import time
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import BackendSettings
from backend.app.main import create_app
from backend.app.services.inference_service import InferenceService

REQUIRED_ANALYSIS_KEYS = {
    "request_id",
    "schema_version",
    "pipeline_profile",
    "original_text",
    "detected_language",
    "language_spans",
    "raw_transliteration",
    "code_switching_output",
    "normalized_text",
    "protected_tokens",
    "sentiment",
    "intent",
    "scenario",
    "top_intents",
    "prediction_status",
    "task_statuses",
    "warnings",
    "models_used",
    "devices_used",
    "fallback_events",
    "timing_breakdown_ms",
    "total_processing_time_ms",
    "is_simulation",
}


@pytest.fixture(scope="module")
def cpu_backend_client(tmp_path_factory: pytest.TempPathFactory):
    log_dir = tmp_path_factory.mktemp("api_logs")
    cfg = BackendSettings(
        default_device="cpu",
        log_dir=log_dir,
        log_file=log_dir / "backend_requests.jsonl",
        enable_request_metadata_logging=True,
        max_concurrent_requests=2,
        max_queued_requests=2,
    )
    app = create_app(settings=cfg)
    with TestClient(app) as client:
        yield client, cfg


def test_health_readiness_lazy_state_models_capabilities_intents_and_openapi(
    tmp_path: Path,
) -> None:
    log_file = tmp_path / "req.jsonl"
    cfg = BackendSettings(
        default_device="cpu",
        log_dir=tmp_path,
        log_file=log_file,
        max_concurrent_requests=2,
        max_queued_requests=2,
    )
    app = create_app(settings=cfg)
    with TestClient(app) as client:
        # 1. Health & Readiness must NOT load neural models eagerly
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert "X-Request-ID" in h.headers

        r = client.get("/api/v1/ready")
        assert r.status_code == 200
        rj = r.json()
        assert rj["ready"] is True
        assert rj["initialization_state"] == "ready"
        assert rj["components"]["byt5_transliteration"]["state"] == "unloaded_lazy"
        assert rj["components"]["sentiment_transformer"]["state"] == "unloaded_lazy"
        assert rj["components"]["intent_transformer"]["state"] == "unloaded_lazy"

        # 2. Models endpoint exposes metrics without local filesystem paths
        m = client.get("/api/v1/models")
        assert m.status_code == 200
        m_text = json.dumps(m.json())
        assert "F:\\" not in m_text and "C:\\Users" not in m_text
        assert len(m.json()["models"]) == 5

        # 3. Capabilities & Taxonomy endpoints
        cap = client.get("/api/v1/capabilities")
        assert cap.status_code == 200
        cap_j = cap.json()
        assert cap_j["execute_external_actions"] is False
        assert cap_j["scores_calibrated"] is False
        assert cap_j["max_input_chars"] == 2000
        assert set(cap_j["sentiment_labels"]) == {"POSITIVE", "NEGATIVE", "MIXED", "OBJECTIVE"}

        tx = client.get("/api/v1/intents")
        assert tx.status_code == 200
        tx_j = tx.json()
        assert tx_j["total_intents"] == 60
        assert tx_j["total_scenarios"] == 18
        assert "possible_out_of_scope" in tx_j["actionability_statuses"]

        # 4. Language detection & normalization leave all 3 neural weights unloaded
        det_r = client.post("/api/v1/detect-language", json={"text": "el alarm bokra"})
        assert det_r.status_code == 200
        assert det_r.json()["sentiment"]["status"] == "skipped"
        assert det_r.json()["intent"]["status"] == "skipped"

        norm_r = client.post("/api/v1/normalize", json={"text": "انا عايزه القلم"})
        assert norm_r.status_code == 200
        assert norm_r.json()["normalized_text"] == "أنا عايزة القلم"

        r_after = client.get("/api/v1/ready").json()
        assert r_after["components"]["byt5_transliteration"]["state"] == "unloaded_lazy"
        assert r_after["components"]["sentiment_transformer"]["state"] == "unloaded_lazy"
        assert r_after["components"]["intent_transformer"]["state"] == "unloaded_lazy"

        # 5. OpenAPI / Swagger / ReDoc served properly
        assert client.get("/docs").status_code == 200
        assert client.get("/redoc").status_code == 200
        oapi = client.get("/openapi.json")
        assert oapi.status_code == 200
        assert "/api/v1/analyze" in oapi.json()["paths"]

    # After context exit -> lifespan shutdown cleanly clears loaded engines
    svc = app.state.inference_service
    assert svc._initialization_state == "stopped"
    assert svc.primary_engine is None


def test_real_single_pass_analyze_english_preservation_singletons_and_privacy_log(
    cpu_backend_client,
) -> None:
    client, cfg = cpu_backend_client
    svc: InferenceService = client.app.state.inference_service
    eng = svc.primary_engine
    assert eng is not None
    pipe = eng.registry.get_pipeline("improved")

    # Spy detector & pipeline to guarantee /api/v1/analyze executes single shared pass & zero duplicate ByT5
    det_calls = 0
    orig_det = pipe.detector.detect
    proc_calls = 0
    orig_proc = pipe.process

    def _spy_det(txt: str):
        nonlocal det_calls
        det_calls += 1
        return orig_det(txt)

    def _spy_proc(*args, **kwargs):
        nonlocal proc_calls
        proc_calls += 1
        return orig_proc(*args, **kwargs)

    before_byt5 = pipe.byt5_invocation_count
    secret_user_text = "ana 3andy meeting bokra el sa3a 8"
    with patch.object(pipe.detector, "detect", side_effect=_spy_det), patch.object(pipe, "process", side_effect=_spy_proc):
        resp = client.post(
            "/api/v1/analyze",
            json={
                "text": secret_user_text,
                "tasks": ["language_detection", "transliteration", "normalization", "sentiment", "intent"],
                "device": "cpu",
                "pipeline_profile": "improved",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert REQUIRED_ANALYSIS_KEYS.issubset(body.keys())
    assert det_calls == 1
    assert proc_calls == 1
    assert pipe.byt5_invocation_count == before_byt5 + 1
    assert "meeting" in body["normalized_text"]
    assert body["sentiment"]["status"] == "completed"
    assert body["intent"]["status"] == "completed"
    assert body["is_simulation"] is False
    assert body["devices_used"]["transliteration"] == "cpu"
    assert len(body["top_intents"]) == 3

    # Pure Arabic skips ByT5 cleanly
    before_byt5_ar = pipe.byt5_invocation_count
    ar_resp = client.post(
        "/api/v1/analyze",
        json={"text": "أنا مبسوطة أوي بالنتيجة", "device": "cpu"},
    )
    assert ar_resp.status_code == 200
    assert pipe.byt5_invocation_count == before_byt5_ar
    assert ar_resp.json()["models_used"]["transliteration"] is None
    assert ar_resp.json()["sentiment"]["sentiment"] == "POSITIVE"

    # Dedicated /transliterate, /sentiment, /intent endpoints reuse same singleton weights (load_count == 1)
    assert client.post("/api/v1/transliterate", json={"text": "ana msh fahma 7aga", "device": "cpu"}).status_code == 200
    assert client.post("/api/v1/sentiment", json={"text": "الموبايل حلو بس البطارية ضعيفة", "device": "cpu"}).status_code == 200
    int_r = client.post("/api/v1/intent", json={"text": "الجو وحش النهاردة بس مش بسأل على الطقس", "device": "cpu"})
    assert int_r.status_code == 200
    assert int_r.json()["prediction_status"]["scope_status"] == "non_actionable_candidate"

    ready_now = client.get("/api/v1/ready").json()
    assert ready_now["components"]["byt5_transliteration"]["state"] == "loaded"
    assert ready_now["components"]["sentiment_transformer"]["load_count"] == 1
    assert ready_now["components"]["intent_transformer"]["load_count"] == 1

    # Privacy check: operational log exists on F: temp dir and NEVER persists user text or predictions
    log_text = cfg.log_file.read_text(encoding="utf-8")
    assert secret_user_text not in log_text
    assert "مبسوطة" not in log_text
    assert "/api/v1/analyze" in log_text


def test_validation_errors_payload_cap_and_cors_headers(cpu_backend_client) -> None:
    client, cfg = cpu_backend_client

    # Empty, whitespace, oversized, bad task, bad device, bad extra field -> clean JSON errors without tracebacks
    for bad_payload in (
        {"text": ""},
        {"text": "   \t\n"},
        {"text": "a" * 2001},
        {"text": "hello", "tasks": ["bad_task"]},
        {"text": "hello", "device": "tpu"},
        {"text": "hello", "unknown_extra": 1},
    ):
        err = client.post("/api/v1/analyze", json=bad_payload)
        assert err.status_code == 422
        ej = err.json()
        assert ej["error"] == "validation_error"
        assert "Traceback" not in json.dumps(ej)
        assert "F:\\" not in json.dumps(ej)

    # HTTP payload > max_request_bytes -> 413 cleanly
    huge_payload = json.dumps({"text": "x" * (cfg.max_request_bytes + 500)})
    r_413 = client.post("/api/v1/analyze", content=huge_payload, headers={"Content-Type": "application/json"})
    assert r_413.status_code == 413
    assert r_413.json()["error"] == "payload_too_large"

    # CORS allows localhost:5173 & 127.0.0.1:5173 and denies external origin
    pre_ok = client.options(
        "/api/v1/analyze",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )
    assert pre_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert pre_ok.headers.get("access-control-allow-credentials") is None

    pre_deny = client.options(
        "/api/v1/analyze",
        headers={"Origin": "https://untrusted.example.com", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in pre_deny.headers


def test_missing_artifacts_explicit_fallback_and_overload_handling(tmp_path: Path) -> None:
    # 1. Missing artifact isolation (non-destructive)
    missing_dirs = {
        "byt5_transliteration": tmp_path / "missing_byt5",
        "sentiment_transformer": tmp_path / "missing_sent_t",
        "sentiment_classical": tmp_path / "missing_sent_c",
        "intent_transformer": tmp_path / "missing_int_t",
        "intent_classical": tmp_path / "missing_int_c",
    }
    cfg_miss = BackendSettings(default_device="cpu", log_dir=tmp_path, log_file=tmp_path / "m.jsonl")
    svc_miss = InferenceService(cfg_miss, artifact_dirs=missing_dirs)
    app_miss = create_app(settings=cfg_miss, inference_service=svc_miss)
    with TestClient(app_miss) as c_miss:
        r_m = c_miss.get("/api/v1/ready")
        assert r_m.status_code == 503
        assert r_m.json()["ready"] is False
        assert r_m.json()["components"]["sentiment_transformer"]["state"] == "missing"

        r_fail = c_miss.post("/api/v1/sentiment", json={"text": "حلو جدا", "sentiment_backend": "transformer"})
        assert r_fail.status_code == 503
        assert r_fail.json()["error"] == "model_unavailable"
        assert str(tmp_path) not in json.dumps(r_fail.json())

    # 2. Explicit CUDA->CPU fallback with auto device & strict error with device="cuda"
    with patch("src.engine.resource_manager.torch.cuda.is_available", return_value=False):
        cfg_fb = BackendSettings(default_device="auto", log_dir=tmp_path, log_file=tmp_path / "fb.jsonl")
        with TestClient(create_app(settings=cfg_fb)) as c_fb:
            r_auto = c_fb.post("/api/v1/sentiment", json={"text": "المطعم جميل", "device": "auto"})
            assert r_auto.status_code == 200
            assert r_auto.json()["devices_used"]["sentiment"] == "cpu"
            assert any(
                ev["from"] == "cuda" and ev["to"] == "cpu"
                for ev in r_auto.json()["fallback_events"]
            )

            r_strict = c_fb.post(
                "/api/v1/analyze",
                json={"text": "ana 3andy meeting", "device": "cuda"},
            )
            assert r_strict.status_code == 503
            assert r_strict.json()["error"] == "cuda_unavailable"

    # 3. Overload rejection test (max_concurrent=1, max_queued=0 -> concurrent 2nd request gets 503 immediately)
    cfg_ov = BackendSettings(
        default_device="cpu",
        max_concurrent_requests=1,
        max_queued_requests=0,
        log_dir=tmp_path,
        log_file=tmp_path / "ov.jsonl",
    )
    app_ov = create_app(settings=cfg_ov)
    with TestClient(app_ov) as c_ov:
        svc_ov: InferenceService = c_ov.app.state.inference_service
        entered = threading.Event()
        release = threading.Event()

        def _slow_exec(*, req, tasks):
            entered.set()
            release.wait(timeout=3.0)
            return {
                "request_id": "test",
                "schema_version": "1.0.0",
                "pipeline_profile": "improved",
                "original_text": req.text,
                "detected_language": "arabic",
                "language_spans": [],
                "raw_transliteration": "",
                "code_switching_output": req.text,
                "normalized_text": req.text,
                "protected_tokens": [],
                "sentiment": {"status": "skipped"},
                "intent": {"status": "skipped"},
                "scenario": "skipped",
                "top_intents": [],
                "prediction_status": {"status": "skipped"},
                "task_statuses": {},
                "warnings": [],
                "models_used": {"transliteration": None, "sentiment": None, "intent": None},
                "devices_used": {"transliteration": None, "sentiment": None, "intent": None},
                "fallback_events": [],
                "timing_breakdown_ms": {},
                "total_processing_time_ms": 1.0,
                "is_simulation": False,
            }

        with patch.object(svc_ov, "_execute_blocking_analysis", side_effect=_slow_exec):
            def _fire_first():
                return c_ov.post("/api/v1/detect-language", json={"text": "تجربة أولى"})

            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_fire_first)
                assert entered.wait(timeout=2.0)
                r2 = c_ov.post("/api/v1/detect-language", json={"text": "تجربة ثانية"})
                release.set()
                r1 = f1.result()

            assert r1.status_code == 200
            assert r2.status_code == 503
            assert r2.json()["error"] == "server_overloaded"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_concurrent_requests_and_real_cuda_api_parity(
    cpu_backend_client,
    tmp_path: Path,
) -> None:
    cpu_client, _ = cpu_backend_client
    cfg_cuda = BackendSettings(
        default_device="cuda",
        log_dir=tmp_path,
        log_file=tmp_path / "cuda.jsonl",
        max_concurrent_requests=4,
        max_queued_requests=4,
    )
    with TestClient(create_app(settings=cfg_cuda)) as cuda_client:
        probes = [
            "ana msh fahma 7aga",
            "zabot el alarm el sa3a 8",
            "انا مبسوطة أوي بالنتيجة",
            "الموبايل حلو بس البطارية ضعيفة",
        ]
        # Verify real CUDA API vs CPU API parity
        for txt in probes:
            r_cpu = cpu_client.post("/api/v1/analyze", json={"text": txt, "device": "cpu"}).json()
            r_gpu = cuda_client.post("/api/v1/analyze", json={"text": txt, "device": "cuda"}).json()
            assert r_gpu["devices_used"]["sentiment"] == "cuda"
            assert r_gpu["devices_used"]["intent"] == "cuda"
            assert r_gpu["normalized_text"] == r_cpu["normalized_text"]
            assert r_gpu["sentiment"]["sentiment"] == r_cpu["sentiment"]["sentiment"]
            assert r_gpu["intent"]["intent"] == r_cpu["intent"]["intent"]

        # Verify bounded concurrency through real HTTP route without reloading weights
        with ThreadPoolExecutor(max_workers=4) as pool:
            resps = list(pool.map(lambda p: cuda_client.post("/api/v1/analyze", json={"text": p}), probes))
        assert all(r.status_code == 200 for r in resps)
        ready = cuda_client.get("/api/v1/ready").json()
        assert ready["components"]["sentiment_transformer"]["load_count"] == 1
        assert ready["components"]["intent_transformer"]["load_count"] == 1
