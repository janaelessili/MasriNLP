# MasriNLP — Backend Architecture (Phase 07)

## 1. Thin API Layer Design Over `MasriEngine`

The FastAPI backend ([backend/](../backend/)) serves as a thin, validated, localhost-only HTTP layer wrapping the single-pass Phase 06 [MasriEngine](../src/engine/engine.py) without duplicating any linguistic detection, transliteration, normalization, sentiment, or intent logic.

```text
backend/
├── __init__.py
├── requirements.txt             # Pinned fastapi==0.167.0, uvicorn==0.56.0, pydantic==2.14.4, pydantic-settings==2.16.4, httpx==0.29.0
├── .env.example                 # MASRINLP_API_* local configuration template (ignored .env)
└── app/
    ├── __init__.py
    ├── config.py                # Server allowlists, localhost defaults, 2,000-char & 32 KiB limits, F:\ logging path
    ├── dependencies.py          # Request-scoped accessor for app.state.inference_service
    ├── main.py                  # FastAPI factory, lifespan engine startup/shutdown, explicit CORS, OpenAPI metadata
    ├── progress.py              # Atomic Phase 07 JSON + Markdown progress persistence
    ├── exceptions/
    │   └── handlers.py          # Uniform sanitized ErrorResponse handlers (strips disk paths & stack traces)
    ├── middleware/
    │   └── observability.py     # X-Request-ID tracing, 32 KiB body limit (413), zero-PII F:\ JSONL logging
    ├── schemas/
    │   ├── requests.py          # Strict extra="forbid" Pydantic v2 request models & validators
    │   └── responses.py         # Typed OpenAPI response models preserving MasriEngine v1.0.0
    ├── services/
    │   └── inference_service.py # Lifespan singleton MasriEngine, bounded ThreadPoolExecutor, artifact checks
    └── routes/
        ├── health.py            # GET /api/v1/health, /api/v1/ready
        ├── models.py            # GET /api/v1/models, /api/v1/capabilities, /api/v1/intents
        ├── analysis.py          # POST /api/v1/analyze
        ├── language.py          # POST /api/v1/detect-language
        ├── transliteration.py   # POST /api/v1/transliterate
        ├── normalization.py     # POST /api/v1/normalize
        ├── sentiment.py         # POST /api/v1/sentiment
        └── intent.py            # POST /api/v1/intent
```

---

## 2. Application Lifecycle & Single-Worker Concurrency Model

1. **Single-Worker GPU Deployment:** Launched via `uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1` (no `--reload`) so neural weights reside once in GPU VRAM instead of duplicating across multiple worker processes.
2. **Lifespan Initialization (`create_app`):** At startup, `InferenceService.startup()` initializes **one** shared primary `MasriEngine` (`lazy_load_model=True`) and a bounded `ThreadPoolExecutor(max_workers=4)` aligned with `MasriEngine.resource_manager`. At shutdown, `InferenceService.shutdown()` unloads all models, clears the CUDA cache, and joins executor threads cleanly.
3. **True Lazy Loading & Explicit Artifact Inspection:**
   - `/api/v1/health` and `/api/v1/ready` inspect local `.safetensors` / `.joblib` existence via filesystem checks only—never importing or deserializing neural weights prematurely.
   - Component states explicitly distinguish **`unloaded_lazy`** (valid files present on disk, waiting cleanly in memory), **`loaded`** (active singleton instance initialized once), **`missing`** (artifact absent -> `/api/v1/ready` returns HTTP `503`), and **`failed`** (initialization/runtime error).
4. **Blocking Inference Offloading & Overload Safety:**
   - FastAPI routes remain non-blocking async handlers delegating blocking PyTorch/scikit-learn calls to `loop.run_in_executor(self._executor, ...)`.
   - `InferenceService` enforces a bounded admission cap (`max_inflight = max_concurrent_requests + max_queued_requests = 4 + 4 = 8`). Requests exceeding capacity immediately fail cleanly with HTTP **`503 Service Unavailable`** (`error="server_overloaded"`) before creating unbounded queues.
   - Because executor tasks invoke `MasriEngine.analyze()` synchronously under `ResourceManager.inference_execution_guard`, underlying CUDA forward passes and GPU locks are **never** torn down early during client disconnects or overload rejections.
   - Non-default variant configurations (`device="cpu"` or `backend="classical"`) share already-resident `ByT5` instances when device types match and never reload neural models on every default request.

---

## 3. Privacy, Security & Error Isolation

- **Localhost Only:** Server defaults to `127.0.0.1:8000` with explicit CORS allowlists `http://localhost:5173` and `http://127.0.0.1:5173` (`allow_credentials=False`, methods `GET/POST/OPTIONS`).
- **Strict Allowlists:** `ConfigDict(extra="forbid")` rejects arbitrary fields, client filesystem paths, or unsupported device/model/task flags (`422 validation_error`). HTTP payloads above `32,768` bytes return HTTP `413 payload_too_large`.
- **Sanitized Error Envelope:** All exceptions pass through [handlers.py](../backend/app/exceptions/handlers.py), stripping Windows/POSIX file paths (`<local-path>`) and omitting tracebacks.
- **Zero-PII Operational Logging:** [observability.py](../backend/app/middleware/observability.py) appends only `timestamp_utc`, `request_id`, `method`, `endpoint`, `status_code`, `duration_ms`, `devices_used`, `fallback_count`, and `error_category` to `logs/backend_requests.jsonl` on `F:\`. User texts and predictions are **never** logged or saved.
