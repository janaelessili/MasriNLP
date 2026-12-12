# MasriNLP — Phase 07 Implementation Report

**Status:** **PHASE 07 COMPLETE**  
**Workspace:** `F:\MNU\Lvl 400\NLP\MasriNLP`  
**Verified Automated Suite:** `56 / 56 passed` (`170.84 s`, zero failures, zero skipped assertions)  
**Baseline Artifact Integrity:** `19 / 19` model weights, frozen dev benchmarks, and locked test splits unchanged (`baseline_snapshot.json`).

---

## 1. Completed Phase 07 Deliverables

1. **Modular FastAPI Backend ([backend/](../backend/)):**
   - Implemented lifespan-managed `InferenceService` ([inference_service.py](../backend/app/services/inference_service.py)) wrapping one shared `MasriEngine` singleton and bounded `ThreadPoolExecutor(max_workers=4)`.
   - Configured 11 versioned `/api/v1` endpoints: `/health`, `/ready`, `/models`, `/capabilities`, `/intents`, `/analyze`, `/detect-language`, `/transliterate`, `/normalize`, `/sentiment`, `/intent`.
   - Enforced strict Pydantic v2 allowlists (`extra="forbid"`, `<= 2,000` NFC chars), `32,768`-byte request limit (`413`), explicit `503` overload rejection (`8/8` max in-flight -> `12/20` cleanly rejected during stress test), sanitized non-leaking JSON errors (`<local-path>` redaction, no tracebacks), explicit localhost CORS (`http://localhost:5173`, `http://127.0.0.1:5173`), and zero-PII operational logging (`logs/backend_requests.jsonl`).
   - Canonicalized `"auto"`, `"cuda"`, and `"transformer"` device/backend engine keys so switching parameters never allocates duplicate GPU models (`2,190.31 MiB` allocated VRAM, `load_count = 1` across `ByT5`, `AraBERT` Sentiment, and `AraBERT` Intent).

2. **Installed Dependencies (`backend/requirements.txt` inside `.venv` on `F:\`):**
   - `fastapi==0.167.0`, `uvicorn==0.56.0`, `pydantic==2.14.4`, `pydantic-settings==2.16.4`, `httpx==0.29.0` (preserving existing `torch==2.5.1+cu121` and `transformers==4.57.1`).

3. **Local Startup, Readiness & Shutdown Scripts:**
   - [scripts/start_backend.ps1](../scripts/start_backend.ps1), [scripts/check_backend.ps1](../scripts/check_backend.ps1), and [scripts/stop_backend.ps1](../scripts/stop_backend.ps1) verified end-to-end (`--workers 1`, port-conflict protection, PID verification before stop, and clean port release on `127.0.0.1:8000`).

4. **Test Suite, Regression & Warning Audit:**
   - Added 5 multi-aspect FastAPI tests ([tests/test_phase07_backend.py](../tests/test_phase07_backend.py)) alongside all 51 existing tests (`56 / 56 passed`).
   - **Audit of Phase 06 edits & warnings:** Verified that Phase 06 test adjustments fixed our newly written `LanguageDetector` constructor API call (`MasriNLPPipeline.from_profile(...).detector`), exact `dialect_assessment` string (`arabic_script_only_dialect_unverified`), negated-sentiment probability normalization alongside `non_actionable_candidate`, and literal `CUDA requested` exception message without weakening prior Phase 02–05 tests. Inspected both test warnings: `UserWarning: y_pred contains classes not in y_true` arises cleanly from using `val_df.head(8)` across 60 possible classes in the Phase 05 pause/resume test, and `StarletteDeprecationWarning` reflects FastAPI `0.167.0` recommending `httpx2` alongside `httpx==0.29.0`; neither indicates an implementation defect.

5. **Live Verification & Documentation Suite:**
   - Executed [scripts/benchmark_backend.py](../scripts/benchmark_backend.py) against live `http://127.0.0.1:8000`: verified `unloaded_lazy` startup -> Arabic-only skips `ByT5` (`unloaded_lazy`) -> single-pass Franco `/analyze` increments `ByT5` by `1` -> warm CUDA latency **`28.13 ms`** (Arabic/English) / **`355.44 ms`** (Franco) -> exported [docs/openapi_v1.json](openapi_v1.json).
   - Created [BACKEND_ARCHITECTURE.md](BACKEND_ARCHITECTURE.md), [API_REFERENCE.md](API_REFERENCE.md), [BACKEND_PERFORMANCE_REPORT.md](BACKEND_PERFORMANCE_REPORT.md), [FRONTEND_INTEGRATION_CONTRACT.md](FRONTEND_INTEGRATION_CONTRACT.md), and [PHASE_07_PROGRESS.md](PHASE_07_PROGRESS.md).

---

## 2. Server Launch, Verification & Shutdown Commands

```powershell
# Start single-worker localhost server (127.0.0.1:8000)
.\scripts\start_backend.ps1

# Inspect live health, lazy/loaded component states, and CUDA status
.\scripts\check_backend.ps1

# Alternative direct manual launch inside F-drive .venv
. .\scripts\activate_env.ps1
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1

# Safely stop only the MasriNLP server process
.\scripts\stop_backend.ps1
```

---

## 3. Phase 08 Frontend Readiness Assessment

- **Ready for Phase 08:** `http://127.0.0.1:8000` provides typed `/api/v1` endpoints, Swagger `/docs` and exported OpenAPI spec ([openapi_v1.json](openapi_v1.json)), explicit TypeScript definitions ([FRONTEND_INTEGRATION_CONTRACT.md](FRONTEND_INTEGRATION_CONTRACT.md)), explicit `localhost:5173`/`127.0.0.1:5173` CORS headers, low warm latency on Arabic (`28.13 ms`), clean error envelopes (`413`/`422`/`503`), and zero-PII operational logging.
- **Model Caveats Preserved Transparently:** Known model limitations (`MIXED` product contrast classification on ASTD, English-only sentiment/intent unvalidated against Arabic training splits, descriptive non-actionable statements on closed-set MASSIVE, and uncalibrated `softmax_probability` scores) remain explicitly flagged via `warnings`, `scope_status`, and `/api/v1/capabilities`.
