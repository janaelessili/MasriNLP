# MasriNLP — Backend HTTP Performance & Concurrency Report (Phase 07)

All measurements below were captured live over HTTP (`httpx` → `uvicorn 0.56.0`, `--workers 1`, `--host 127.0.0.1 --port 8000`, no `--reload`) on the local RTX 3060 Laptop GPU machine and persisted in [results/backend/http_performance_benchmark.json](../results/backend/http_performance_benchmark.json).

---

## 1. Lazy Startup & Single-Pass `ByT5` Verification

| Verification Check | Observed HTTP Measurement |
| --- | --- |
| Startup `GET /api/v1/health` latency | `68.20 ms` total HTTP (`0.64 ms` middleware handler) |
| Startup `GET /api/v1/ready` (`5` components) | All 5 components reported **`unloaded_lazy`** (`22.73 ms`) |
| Cold first pure-Arabic `POST /api/v1/analyze` | `6,259.22 ms` (loads `AraBERT` Sentiment + Intent only) |
| `ByT5` state immediately after Arabic request | **`unloaded_lazy`** (`load_count = 0`) |
| Cold first Franco `POST /api/v1/transliterate` | `316.46 ms` (triggers lazy `ByT5` CUDA load + inference) |
| `byt5_invocation_count` delta per Franco `/analyze` | **`1`** (shared across pipeline, sentiment & intent; 0 duplicates) |

---

## 2. HTTP Latency Comparison (Warm Steady State)

### A. CUDA vs. CPU Over HTTP (`/api/v1/analyze`)

| Workload | Device | Samples | Mean (ms) | Median (ms) | p95 (ms) | Range (ms) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Mixed Overall (`12` AR/EN + `12` Franco) | `cuda` | `24` | `191.78` | `121.89` | `408.93` | `21.35 – 474.55` |
| Arabic / English (skips `ByT5`) | `cuda` | `12` | **`28.13`** | `29.82` | `33.63` | `21.35 – 33.84` |
| Franco / Code-Switched (runs `ByT5`) | `cuda` | `12` | `355.44` | `367.94` | `410.79` | `209.94 – 474.55` |
| Mixed Overall (`4` AR + `4` Franco) | `cpu` | `8` | `917.16` | `1,194.03` | `1,521.40` | `68.20 – 1,577.29` |
| Arabic / English (`cpu` includes 1st CPU variant init) | `cpu` | `4` | `439.52` | `175.44` | `278.36` | `68.20 – 1,339.00` |
| Franco (`cpu`) | `cpu` | `4` | `1,394.81` | `1,476.44` | `1,521.40` | `1,049.06 – 1,577.29` |

### B. Single-Task Endpoints vs. Full `/api/v1/analyze` (CUDA Default)

| Endpoint | Input Type | Samples | Mean (ms) | Median (ms) | p95 (ms) | Neural Models Invoked |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `POST /api/v1/detect-language` | Franco | `6` | `22.64` | **`3.56`** | `5.52` | `0` (`ByT5` unloaded/uncalled) |
| `POST /api/v1/normalize` | Arabic | `6` | `11.74` | **`3.77`** | `10.72` | `0` |
| `POST /api/v1/sentiment` | Arabic | `6` | `42.13` | `42.25` | `43.19` | `1` (`AraBERT` Sentiment) |
| `POST /api/v1/intent` | Arabic | `6` | `35.53` | `27.91` | `56.04` | `1` (`AraBERT` Intent) |
| `POST /api/v1/transliterate` | Franco | `6` | `374.67` | `369.12` | `397.28` | `1` (`ByT5`) |
| `POST /api/v1/analyze` | Arabic | `12` | **`28.13`** | `29.82` | `33.63` | `2` (`Sentiment` + `Intent`) |
| `POST /api/v1/analyze` | Franco | `12` | `355.44` | `367.94` | `410.79` | `3` (`ByT5` + `Sentiment` + `Intent`) |

### C. Direct `MasriEngine` (Phase 06) vs. FastAPI HTTP Stack Reference

- Phase 06 direct `MasriEngine` CUDA warm means: `11.33 ms` (Arabic/English), `353.99 ms` (Franco), `182.66 ms` (overall mixed).
- FastAPI localhost HTTP adds roughly `~15–17 ms` for ASGI dispatch, Pydantic v2 validation, JSON serialization, and operational logging (`28.13 ms` Arabic HTTP / `355.44 ms` Franco HTTP / `191.78 ms` overall). Note exact probe compositions differ slightly between the Phase 06 mixed probe set and Phase 07's benchmark lists.

---

## 3. Bounded Concurrency, Overload Rejection & Resource Footprint

- **Within-Capacity Concurrency (`8` worker threads / `8` concurrent mixed `/analyze` requests):**
  - **`8 / 8` HTTP `200 OK`**, wall clock **`2,126.74 ms`**, mean latency `883.51 ms` (median `1,022.57 ms`, p95 `1,372.94 ms`).
- **Overload Burst Test (`20` concurrent Franco requests exceeding `max_concurrent=4 + max_queued=4 = 8`):**
  - **`8` HTTP `200 OK`**, **`12` HTTP `503 Service Unavailable`** (`error: "server_overloaded"`, `"Server inference queue saturated (8/8 requests in flight); retry shortly."`), completed cleanly in `4,951.95 ms` without queueing collapse or GPU lock contention.
- **Process Memory & Single-Instance GPU Reuse (`GET /api/v1/models`):**
  - **CUDA-Only Single-Worker Server (`35` requests):** Allocated VRAM **`2,190.31 MiB`**, Reserved **`2,380.00 MiB`** (`1,897.00 MiB` free on `6,143.5 MiB` RTX 3060), Windows RSS **`4,237.81 MiB`** (peak `5,377.92 MiB`), `fallback_count = 0`.
  - **After Mixed CPU Comparison + `20`-Thread Burst (`69` requests):** CUDA Allocated **`2,214.68 MiB`**, CUDA Reserved **`2,400.00 MiB`**, Peak RSS **`6,083.20 MiB`**, `peak_active_requests = 4 <= 4`, and **`load_count = 1`** across `byt5_transliteration`, `sentiment_transformer`, and `intent_transformer`.
