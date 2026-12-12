# MasriNLP — REST API Reference (`v1.0.0`)

- **Base URL:** `http://127.0.0.1:8000`
- **API Prefix:** `/api/v1`
- **Interactive Docs:** `http://127.0.0.1:8000/docs` (Swagger UI), `http://127.0.0.1:8000/redoc` (ReDoc)
- **Exported OpenAPI Schema:** [docs/openapi_v1.json](openapi_v1.json)

---

## 1. System & Discovery Endpoints (Zero Eager Neural Weight Loads)

### `GET /api/v1/health`
Lightweight server liveness check.
- **Response (`200 OK`):** `status` (`"ok"`), `service` (`"masrinlp-api"`), `version`, `schema_version` (`"1.0.0"`), `uptime_s`.

### `GET /api/v1/ready`
Verifies startup state (`ready` / `degraded` / `failed`), queue load (`active_requests` / `max_concurrent_requests`), and artifact existence on disk without triggering lazy weights.
- **States per component:** `"unloaded_lazy"`, `"loaded"`, `"missing"`, `"failed"`.
- **Status Codes:** `200 OK` when core artifacts exist and initialization succeeded; `503 Service Unavailable` when any required artifact is `"missing"` or engine initialization failed.

### `GET /api/v1/models`
Public-safe model metadata inventory (no internal disk paths), validated validation metrics, runtime load counts, and live RAM/VRAM telemetry.

### `GET /api/v1/capabilities`
Server contract limits (`max_input_chars = 2000`, `max_request_bytes = 32768`, `max_concurrent_requests = 4`), allowlisted options, `execute_external_actions = false`, `scores_calibrated = false`, and explicit model caveats.

### `GET /api/v1/intents`
Returns all `60` official MASSIVE intents and `18` scenarios with English & Arabic display labels plus separate `prediction_statuses` and Phase 06 `actionability_statuses`.

---

## 2. NLP Inference Endpoints

All `POST` NLP endpoints validate:
- JSON body `<= 32,768` bytes (`413 payload_too_large`).
- Non-empty UTF-8 string `<= 2,000` NFC characters; allowlisted `device` (`auto`, `cpu`, `cuda`), `pipeline_profile` (`improved`, `legacy`), `sentiment_backend` (`auto`, `transformer`, `classical`), `intent_backend` (`auto`, `transformer`, `classical`); extra fields rejected (`422 validation_error`).

| Endpoint | Behavior | Neural Models Triggered |
| --- | --- | --- |
| `POST /api/v1/analyze` | Unified single-pass pipeline + selected `tasks` (`full` default) | Lazy conditional (`ByT5` skipped on non-Franco) |
| `POST /api/v1/detect-language` | Deterministic span offsets & script/language summary | None (`0` neural loads) |
| `POST /api/v1/transliterate` | Span-routed Franco -> Egyptian Arabic preserving English/URLs/numbers | Lazy `ByT5` (if Franco present) |
| `POST /api/v1/normalize` | Conservative display Egyptian Arabic normalization | None (`0` neural loads) |
| `POST /api/v1/sentiment` | 4-class sentiment (`POSITIVE`, `NEGATIVE`, `MIXED`, `OBJECTIVE`) | `AraBERT` Sentiment or LR (+`ByT5` if Franco) |
| `POST /api/v1/intent` | MASSIVE 60-intent + top-3 candidates + decoupled `scope_status` | `AraBERT` Intent or LR (+`ByT5` if Franco) |

---

## 3. Verified Live Request & Response Examples

All examples below were captured directly from `http://127.0.0.1:8000` ([results/backend/live_http_examples.json](../results/backend/live_http_examples.json)):

### PowerShell Invocation Example (`POST /api/v1/analyze`)
```powershell
$body = @{
  text = "zabot el alarm el sa3a 8"
  tasks = @("language_detection", "transliteration", "normalization", "sentiment", "intent")
  device = "auto"
  sentiment_backend = "auto"
  intent_backend = "auto"
  pipeline_profile = "improved"
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/v1/analyze" -ContentType "application/json; charset=utf-8" -Body $body
```

### Real Captured HTTP Outputs (Single-Worker Server, CUDA)

| Input Example | Endpoint | HTTP | Normalized Output | Sentiment / Intent / Scope | Warnings & Latency |
| --- | --- | ---: | --- | --- | --- |
| `"انا مبسوطة أوي بالنتيجة"` | `/analyze` | `200` | `أنا مبسوطة أوي بالنتيجة` | `POSITIVE` \| `general_quirky` (`non_actionable_candidate`) | `ByT5` skipped (`unloaded_lazy`); cold 1st load `6,259 ms` |
| `"ana msh fahma 7aga"` | `/transliterate` | `200` | `أنا مش فاهمة حاجة` | Skipped | Cold `ByT5` load + translit `316.46 ms` |
| `"ana 3andy meeting bokra"` | `/analyze` | `200` | `أنا عندي meeting بكرة` | `OBJECTIVE` \| `calendar_query` (`in_scope_candidate`) | `[]` |
| `"zabot el alarm el sa3a 8"` | `/analyze` | `200` | `زبوط الـ alarm الساعة 8` | `OBJECTIVE` \| `alarm_set` (`in_scope_candidate`) | `[]` |
| `"el app msh sha8al"` | `/analyze` | `200` | `الـ app مش شغال` | `OBJECTIVE` \| `iot_wemo_off` (`ambiguous`) | Low score `0.132 < 0.40`, narrow margin |
| `"الموبايل حلو بس البطارية ضعيفة"` | `/sentiment` | `200` | `الموبايل حلو بس البطارية ضعيفة` | `OBJECTIVE` (known ASTD `MIXED` limitation) | Script-only dialect caveat |
| `"Please cancel my meeting tomorrow."` | `/intent` | `200` | `Please cancel my meeting tomorrow.` | `play_audiobook` (`possible_out_of_scope`) | English-only caveat (ar-SA trained classifier) |
| `"eb3at el file 3ala sara@masrinlp.eg aw https://masrinlp.eg/v1 el sa3a 9"` | `/analyze` | `200` | `ابعت الـ file على sara@masrinlp.eg أو https://masrinlp.eg/v1 الساعة 9` | `OBJECTIVE` \| `email_sendemail` (`in_scope_candidate`) | URL/email/number 100% intact |
| `"الجو وحش النهاردة بس أنا مش بسأل على توقعات الطقس دلوقتي"` | `/intent` | `200` | `الجو وحش النهاردة بس أنا مش بسأل على توقعات الطقس دلوقتي` | Top-1 `weather_query` \| `non_actionable_candidate` | Explicit contrast negation warning |
| `"عايز أحول 2000 جنيه من حسابي البنكي لكريدت كارد تاني"` | `/intent` | `200` | `عايز أحول 2000 جنيه من حسابي البنكي لكريدت كارد تاني` | Top-1 `email_sendemail` \| `possible_out_of_scope` | Low score `0.248 < 0.40`, OOD banking |
| `""` (empty) | `/analyze` | `422` | — | `error: "validation_error"` | Sanitized JSON, zero path leaks |
| `"a" * 2005` (oversized) | `/analyze` | `422` | — | `error: "validation_error"` | Rejects >2,000 chars |

---

## 4. Standardized Error Responses

| HTTP Status | Error Code | Trigger Condition |
| ---: | --- | --- |
| `400` | `invalid_request` / `invalid_request_type` | Domain `ValueError` or `TypeError` passed to engine validation |
| `413` | `payload_too_large` | HTTP body `> 32,768` bytes |
| `422` | `validation_error` | Empty string, `> 2,000` chars, invalid option/task, or disallowed extra JSON field |
| `500` | `inference_runtime_error` / `internal_server_error` | Unhandled runtime error (sanitized, no stack trace) |
| `503` | `server_overloaded` / `model_unavailable` / `cuda_unavailable` / `cuda_out_of_memory` | Queue saturated (`8/8`), missing weights, missing CUDA when explicit `cuda`, or GPU OOM |
