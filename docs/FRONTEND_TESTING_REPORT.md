# MasriNLP — Frontend & Full-Stack Testing Report (Phase 08)

**Verification Date (UTC):** `2026-12-12`  
**Frontend Origin:** `http://localhost:5173`  
**Backend Origin:** `http://127.0.0.1:8000` (`schema_version: "1.0.0"`)

---

## 1. Automated Verification Summary

| Verification Suite | Scope | Command / Artifact | Observed Result |
| --- | --- | --- | --- |
| TypeScript Check | Strict TS across `frontend/src` + tests | `npm run typecheck` (`tsc --noEmit`) | **PASS** (0 errors) |
| ESLint Check | React Hooks & TS lint rules | `npm run lint` (`eslint src`) | **PASS** (0 errors, 0 warnings) |
| Production Bundle | Vite + TS build + chunk splitting | `npm run build` | **PASS** (`built in 3.12s`, `dist/` clean) |
| Vitest + Testing Library | Unicode offsets & 10 React UI workflows (jsdom) | `npm test` (`src/test/*.test.ts*`) | **PASS** (`13 / 13` tests, `2 / 2` files, `5.53s`) |
| Live Full-Stack HTTP E2E | Live Vite `:5173` + Live FastAPI `:8000` (all 13 prompts, CORS, validation, single-pass, CPU override) | `scripts/verify_fullstack_e2e.py` -> `results/frontend/live_fullstack_e2e.json` | **PASS** (`70 / 70` assertions, `17s`) |
| Full Python Regression Suite | Phases 02–07 unit + CUDA integration tests | `.venv\Scripts\python.exe -m pytest -v tests` | **PASS** (`56 / 56` passed, `2` upstream warnings, `288.82s`) |
| Artifact & Split Hash Audit | Locked datasets + trained model weights | `results/engine/baseline_snapshot.json` SHA-256 check | **PASS** (`19 / 19` identical, `0` diffs) |
| Real Chrome Visual QA | Chrome DevTools MCP (`browser` subagent `68d4dd82-3f0d-4311-8d65-c9652c890248`) | Chrome DevTools attachment | **UNAVAILABLE / BLOCKED** (`DevToolsActivePort` missing `ENOENT`) |

---

## 2. Browser Automation Limitation (Reported Honestly)

Attempted automated inspection of `http://localhost:5173` via the `browser` subagent failed because Chrome DevTools could not locate `C:\Users\Admin\AppData\Local\Google\Chrome\User Data\DevToolsActivePort` (`ENOENT`). Consistent with Phase 08 storage constraints (~`2.31 GB` free on drive `C:\`) and the rule against unnecessary large downloads or bypassing host checks, heavy headless browser runtimes (e.g., Playwright/Chromium) were not downloaded.

**Impact:**
- All client routes (`/`, `/workspace`, `/franco`, `/text-processing`, `/sentiment`, `/intent`, `/laboratory`, `/settings`), Tailwind dark/light/RTL/LTR logic, Recharts rendering components, code-point-safe highlights, error states, and API client wiring are verified in **jsdom/Vitest (13/13 tests)** AND live Vite/FastAPI **HTTP E2E (70/70 assertions)**.
- Actual visual pixel rendering, responsive Chrome viewport overflow inspection across desktop/tablet/mobile, and Chrome DevTools console screenshots could **not** be visually confirmed in a live Chrome window during this automated session.

---

## 3. Vitest UI & Unicode Coverage (`13 / 13` Passed)

### `src/test/unicode.test.ts` (3 tests)
1. Emoji surrogate pair handling in `sliceByCodePoints` and `buildHighlightSegments` matching Python backend character indices.
2. Combining marks and Arabic diacritics alignment across highlighted spans.
3. Heuristic RTL/LTR detection (`detectTextDirection`) and diff highlighting (`computeWordHighlights`).

### `src/test/components.test.tsx` (10 tests)
1. Honest offline backend banner, English -> Arabic (`العربية`) switch updating `<html dir="rtl" lang="ar">`, and Light -> Dark theme toggle (`class="dark"`).
2. Empty text client validation + `SettingsPage` `device="cpu"` persistence into `localStorage` (`masrinlp_ui_prefs_v1`) and propagation into `WorkspacePage` API calls.
3. `SentimentCard` Linear SVM `decision_function` numeric display without fabricated probability bars, plus `IntentCard` `non_actionable_candidate` warning with read-only non-execution guarantee.
4. `LaboratoryPage` historical validation comparison charts & tables rendering cleanly.
5. `FrancoPage` unidirectional conversion, Raw Unprotected vs. Code-Switched output, `TechnicalDetailsCard` expansion, and local JSON download trigger (`URL.createObjectURL` + anchor click).
6. `TextProcessingPage` deterministic `detectLanguage` & `normalize` modes including `<mark>` diff highlights.
7. `SentimentPage` Compare Mode invoking both `transformer` and `classical` backends and displaying disagreement warnings transparently.
8. `IntentPage` expandable live MASSIVE catalog (`GET /api/v1/intents`) and domain filtering.
9. `TextComposer` oversized (>2,000 chars) guard and `HTTP 503` (`SERVER_OVERLOADED`) error box with `request_id`.
10. Responsive mobile navigation drawer open/close toggle in `AppLayout`.

*(Note: Recharts logs a benign `width(0) height(0)` warning in jsdom because `ResizeObserver` returns zero dimensions in headless DOM.)*

---

## 4. Live Full-Stack HTTP E2E Measurements (`results/frontend/live_fullstack_e2e.json`)

Executed against live Vite (`http://localhost:5173`) and live FastAPI (`http://127.0.0.1:8000`) cleanly passing **`70 / 70` assertions**:

### Infrastructure & Validation Checks
- **All 8 SPA routes (`/`, `/workspace`, `/franco`, `/text-processing`, `/sentiment`, `/intent`, `/laboratory`, `/settings`)** served `HTTP 200` containing `<title>MasriNLP` and `<div id="root">`.
- **CORS Preflight (`OPTIONS /api/v1/analyze`)** with `Origin: http://localhost:5173` returned `HTTP 200` and `access-control-allow-origin: http://localhost:5173` (no wildcard `*`).
- **System Endpoints:** `/health` (`ok`), `/ready` (`ready=true, cuda_available=true`), `/capabilities` (`max_input_chars=2000`, `execute_external_actions=false`, `scores_calibrated=false`), `/intents` (`60` intents / `18` scenarios).
- **422 Validation:** Empty `"   "`, oversized `"a" * 2001`, and disallowed `device="tpu"` all rejected cleanly with `HTTP 422`.
- **Singleton & Memory Telemetry Post-Run (`32` improved requests, `18` ByT5 calls, `0` fallbacks):**
  - `byt5_transliteration`: `state="loaded", load_count=1, device="cuda"`
  - `sentiment_transformer`: `state="loaded", load_count=1, device="cuda"`
  - `intent_transformer`: `state="loaded", load_count=1, device="cuda"`
  - `cuda_allocated_mib: 2190.62 MiB`, `cuda_reserved_mib: 2380.0 MiB`, `process_rss_mib: 6756.82 MiB`, `system_avail_ram_mib: 1066.44 MiB`.

### Real Representative Input Results (`POST /api/v1/analyze`, `device="auto"`, `profile="improved"`)

| Prompt ID | Detected Language | Normalized Output | Sentiment | Intent / Scenario | Scope Status (`Actionable`) | Engine Time (ms) |
| --- | --- | --- | --- | --- | --- | ---: |
| `franco_basic` | `franco` | أنا مش فاهمة حاجة | `OBJECTIVE` | `general_quirky` (`general`) | `non_actionable_candidate` (`False`) | `5,035.66`* |
| `cs_meeting` | `mixed_franco_english` | أنا عندي meeting بكرة | `OBJECTIVE` | `calendar_query` (`calendar`) | `in_scope_candidate` (`True`) | `455.92` |
| `franco_alarm` | `mixed_franco_english` | زبوط الـ alarm الساعة 8 | `OBJECTIVE` | `alarm_set` (`alarm`) | `in_scope_candidate` (`True`) | `373.49` |
| `cs_app_down` | `mixed_franco_english` | الـ app مش شغال | `OBJECTIVE` | `iot_wemo_off` (`iot`) | `ambiguous` (`False`) | `261.11` |
| `franco_happy` | `franco` | أنا فرحانة أوي | `POSITIVE` | `general_quirky` (`general`) | `non_actionable_candidate` (`False`) | `208.77` |
| `arabic_positive` | `arabic_script` | أنا مبسوطة أوي بالنتيجة | `POSITIVE` | `general_quirky` (`general`) | `non_actionable_candidate` (`False`) | `12.08` |
| `arabic_mixed` | `arabic_script` | الموبايل حلو بس البطارية ضعيفة | `OBJECTIVE` | `general_quirky` (`general`) | `non_actionable_candidate` (`False`) | `13.94` |
| `cs_email` | `mixed_franco_english` | ابعت الـ report للـ manager على الـ email | `OBJECTIVE` | `email_sendemail` (`email`) | `in_scope_candidate` (`True`) | `472.07` |
| `structured_tokens` | `mixed_franco_english` | ابعت الـ file على sara@masrinlp.eg أو https://masrinlp.eg/v1 الساعة 9 | `OBJECTIVE` | `email_sendemail` (`email`) | `in_scope_candidate` (`True`) | `686.53` |
| `negated_non_action` | `arabic_script` | الجو وحش النهاردة بس أنا مش بسأل على توقعات الطقس دلوقتي | `OBJECTIVE` | `weather_query` (`weather`) | `non_actionable_candidate` (`False`) | `12.69` |
| `ood_banking` | `arabic_script` | عايز أحول 2000 جنيه من حسابي البنكي لكريدت كارد تاني | `OBJECTIVE` | `email_sendemail` (`email`) | `possible_out_of_scope` (`False`) | `13.94` |
| `english_only` | `english` | Please cancel my meeting tomorrow. | `OBJECTIVE` | `play_audiobook` (`play`) | `possible_out_of_scope` (`False`) | `1,405.33` |
| `ambiguous_short` | `arabic_script` | بكرة | `OBJECTIVE` | `calendar_query` (`calendar`) | `ambiguous` (`False`) | `11.77` |

*\*Note: First Franco request incurred initial CUDA inference warmup overhead (`5,035.66 ms`); subsequent warm Franco inputs ran in `208.77`–`686.53 ms`, and warm Arabic inputs skipping ByT5 ran in `11.77`–`13.94 ms`.*

### Real Observations & Limitations Observed Live
- **Contrastive MIXED Product Review Miss:** On `"الموبايل حلو بس البطارية ضعيفة"`, both AraBERT (`OBJECTIVE=0.271`, `NEGATIVE=0.263`, `MIXED=0.250`, `POSITIVE=0.216`) and Logistic Regression (`OBJECTIVE=0.393`, `MIXED=0.276`) leaned `OBJECTIVE` rather than `MIXED`, matching documented Phase 04B/06 failure patterns.
- **Spelling Quirks Under `ByT5`:** `"zabot"` mapped to `زبوط` rather than `ظبط` though `alarm_set` (`0.7904`) succeeded via code-switched `"الـ alarm الساعة 8"`.
- **Single-Task & CPU Checks:**
  - `/detect-language` (`0.16 ms`) and `/normalize` (`0.13 ms`, `"أنا عايزة القلم"`) ran with **zero** neural models invoked.
  - Explicit `device="cpu"` override on `"ana msh fahma 7aga"` produced `"أنا مش فاهمة حاجة"` cleanly in `3,655.41 ms`.
