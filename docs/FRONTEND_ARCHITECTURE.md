# MasriNLP — Frontend Architecture

**Phase:** 08 — React Web Frontend & Full-Stack Integration  
**Project Root:** `F:\MNU\Lvl 400\NLP\MasriNLP`  
**Backend API Contract:** `docs/FRONTEND_INTEGRATION_CONTRACT.md` & `docs/openapi_v1.json` (`schema_version: "1.0.0"`)

---

## 1. Technology Stack & Pinned Dependencies (`frontend/package.json`)

| Package | Version | Purpose |
| --- | --- | --- |
| `react` / `react-dom` | `18.3.1` | Core UI runtime and concurrent React rendering |
| `react-router-dom` | `6.28.0` | Client-side routing across all 8 application views (`v7_startTransition`, `v7_relativeSplatPath` flags enabled) |
| `typescript` | `5.7.2` | Strict compile-time type safety matching `src/types/masrinlp.ts` |
| `vite` + `@vitejs/plugin-react` | `5.4.21` / `4.3.4` | Fast local dev server (`localhost:5173`) and chunked production builds |
| `tailwindcss` + `postcss` + `autoprefixer` | `3.4.17` | Responsive utility CSS, RTL logical properties (`ms-*`, `ps-*`, `border-e`), dark-mode `class` strategy |
| `lucide-react` | `0.468.0` | Consistent UI vector iconography |
| `recharts` | `2.15.1` | Responsive charts for historical training/validation progress & comparison metrics |
| `eslint` + `typescript-eslint` + `eslint-plugin-react-hooks` | `9.17.0` / `8.18.2` | Static code quality and hook rule enforcement |
| `vitest` + `@testing-library/react` + `@testing-library/jest-dom` + `jsdom` | `2.1.8` / `16.1.0` / `25.0.1` | Component, Unicode offset, and mocked-error UI testing |

All npm packages (`378` installed packages) reside exclusively inside `F:\MNU\Lvl 400\NLP\MasriNLP\frontend\node_modules` with npm caches redirected to `F:\MNU\Lvl 400\NLP\MasriNLP\.cache\npm`.

---

## 2. Directory Layout (`frontend/src/`)

```text
frontend/src/
├── api/
│   └── client.ts                 # Typed fetch wrapper, DEFAULT_API_BASE_URL, MasriApiError, AbortSignal support
├── components/
│   ├── BrandLogo.tsx             # Inline custom geometric MasriNLP SVG mark + bilingual wordmark
│   ├── CopyButton.tsx            # Clipboard copy action with accessible feedback
│   ├── IntentCard.tsx            # Top intent, Top-3 candidates, decoupled actionability scope, read-only warning
│   ├── SentimentCard.tsx         # 4-class sentiment scores (prob bars vs. raw Linear SVM margins)
│   ├── TechnicalDetailsCard.tsx  # Expandable request_id, models_used, devices_used, timings, fallbacks & JSON export
│   ├── TextComposer.tsx          # Auto-dir textarea, 2,000-codepoint limit, Ctrl+Enter, example loader, cancellation
│   └── TokenHighlighter.tsx      # Code-point-safe color highlighting & inspection of language_spans
├── contexts/
│   └── AppContext.tsx            # Global UI preferences, localStorage persistence, 15s health/ready/models polling
├── data/
│   ├── examples.ts               # 13 curated Arabic/Franco/English/mixed/edge-case test inputs
│   └── researchMetrics.ts        # Verified validation metrics, epoch curves & confusion matrices (zero test split data)
├── hooks/
│   └── useInferenceRequest.ts    # Request-sequence race guard, duplicate-submission lock & AbortController cleanup
├── i18n/
│   └── translations.ts           # Complete English (LTR) and Arabic (RTL) translation dictionary
├── layouts/
│   └── AppLayout.tsx             # Collapsible sidebar, mobile drawer, connection badge, theme & language switchers
├── pages/
│   ├── OverviewPage.tsx          # Architecture summary, quick launch cards, live model registry states & caveats
│   ├── WorkspacePage.tsx         # Unified POST /api/v1/analyze workbench
│   ├── FrancoPage.tsx            # Unidirectional Franco -> Egyptian Arabic view (POST /api/v1/transliterate)
│   ├── TextProcessingPage.tsx    # 0-neural-load Language Detection & Conservative Display Normalization + diff highlight
│   ├── SentimentPage.tsx         # Single classifier + AraBERT vs. Classical Compare Mode (POST /api/v1/sentiment)
│   ├── IntentPage.tsx            # Intent + decoupled Scope Evaluator + live searchable 60-intent / 18-domain catalog
│   ├── LaboratoryPage.tsx        # Historical research validation benchmarks, charts & confusion matrices
│   └── SettingsPage.tsx          # Device/backend/profile defaults, live health/VRAM telemetry & privacy notices
├── styles/
│   └── index.css                 # Tailwind directives and utility styles
├── test/
│   ├── setup.ts                  # jsdom ResizeObserver, matchMedia & URL.createObjectURL shims
│   ├── unicode.test.ts           # UTF-16 vs. Unicode code-point slicing and highlighting tests
│   └── components.test.tsx       # Component, RTL/dark toggle, Settings propagation & HTTP error UI tests
├── types/
│   └── masrinlp.ts               # Exact TypeScript mirrors of FastAPI schema_version="1.0.0" payloads
├── utils/
│   ├── cn.ts                     # Minimal className helper
│   └── unicode.ts                # Code-point-safe offset slicing, segment builder & direction detection
├── App.tsx                       # Router & route-to-page mapping
└── main.tsx                      # React root entry point
```

---

## 3. Architectural Principles & State Flow

1. **Thin UI Over Real Local Inference:** Every prediction in `WorkspacePage`, `FrancoPage`, `TextProcessingPage`, `SentimentPage`, and `IntentPage` comes strictly from the localhost FastAPI API (`http://127.0.0.1:8000` by default via `VITE_API_BASE_URL`). No mock predictions or external LLM APIs exist.
2. **Global Functional Settings (`AppContext.tsx`):**
   - Stores ONLY interface & default inference preferences (`locale`, `theme`, `preferredDevice`, `preferredSentimentBackend`, `preferredIntentBackend`, `preferredPipelineProfile`) in `localStorage` under `masrinlp_ui_prefs_v1`.
   - Zero user input text or inference responses are persisted in browser storage or cookies.
   - Polls `GET /api/v1/health`, `/api/v1/ready`, `/api/v1/models`, and `/api/v1/capabilities` every 15 seconds while cleanly surfacing offline/degraded banners when unreachable.
3. **Request Safety (`useInferenceRequest.ts`):**
   - Prevents accidental double clicks during model warm-up (`loading` lock), cancels superseded browser fetches via `AbortController`, and ignores stale responses using monotonic sequence IDs (`seqRef`).
   - Displays an honest notice when cancelled in the browser that any backend ML inference already started finishes safely on the worker thread before freeing GPU locks.
4. **Unicode Code-Point Offset Safety (`utils/unicode.ts`):**
   - Python backend offsets (`language_spans[i].start`, `.end`) count Unicode **code points** (`len(str)`), whereas JavaScript `String.prototype.slice` counts UTF-16 code units (splitting surrogate pairs on emojis/extended characters).
   - `sliceByCodePoints` and `buildHighlightSegments` index via `Array.from(text)` code-point arrays so mixed Arabic + Franco + emoji spans never shift or truncate characters.
5. **Lazy & Honest State Representation:**
   - System badges distinguish `unloaded_lazy` (artifacts verified on disk, zero GPU memory used yet), `loaded`, `missing`, and `failed`.
   - Task cards distinguish `completed`, `skipped`, and `failed` (`status` field) without faking missing outputs.
   - `SentimentCard` renders proportional bars only for `softmax_probability` and `predict_proba` (labeled uncalibrated), while `decision_function` (Linear SVM margins) renders signed numerical score readouts cleanly without fabricated percentages.
   - `IntentCard` decouples `intent` (closed-set 60-class prediction) from `prediction_status.scope_status` and reminds users that MasriNLP never executes actions.

---

## 4. Production Build & Chunking (`frontend/vite.config.ts`)

Vite splits production bundles into deterministic manual chunks (`react`, `charts`, `icons`, plus app CSS/JS) outputting to `frontend/dist/`. Verified latest build output:
- `dist/index.html` (`0.76 kB`)
- `dist/assets/index-*.css` (`29.06 kB`)
- `dist/assets/icons-*.js` (`17.49 kB`)
- `dist/assets/index-*.js` (`129.94 kB`)
- `dist/assets/react-*.js` (`165.04 kB`)
- `dist/assets/charts-*.js` (`397.08 kB`)
