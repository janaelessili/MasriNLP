# MasriNLP — Phase 08 Frontend Integration Contract (`v1.0.0`)

This contract specifies all HTTP interfaces, TypeScript interfaces, error formats, UI score disclaimers, and lifecycle rules for integrating the upcoming Phase 08 React web frontend with the local Phase 07 FastAPI backend.

---

## 1. Connection & CORS Rules

- **Base URL:** `http://127.0.0.1:8000`
- **API Prefix:** `/api/v1`
- **Allowed Browser Origins (CORS):**
  - `http://localhost:5173`
  - `http://127.0.0.1:5173`
- **Credentials / Methods / Headers:** `allow_credentials = false`, methods `GET`, `POST`, `OPTIONS`; custom allowed header `X-Request-ID` (`Content-Type: application/json`).
- **Response Correlation Headers:** Every response returns `X-Request-ID` and `X-Process-Time-Ms`.

---

## 2. Endpoint Quick Reference

| Method | Path | Neural Load? | Purpose |
| --- | --- | --- | --- |
| `GET` | `/api/v1/health` | Never | Fast liveness status & server uptime. |
| `GET` | `/api/v1/ready` | Never | Readiness (`200` or `503`), lazy/loaded/missing component states, queue counts. |
| `GET` | `/api/v1/models` | Never | Model architectures, validated metrics, load counts, RAM/VRAM snapshot. |
| `GET` | `/api/v1/capabilities` | Never | Supported tasks, backends, limits (`2000` chars), and caveats. |
| `GET` | `/api/v1/intents` | Never | All 60 MASSIVE intents + 18 scenarios (EN/AR) & scope status labels. |
| `POST` | `/api/v1/analyze` | Only needed models | Unified single-pass pipeline + selective/full analysis. |
| `POST` | `/api/v1/detect-language` | Never | Token spans (`start`, `end`, `category`, `evidence`) & sentence language. |
| `POST` | `/api/v1/transliterate` | Lazy `ByT5` (if Franco) | Code-switched Franco -> Egyptian Arabic preserving English/URLs/numbers. |
| `POST` | `/api/v1/normalize` | Never | Conservative Egyptian Arabic display normalization. |
| `POST` | `/api/v1/sentiment` | Lazy `AraBERT` Sentiment (+`ByT5` if Franco) | 4-class sentiment (`POSITIVE`, `NEGATIVE`, `MIXED`, `OBJECTIVE`). |
| `POST` | `/api/v1/intent` | Lazy `AraBERT` Intent (+`ByT5` if Franco) | Top-3 intents + bilingual labels + decoupled `scope_status`. |

---

## 3. Validated TypeScript Definitions (`src/types/masrinlp.ts`)

```ts
export type AllowedDevice = "auto" | "cpu" | "cuda";
export type AllowedBackend = "auto" | "transformer" | "classical";
export type AllowedProfile = "improved" | "legacy";
export type AllowedTask =
  | "language_detection"
  | "transliteration"
  | "normalization"
  | "sentiment"
  | "intent"
  | "full";

export type ComponentLifecycleState =
  | "unloaded_lazy"
  | "loaded"
  | "missing"
  | "failed";

export type SentimentLabel = "POSITIVE" | "NEGATIVE" | "MIXED" | "OBJECTIVE";

export type PredictionStatus =
  | "confident"
  | "low_confidence"
  | "ambiguous"
  | "unsupported_language";

export type ActionabilityScopeStatus =
  | "in_scope_candidate"
  | "uncertain"
  | "ambiguous"
  | "possible_out_of_scope"
  | "possible_multi_intent"
  | "non_actionable_candidate";

export interface SingleTaskRequest {
  text: string; // Non-empty after trim, max 2000 NFC chars
  device?: AllowedDevice;
  pipeline_profile?: AllowedProfile;
  sentiment_backend?: AllowedBackend;
  intent_backend?: AllowedBackend;
}

export interface AnalysisRequest extends SingleTaskRequest {
  tasks?: AllowedTask[];
}

export interface LanguageSpan {
  text: string;
  start: number; // Exact character offset into original_text
  end: number;
  category: string;
  is_uncertain: boolean;
  possible_categories: string[];
  evidence: string[];
}

export interface ProtectedToken {
  text: string;
  start: number;
  end: number;
  category: string;
}

export interface TopIntentCandidate {
  rank: number;
  intent: string;
  intent_id: number;
  intent_english: string;
  intent_arabic: string;
  scenario: string;
  score: number; // Raw softmax or linear score (uncalibrated)
}

export interface CompletedSentimentPayload {
  status: "completed";
  original_text: string;
  processed_text: string;
  sentiment: SentimentLabel;
  model_name: string;
  class_scores: Record<SentimentLabel, number>;
  score_type: "softmax_probability" | "predict_proba" | "decision_function" | "none";
  warnings: string[];
  processing_time_ms: number;
  is_simulation: false;
}

export interface CompletedIntentPayload {
  status: "completed";
  intent: string;
  intent_arabic: string;
  intent_english: string;
  scenario: string;
  processed_text: string;
  class_scores: Record<string, number>;
  score_type: "softmax_probability" | "predict_proba" | "decision_function" | "none";
  model_name: string;
  is_simulation: false;
}

export interface SkippedOrFailedTaskPayload {
  status: "skipped" | "failed";
  reason?: string;
  error?: string;
}

export interface CompletedPredictionStatusPayload {
  status: "completed";
  model_prediction_status: PredictionStatus;
  scope_status: ActionabilityScopeStatus;
  is_actionable_candidate: boolean;
  scope_evidence: string[];
  scope_warnings: string[];
}

export interface FallbackEvent {
  component: string;
  from: string;
  to: string;
  reason: string;
}

export interface UnifiedAnalysisResponse {
  request_id: string;
  schema_version: string;
  pipeline_profile: AllowedProfile;
  original_text: string;
  detected_language: string;
  language_spans: LanguageSpan[];
  raw_transliteration: string;
  code_switching_output: string;
  normalized_text: string;
  protected_tokens: ProtectedToken[];
  sentiment: CompletedSentimentPayload | SkippedOrFailedTaskPayload;
  intent: CompletedIntentPayload | SkippedOrFailedTaskPayload;
  scenario: string; // MASSIVE scenario, "skipped", or "failed"
  top_intents: TopIntentCandidate[];
  prediction_status: CompletedPredictionStatusPayload | SkippedOrFailedTaskPayload;
  task_statuses: Record<string, string>;
  warnings: string[];
  models_used: {
    transliteration: string | null;
    sentiment: string | null;
    intent: string | null;
  };
  devices_used: {
    transliteration: "cuda" | "cpu" | null;
    sentiment: "cuda" | "cpu" | null;
    intent: "cuda" | "cpu" | null;
  };
  fallback_events: FallbackEvent[];
  timing_breakdown_ms: Record<string, number>;
  total_processing_time_ms: number;
  is_simulation: false;
}

export interface ApiErrorResponse {
  error:
    | "validation_error"
    | "invalid_request"
    | "invalid_request_type"
    | "payload_too_large"
    | "model_unavailable"
    | "server_overloaded"
    | "cuda_out_of_memory"
    | "cuda_unavailable"
    | "engine_uninitialized"
    | "http_error"
    | "internal_server_error";
  message: string;
  status_code: number;
  request_id: string | null;
  details?: Array<{ loc: Array<string | number>; msg: string; type: string }>;
}

export interface ComponentState {
  name: string;
  task: string;
  state: ComponentLifecycleState;
  artifacts_present: boolean;
  device: string | null;
  load_count: number;
  error: string | null;
}

export interface ReadyResponse {
  ready: boolean;
  initialization_state: "ready" | "initializing" | "degraded" | "failed" | "stopped";
  cuda_available: boolean;
  active_requests: number;
  max_concurrent_requests: number;
  queued_requests: number;
  max_queued_requests: number;
  components: Record<string, ComponentState>;
  warnings: string[];
}
```

---

## 4. UI Rendering & Behavioral Rules for Phase 08

1. **Client Validation Before Dispatch:** Enforce `text.trim().length > 0` and `text.length <= 2000`, displaying immediate inline validation rather than firing empty requests.
2. **Highlighting Tokens Without Drift:** Always slice `original_text.slice(span.start, span.end)` for `language_spans` highlights (`direction: ltr` vs `rtl`); offsets remain exact across Unicode NFD inputs (`0` offset errors).
3. **Model Scores & Actionability Separation:**
   - Never label `score_type === "softmax_probability"` or `"decision_function"` as *"Calibrated Confidence"* or *"Probability of correctness"*; render the exact `score_type` label in tooltips.
   - Always render `prediction_status.scope_status` alongside `top_intents` so users see clearly when an input is `"non_actionable_candidate"`, `"possible_out_of_scope"`, `"possible_multi_intent"`, or `"ambiguous"`, without ever claiming any external alarm/email/order was executed.
4. **Handling `unloaded_lazy`, `skipped`, `failed`, `fallback_events`, and `503`:**
   - Treat `state === "unloaded_lazy"` as **ready & healthy** (warmed on demand). Show a subtle loading badge on first Franco request while ByT5 initializes (~1s cold start).
   - Check `sentiment.status === "completed"` and `intent.status === "completed"` before rendering charts; render explicit skipped/failed cards otherwise.
   - Surface `fallback_events` and `warnings` visibly whenever CUDA->CPU fallback, English-sentiment caveat, or ambiguous-token retention occurs.
   - On HTTP `503` (`error === "server_overloaded"`), retry at most once after brief backoff (`>= 500 ms`); never tight-loop retries against `422` or `413`.
5. **Recommended Fetch Helper:**
```ts
export async function analyzeText(
  req: AnalysisRequest,
  signal?: AbortSignal,
): Promise<UnifiedAnalysisResponse> {
  const res = await fetch("http://127.0.0.1:8000/api/v1/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
    signal,
  });
  const data = await res.json();
  if (!res.ok) {
    throw data as ApiErrorResponse;
  }
  return data as UnifiedAnalysisResponse;
}
```
