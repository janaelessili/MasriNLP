# MasriNLP — Unified Engine API & Result Schema Specification (`v1.0.0`)

This document defines the versioned JSON-serializable response contract returned by `MasriEngine.analyze().to_dict()` ([src/engine/schemas.py](../src/engine/schemas.py)), designed directly for upcoming FastAPI integration without changing downstream classifier internals.

## 1. Supported Tasks & Validation Rules

- **Schema Version:** `"1.0.0"` (`ENGINE_SCHEMA_VERSION`).
- **Supported `tasks` values:** `"language_detection"`, `"transliteration"`, `"normalization"`, `"sentiment"`, `"intent"`, `"full"` (default when `tasks=None`).
- **Input constraints:** Must be `str`, non-empty after Unicode `NFC` normalization and `.strip()`, and `<= 2,000` characters (`max_input_chars` in [configs/engine.json](../configs/engine.json)). Invalid types raise `TypeError`; empty, oversized, or unknown task inputs raise `ValueError`.
- **No external action execution:** `execute_external_actions` is permanently `false`. Intent predictions classify and scope user requests without executing alarms, emails, purchases, or device commands.

## 2. Top-Level Response Fields (`UnifiedAnalysisResult.to_dict()`)

| Field | Type | Description |
| --- | --- | --- |
| `request_id` | `string` | Unique UUID4 identifier generated per call. |
| `schema_version` | `string` | Contract version (`"1.0.0"`). |
| `pipeline_profile` | `string` | Language pipeline profile used (`"improved"` or `"legacy"`). |
| `original_text` | `string` | Exact unmodified input string. |
| `detected_language` | `string` | Sentence-level script/language category (never claims dialect ID from Arabic script alone). |
| `language_spans` | `list[dict]` | Token-level spans with `text`, `start`, `end` (exact relative to `original_text`), `category`, `is_uncertain`, `possible_categories`, and `evidence`. |
| `raw_transliteration` | `string` | Unprotected raw `ByT5` output when transliteration is requested and `ByT5` runs; otherwise `""`. |
| `code_switching_output` | `string` | Token-order-preserving reconstruction with protected English/URL/number spans intact. |
| `normalized_text` | `string` | Conservative Egyptian Arabic display normalization preserving dialect, negation, and proclitic `لـ`/`بـ`/`الـ`. |
| `protected_tokens` | `list[dict]` | Structured/English tokens excluded from `ByT5` rewriting. |
| `sentiment` | `dict` | Completed sentiment object (`status: "completed"`, `sentiment`, `processed_text`, `model_name`, `class_scores`, `score_type`), explicit `{"status": "skipped", "reason": ...}`, or `{"status": "failed", "error": ...}`. |
| `intent` | `dict` | Completed intent object (`status: "completed"`, `intent`, `intent_arabic`, `intent_english`, `scenario`, `processed_text`, `class_scores`, `score_type`, `model_name`), or explicit `skipped` / `failed` marker. |
| `scenario` | `string` | MASSIVE scenario name when intent runs, `"skipped"` if skipped, or `"failed"` on failure. |
| `top_intents` | `list[dict]` | Top-3 ranked MASSIVE candidates preserved verbatim even when `scope_status` flags uncertainty/OOD/non-actionable. |
| `prediction_status` | `dict` | When intent runs: `status`, `model_prediction_status` (`confident`, `low_confidence`, `ambiguous`, `unsupported`), decoupled Phase 06 `scope_status` (`in_scope_candidate`, `uncertain`, `ambiguous`, `possible_out_of_scope`, `possible_multi_intent`, `non_actionable_candidate`), `is_actionable_candidate`, `scope_evidence`, and `scope_warnings`. |
| `warnings` | `list[string]` | Deduplicated warnings across input length, script ambiguity, unsupported English inputs, uncertainty scores, and explicit task errors. |
| `models_used` | `dict` | Map of `{"transliteration": str\|null, "sentiment": str\|null, "intent": str\|null}`. Uninvoked models report `null`. |
| `devices_used` | `dict` | Map of execution device (`"cuda"`, `"cpu"`, or `null`) per stage. |
| `fallback_events` | `list[dict]` | Explicit fallback audit records (`component`, `from`, `to`, `reason`) whenever automatic GPU->CPU or auto-policy downgrade occurs. |
| `timing_breakdown_ms` | `dict` | Stage timings (`language_detection`, `transliteration_and_code_switching`, `normalization`, `sentiment`, `intent`) in ms (`0.0` when skipped). |
| `total_processing_time_ms` | `float` | End-to-end wall-clock duration in milliseconds. |
| `is_simulation` | `bool` | Strictly `false`; no placeholder predictions are ever synthesized. |
| `task_statuses` | `dict` | Explicit per-task execution state (`completed`, `completed (dependency)`, `completed (no_franco_input)`, `skipped`, or `failed`). |

## 3. Verified Live Response Example (Captured from CUDA CLI Smoke Test)

Command: `.venv\Scripts\python.exe scripts\demo_engine.py --device cuda --text "el alarm bokra el sa3a 7" --json`

```json
{
  "request_id": "5985aa74-9e41-493c-9cb5-9372515c27e1",
  "schema_version": "1.0.0",
  "pipeline_profile": "improved",
  "original_text": "el alarm bokra el sa3a 7",
  "detected_language": "mixed_franco_english",
  "raw_transliteration": "الالارم بكرة الساعة 7",
  "code_switching_output": "الـ alarm بكرة الساعة 7",
  "normalized_text": "الـ alarm بكرة الساعة 7",
  "sentiment": {
    "sentiment": "OBJECTIVE",
    "model_name": "exp_b_weighted_ce",
    "score_type": "softmax_probability",
    "status": "completed"
  },
  "intent": {
    "status": "completed",
    "intent": "alarm_set",
    "intent_arabic": "ضبط منبه",
    "intent_english": "Set Alarm",
    "scenario": "alarm",
    "model_name": "arabert_intent_sqrt_inverse_freq",
    "score_type": "softmax_probability"
  },
  "prediction_status": {
    "status": "completed",
    "model_prediction_status": "low_confidence",
    "scope_status": "uncertain",
    "is_actionable_candidate": false,
    "scope_evidence": ["low_uncalibrated_score:0.3179<0.40"]
  },
  "models_used": {
    "transliteration": "byt5_short_expanded_v1",
    "sentiment": "exp_b_weighted_ce",
    "intent": "arabert_intent_sqrt_inverse_freq"
  },
  "devices_used": {
    "transliteration": "cuda",
    "sentiment": "cuda",
    "intent": "cuda"
  },
  "is_simulation": false
}
```

## 4. Explicit Skipped & Failure Markers

When calling `engine.analyze("el alarm bokra el sa3a 7", tasks=["language_detection"])`:

```json
{
  "sentiment": {"status": "skipped", "reason": "Task 'sentiment' not requested"},
  "intent": {"status": "skipped", "reason": "Task 'intent' not requested"},
  "scenario": "skipped",
  "prediction_status": {"status": "skipped", "reason": "Task 'intent' not requested"},
  "models_used": {"transliteration": null, "sentiment": null, "intent": null}
}
```
