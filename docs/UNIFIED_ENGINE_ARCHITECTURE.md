# MasriNLP — Unified Engine Architecture (Phase 06)

## 1. Architectural Overview

The Phase 06 Unified Engine (`src/engine/`) coordinates all three locally trained neural models and deterministic linguistic modules behind one thread-safe entry point (`MasriEngine`), configurable via [configs/engine.json](../configs/engine.json).

Key design guarantees:

1. **Single-Pass Shared Language Processing:** `LanguageDetector.detect()` executes strictly **once** per request, and `MasriNLPPipeline.process(..., precomputed_detection=...)` executes at most **once** per request when transliteration, sentiment, or intent is requested.
2. **Zero Duplicate ByT5 Calls:** The processed pipeline output (`PipelineResult`) is injected via `precomputed_pipeline` into `SentimentClassifier.predict()` and `IntentClassifier.predict()` through `resolve_downstream_text_context()`, eliminating redundant language detection and duplicate `ByT5` invocations while applying each classifier's own training-compatible preprocessing (`normalize_for_arabert_sentiment` / `normalize_for_sentiment` for sentiment; `normalize_for_intent_arabert` / `normalize_for_intent_classical` for intent).
3. **Zero Unnecessary ByT5 Execution on Non-Franco Inputs:** When `TokenCategory.FRANCO` is absent from `detection.token_spans`, `MasriNLPPipeline.process()` skips `ByT5` completely (`models_used.transliteration = null`), keeping `ByT5` weights unloaded in memory until a Franco input actually arrives.
4. **Task-Specific Lazy Singleton Lifecycle:** `ModelRegistry` (`src/engine/model_registry.py`) lazily loads and shares one instance each of `MasriNLPPipeline` (`lazy_load_model=True`), `SentimentClassifier`, and `IntentClassifier` under a reentrant lock (`threading.RLock`). Requesting `tasks=["language_detection"]` or `tasks=["normalization"]` loads zero neural models; requesting `tasks=["sentiment"]` on Arabic text leaves both `ByT5` and `IntentClassifier` unloaded.
5. **Bounded Concurrency & Observable Fallbacks:** `ResourceManager` (`src/engine/resource_manager.py`) bounds concurrent requests with a `BoundedSemaphore(max_concurrent_requests=4)`, serializes CUDA execution under `_gpu_exec_lock`, checks free GPU VRAM against `min_cuda_free_mib=700.0` before loading CUDA components, and records every GPU-to-CPU or policy fallback in `fallback_events`.

## 2. Package Layout & Versioned Configs

- [src/engine/__init__.py](../src/engine/__init__.py) — Public API exports (`MasriEngine`, `create_engine`, `ModelRegistry`, `ResourceManager`, `UnifiedAnalysisResult`, task constants, progress helpers).
- [src/engine/engine.py](../src/engine/engine.py) — `MasriEngine.from_config()`, `.analyze()`, `.get_status()`, and `.unload()`.
- [src/engine/model_registry.py](../src/engine/model_registry.py) — Thread-safe lazy singletons, load counters, fallback history tracking, and memory reclamation (`unload()`).
- [src/engine/resource_manager.py](../src/engine/resource_manager.py) — Request semaphore, GPU execution guard, VRAM resolution, and Windows working-set RAM / CUDA VRAM telemetry.
- [src/engine/schemas.py](../src/engine/schemas.py) — `UnifiedAnalysisResult`, `ENGINE_SCHEMA_VERSION = "1.0.0"`, `SUPPORTED_ENGINE_TASKS`, and `skipped_task_payload()`.
- [src/engine/progress.py](../src/engine/progress.py) — Atomic JSON & Markdown progress synchronization for quota-resilient recovery.
- Versioned `v2` pipeline configurations ([configs/language_detection_v2.json](../configs/language_detection_v2.json), [configs/code_switching_v2.json](../configs/code_switching_v2.json), [configs/normalization_v2.json](../configs/normalization_v2.json), [configs/pipeline_v2.json](../configs/pipeline_v2.json)) coexist cleanly with intact `v1` baselines via `MasriNLPPipeline.from_profile("legacy" | "improved")`.

## 3. Request Execution Flow

```mermaid
flowchart TD
    In["Input Text + Tasks + Profile"] --> Val["Validate str / non-empty / max_input_chars <= 2000"]
    Val --> Sem["Acquire Request Slot (max_concurrent_requests=4)"]
    Sem --> Det["Single-Pass LanguageDetector.detect (NFC offset map preserved)"]
    Det --> NeedPipe{"Need translit / sentiment / intent?"}
    NeedPipe -- No (detect / norm only) --> LightNorm["Optional deterministic normalize_display (0 neural weights loaded)"]
    NeedPipe -- Yes --> CheckFranco{"Has FRANCO span?"}
    CheckFranco -- No (Arabic / English / Structured) --> PipeSkip["Shared normalize_display; skip ByT5 (model_used=null)"]
    CheckFranco -- Yes --> ByT5["Lazy load & invoke ByT5 once under GPU guard + code-switching"]
    ByT5 --> Shared["Shared PipelineResult (normalized_text, spans, warnings)"]
    PipeSkip --> Shared
    Shared --> Sent{"Sentiment requested?"}
    Sent -- Yes --> SentRun["SentimentClassifier.predict(precomputed_pipeline=Shared) -> sentiment preprocessing"]
    Sent -- No --> SentSkip["status: skipped"]
    Shared --> Int{"Intent requested?"}
    Int -- Yes --> IntRun["IntentClassifier.predict(precomputed_pipeline=Shared) -> intent preprocessing + ScopeEvaluator"]
    Int -- No --> IntSkip["status: skipped"]
    LightNorm --> Merge["Assemble UnifiedAnalysisResult (v1.0.0) & release slot"]
    SentRun --> Merge
    SentSkip --> Merge
    IntRun --> Merge
    IntSkip --> Merge
```

## 4. Measured Invocation Efficiency, Resource Footprint & Concurrency

All measurements below were captured cleanly on the local machine (`RTX 3060 Laptop GPU` 6,143.5 MiB VRAM, Python 3.11.9, PyTorch 2.5.1+cu121, Transformers 4.57.1) in [results/engine/performance_and_concurrency_benchmark.json](../results/engine/performance_and_concurrency_benchmark.json):

### Naive Separate Calls vs. Unified Engine (12 Mixed Probes)

| Metric | Naive Separate Workflow | Unified `MasriEngine` | Change / Benefit |
| --- | ---: | ---: | --- |
| Total `ByT5` Invocations | `18` | `6` | **`-66.67%`** (zero duplicate calls; 0 on Arabic/English) |
| Total Wall Time (12 probes) | `2,505.77 ms` | `2,151.21 ms` | **`1.16x`** faster (`-354.56 ms`) |

### Cold-Start, Warm Latency, Memory Footprint & Concurrency

| Measurement | CUDA Engine | CPU Engine | Notes |
| --- | ---: | ---: | --- |
| `ByT5` loaded after first pure-Arabic request | **`false`** | — | Lazy loading verified on cold start |
| Cold first pure-Arabic request | `617.09 ms` | — | Loads AraBERT Sentiment & Intent only |
| Cold first Franco request | `1,015.93 ms` | `1,973.43 ms` | Triggers lazy `ByT5` load + generation |
| Warm overall mean / median / p95 (`24` CUDA / `12` CPU) | `182.66 / 91.63 / 444.74 ms` | `692.04 / 355.55 / 1,687.31 ms` | Mixed Arabic + Franco probes |
| Warm Arabic/English mean / median / p95 (skipping `ByT5`) | **`11.33`** / `11.13` / `12.27 ms` | **`50.83`** / `48.80` / `56.12 ms` | Sentiment + Intent only |
| Warm Franco mean / median / p95 (with `ByT5`) | `353.99 / 426.38 / 471.45 ms` | `1,333.24 / 1,537.18 / 1,687.31 ms` | Full 3-model execution |
| Steady / Peak Allocated VRAM | `2,189.09 / 2,199.15 MiB` | N/A | Peak reserved `2,360.0 MiB`; `1,917.0 MiB` VRAM free |
| Process RSS RAM (with all 3 models loaded) | `4,249.52 MiB` | `6,051.50 MiB` | Peak RSS `6,075.21 MiB` |
| 16 Concurrent Requests (`8` worker threads) | `2,257.67 ms` wall | — | `16` unique IDs, `peak_active_requests=4 <= 4`, `0` errors |
