# MasriNLP — Development Roadmap

This roadmap sequences remaining work after **Phase 0 (Local Audit & Workspace Preparation)** so that training continuity, scientific integrity, and local hardware limits are respected.

---

## Phase 0 — Hardware Audit & Workspace Initialization *(Completed)*

- Verified workspace root at `F:\MNU\Lvl 400\NLP\MasriNLP`.
- Audited local hardware (`i7-12650H`, `15.73 GB` RAM / `5.71 GB` free, `RTX 3060 Laptop GPU` `6,144 MiB` VRAM, driver `537.70` / max CUDA `12.2`, `464.83 GB` free on `F:\`, `8.57 GB` free on `C:\`).
- Confirmed local Python environments (`3.14.5` with `torch 2.13.0+cpu`, `3.11.9` clean) cannot currently execute CUDA training and that 6 GB VRAM is insufficient for full FP32 `ByT5-small` + AdamW resumption.
- Created project directory hierarchy, `.gitignore`, `README.md`, and handoff documentation.

---

## Phase 1 — Artifact Transfer & Verification *(Completed)*

1. **Completed:** Colab notebooks `01`–`10A` placed under `notebooks/colab/`; Kaggle completion notebook (`10B`) preserved under `notebooks/kaggle/`.
2. **Completed:** `MasriNLP_Final_Model.zip` verified and extracted into `models/byt5_short_expanded_v1/` and `results/byt5_short_expanded_v1/`, and full validation metrics independently verified.
3. **Completed:** Transferred `data/splits/` (`train.csv`, `validation.csv`, `test.csv`), `models/rule_based/config.json`, `models/seq2seq_lstm/{config.json,best.pt,latest.pt}`, and `models/byt5_short_pilot_v1/`, and verified `train.csv` & `validation.csv` hashes match `seq2seq_lstm/config.json` SHA-256 identically.

---

## Phase 2 — Complete ByT5 Expanded Training on Cloud GPU *(Completed)*

1. **Completed:** Resumed `5,632 -> 6,206` updates on Kaggle Tesla T4 (`notebooks/kaggle/masrinlp-10b-kaggle-resume-extracted.ipynb`) with unchanged hyperparameters/architecture.
2. **Completed:** Exported inference weights (`models/byt5_short_expanded_v1/`) and validated on `1,692` short-text validation samples (`CER 9.49%`, `WER 37.13%`, `EM 9.81%`, `EOS 99.94%`).
3. **Completed in Phase 09:** Executed one-time final evaluation across all compatible transliteration systems on `data/splits/test.csv` (`1,800` paragraph-length test rows, `CER 30.50%` chunked `Enhanced Pipeline v2` vs `56.14%` single-pass `ByT5` truncation).

---

## Phase 3 — Local Python Environment & ByT5 Inference Integration *(Completed)*

1. **Completed:** Created isolated Python `3.11.9` virtual environment at `F:\MNU\Lvl 400\NLP\MasriNLP\.venv` with `HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, and `TEMP`/`TMP` redirected to `F:\` (`scripts/activate_env.ps1` + `.venv\pip.ini`).
2. **Completed:** Installed CUDA-compatible `torch==2.5.1+cu121` and `transformers==4.57.1` (`safetensors==0.8.0`, `rapidfuzz==3.14.7`, `pytest==9.2.0`).
3. **Completed:** Implemented `src/transliteration/byt5_inferencer.py` + `configs/byt5_inference.json`, executed CPU and CUDA smoke benchmarks across 10 Franco-Arabic prompts (`results/byt5_short_expanded_v1/local_smoke_test_report.json`), and passed `10/10` tests in `tests/test_byt5_inference.py`.

---

## Phase 4 — Multi-Task Egyptian Arabic NLP Modules (`src/`) *(Language Pipeline, Sentiment & Intent Complete)*

Build modular, testable packages with zero external LLM API calls:

1. **Completed — `src/normalization/`**: Three isolated normalization modes (conservative display preserving dialect/negation/connectors, aggressive search comparison, and conservative Franco input normalization).
2. **Completed — `src/language_detection/` & `src/code_switching/`**: Deterministic token/sentence script & language detection (with ambiguity uncertainty and dialect-vs-script separation) and span-based code-switching router with proclitic handling.
3. **Completed — `src/transliteration/` & `src/pipeline/`**: Production inference wrapper for `models/byt5_short_expanded_v1/`, end-to-end `MasriNLPPipeline` orchestrator, interactive CLI (`scripts/demo_masrinlp.py`), and 92-example dev benchmark (`results/phase03_pipeline_benchmark.json`).
4. **Completed (Phase 04A Classical ML) — `src/sentiment/`**: Acquired original ASTD (`10,006` raw -> `9,973` cleaned, zero-leakage `7,979 / 997 / 997` splits with `test.csv` locked and `NEUTRAL -> MIXED` preserved), generated EDA reports, trained/compared Majority, Naive Bayes, Logistic Regression (`lr_char_C1.0_cwbalanced`, validation Macro F1 `0.4378`, `0.596 ms`), and Linear SVM models, and built `SentimentClassifier`.
5. **Completed (Phase 04B Transformer Fine-Tuning) — `src/sentiment/`**: Acquired pinned `aubmindlab/bert-base-arabertv02-twitter` (`safetensors`), verified RTX 3060 FP16 feasibility, implemented atomic resumable training, compared unweighted CE (`0.5941` val Macro F1) vs. moderated `sqrt_inverse_freq` weighted CE (`0.6059` val Macro F1, `0.4581` `MIXED` F1), exported [models/sentiment/arabert_twitter/](../models/sentiment/arabert_twitter/), integrated policy-driven `auto`/`transformer`/`classical` selection with explicit fallback warnings, verified `1,683.59 MiB` simultaneous ByT5+AraBERT VRAM usage and `76.04%` (`0.7395` Macro F1) on the frozen 96-item dev benchmark, and passed all `37/37` tests.
6. **Completed (Phase 05 Multi-Class Intent) — `src/intent/`**: Acquired pinned `AmazonScience/massive` `ar-SA` (`16,521` raw -> `11,165` train after `349` val-leakage removals / `2,033` val / `2,974` locked test; `60` intents / `18` scenarios), preserved bilingual English & Arabic labels + separate `PREDICTION_STATUSES`, trained Classical baselines (`lr_word_char_C3.0_balanced` `78.65%` Acc / `0.7698` Macro F1) and `AraBERTv02-Twitter` (`arabert_intent_sqrt_inverse_freq`, **`82.19%` Val Acc / `93.41%` Top-3 / `0.7687` Macro F1**), verified simultaneous 3-model CUDA VRAM (`2,200.84 MiB` peak allocated), evaluated the frozen `136`-example Egyptian/Franco dev benchmark (`86.67%` Arabic / `70.83%` Franco Acc), implemented [demo_intent.py](../scripts/demo_intent.py), and passed **`44/44`** tests.
7. **Completed (Phase 06 Unified Engine & Reliability) — `src/engine/`**: Audited preprocessing consistency (`0` URL-masking diffs) & auto-selection policy trade-offs; implemented versioned `v2` configs (proclitic connectors `el/wel/fel/lel/bel/3al/mel`, digraph context, English plurals, NFC offset mapping `28 -> 0` errors) improving Phase 03 token detection (`97.22% -> 99.81%`), Phase 05 `franco_english` intent (`22.22% -> 38.89%`), and Phase 05 special false-acceptance (`72.92% -> 0.00%` via decoupled `ScopeEvaluator`); built thread-safe single-pass `MasriEngine` (`schema_version="1.0.0"`, `-66.67%` `ByT5` invocations, `11.33 ms` Arabic / `182.66 ms` overall CUDA latency, `16` concurrent requests across `8` threads cleanly) + [demo_engine.py](../scripts/demo_engine.py); froze disjoint `64`-item fresh eval set (`100%` CPU/CUDA agreement); and passed all **`51/51`** automated tests cleanly (`baselines/locked test splits untouched`). Optional future Egyptian dialect + OOD supervision phase recommended prior to open-world launch.

---

## Phase 5 — FastAPI Backend & Automated Testing *(Completed)*

1. **Completed (`backend/` & `scripts/`):** Implemented single-worker localhost FastAPI backend (`fastapi==0.167.0`, `uvicorn==0.56.0`, `pydantic==2.14.4`, `pydantic-settings==2.16.4`, `httpx==0.29.0`) exposing 11 `/api/v1` endpoints over shared singleton `MasriEngine`, true `unloaded_lazy` startup, bounded `4+4` overload protection (`503`), sanitized JSON errors, explicit CORS (`localhost:5173` / `127.0.0.1:5173`), zero-PII logging (`logs/backend_requests.jsonl`), PowerShell `start`/`check`/`stop` scripts, exported [openapi_v1.json](../docs/openapi_v1.json) + TypeScript contract ([FRONTEND_INTEGRATION_CONTRACT.md](../docs/FRONTEND_INTEGRATION_CONTRACT.md)), warm CUDA latency **`28.13 ms`** (Arabic/English) / `355.44 ms` (Franco) in `2,190.31 MiB` allocated VRAM (`load_count = 1`).
2. **Completed (`tests/`):** Added `tests/test_phase07_backend.py` and verified all **`56 / 56`** automated tests passing (`19/19` baseline model & locked-split SHA-256 hashes intact).

---

## Phase 6 — Interactive Web Frontend & Phase 08B Reliability Refinement (`frontend/`) *(Complete & Browser CDP Verified)*

1. **Completed:** Scaffolded React `18.3.1` + TypeScript `5.7.2` + Vite `5.4.21` + Tailwind CSS `3.4.17` + Recharts `2.15.1` + Lucide `0.468.0` (`378` npm packages on `F:\`, caches redirected off `C:\`).
2. **Completed:** Built and refined all 8 routes (`Overview`, 7-tier `NLP Workspace`, `Franco Converter`, `Text Processing` with isolated hooks, `Sentiment Analysis` with uncertainty banners & Compare Mode, `Intent Recognition` with OOS/non-actionable primary hierarchy + 60-intent catalog, `Model Laboratory` separating `n=1,692` vs `n=1,816` with theme-aware charts, `System Settings`), complete EN (LTR) / AR (RTL) i18n, Light/Dark/System themes, `spellCheck={false}`, code-point-safe `utils/unicode.ts` span highlighting, and one-command full-stack launch scripts (`scripts/start_masrinlp.ps1`, `scripts/stop_masrinlp.ps1`).
3. **Completed (Phase 08B NLP Reliability):** Implemented validation-derived sentiment uncertainty flagging (`min_max_prob=0.50`, `min_margin=0.12`), fixed the `-eer` Arabizi lemma trap in `LanguageDetector._match_english_lemma`, eliminated redundant second `ByT5` passes on code-switched text (`include_raw_transliteration=false` default, saving `58.5%`–`70.4%` HTTP latency), and analyzed `n=40` cross-script intent error propagation without retraining or locked-test access.
4. **Completed:** Passed `tsc --noEmit`, `eslint`, `vitest run` (`16/16`), `vite build`, headless Microsoft Edge CDP browser verification (`40/40` viewport checks across 8 routes × 5 viewports, `13/13` visual PNG screenshots, simulated offline recovery, `0` console/runtime errors), live full-stack HTTP E2E (`70/70` assertions on live `:8000` + `:5173`), full Python suite (`59/59` with freed VRAM), and `19/19` baseline SHA-256 hash verification.

---

## Phase 7 — Final Independent Evaluation & Scientific Validation (Phase 09) *(Completed)*

1. **Completed:** Froze pre-evaluation protocol and `84`-file SHA-256 manifest, audited provenance across `5,771` locked test rows, evaluated all compatible baselines and frozen models across Transliteration (`1,800`), ASTD Sentiment (`997`), MASSIVE Intent (`2,974` official / `2,690` unseen clean), `24`-item supplementary challenge, and CUDA/CPU runtime (`results/final_evaluation/`, `docs/FINAL_*.md`), published findings inside Model Laboratory (`frontend/`), and re-verified `tsc`/`eslint`, `16/16` Vitest, `vite build`, `59/59` Python tests, `70/70` HTTP E2E assertions, `40/40` headless Edge CDP checks, and `84/84` unchanged hashes.
2. **Remaining Optional Release Housekeeping (Future Phase 10+):** Curate native Egyptian multi-intent / OOD supervision and review `.gitignore` + license compliance prior to any future remote Git publication.
