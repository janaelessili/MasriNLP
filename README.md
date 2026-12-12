# MasriNLP — Egyptian Arabic & Franco Language Understanding System

**MasriNLP** (*"Understanding Egyptian Arabic, Beyond Words"*) is an academic NLP engineering and full-stack software platform for **Egyptian Arabic**, **Franco-Arabic (Arabizi)**, and **Arabic–English code-switched text**. Every pipeline stage executes deterministically and locally using genuine trained neural and classical ML models — **zero external LLM API calls or simulated predictions**.

> **Release Status:** Audited across Phases `01–10` and `10B`, verified over **`5,771` locked independent test samples** (`84/84` frozen artifact checksums intact), **`65/65` Python tests**, **`16/16` Vitest unit tests**, **`70/70` live HTTP E2E assertions**, and **`40/40` headless Edge CDP viewport checks**.
>
> **Important — Models Not Bundled in Git:** This repository contains source code, configurations, evaluation JSONs/charts, notebooks, and documentation only. **Trained model weights (`models/*`) and datasets (`data/*`) are excluded via `.gitignore` and must be acquired separately before local inference runs on another machine.** See [Model Artifact Requirements](#model-artifact-requirements) and [INSTALLATION_GUIDE.md](docs/INSTALLATION_GUIDE.md).

---

## Problem Statement & Proposed Solution

Processing everyday digital Egyptian Arabic poses four compounding challenges that break standard Arabic NLP tools:
1. **Unstandardized Franco-Arabic (Arabizi) Orthography:** Users alternate freely between Latin letters, Arabizi digits (`2, 3, 5, 6, 7, 8, 9`), and elongated words (`anaaaa`, `3ayzaaa`, `msh`/`mesh`).
2. **Inline Tri-Lingual Code-Switching:** Real messages embed technical English nouns (`meeting`, `invoice`, `alarm`), URLs, emails, numbers, and emojis inside Arabic proclitic wrappers (`el alarm`, `fel app`, `3al email`). Naive byte/seq2seq transliteration corrupts English terms or strips emojis.
3. **Class Imbalance & Mixed Opinion Polarity:** Egyptian social text frequently mixes positive and negative clauses (`MIXED`), while existing benchmarks (`ASTD`) heavily skew `OBJECTIVE` (`66.9%`) and suffer noisy labels.
4. **Unsafe Closed-Set Intent Classification:** Assistant models fine-tuned on `MASSIVE` force out-of-domain queries (banking, medical advice) or negated statements into irrelevant assistant actions with misleading softmax confidence.

**MasriNLP solves these cleanly in a single-pass engine (`MasriEngine v1.0.0`):**
- **Token-Span Language Detection & Proclitic-Aware Code-Switching (`v2`):** Separates `FRANCO`, `ENGLISH`, `ARABIC_SCRIPT`, `AMBIGUOUS`, and structured entities (`URL`/`EMAIL`/`NUMBER`/`EMOJI`) with exact UTF-8/NFC character offsets, routing **only Franco chunks (`<= 180` chars)** through fine-tuned **`ByT5-small`** while wrapping protected English terms with Egyptian proclitics (`el` -> `الـ`, `fel` -> `في الـ`).
- **Two-Mode Egyptian Normalization:** Applies conservative display normalization (`انا -> أنا`, `عايزه -> عايزة`, `دلوقتى -> دلوقتي`) preserving dialect, negation, and contrast cues for downstream classifiers while separating aggressive search normalization.
- **Weighted Transformer Sentiment & Uncertainty Gating:** Pairs weighted **`AraBERTv02-Twitter`** (`sqrt_inverse_freq`, preserving `MIXED` distinct from `OBJECTIVE`) with validation-derived uncertainty gating (`p_max >= 0.50`, `margin >= 0.12`).
- **60-Class Intent + Decoupled Non-Executing Scope Safety:** Pairs fine-tuned **`AraBERTv02-Twitter` Intent** (`60` intents / `18` domains) with an explicit `ScopeEvaluator` separating predicted label from actionability/OOD/multi-intent warnings — MasriNLP never executes external device actions.

---

## Main Application Features

- **Unified NLP Workspace (`/workspace`):** Multiline RTL/LTR auto-direction editor, task/device/backend selectors, prominent normalized output, language span summary, calibrated sentiment bars + uncertainty advisories, scope-elevated intent cards, and collapsible JSON/telemetry inspector.
- **Standalone Interactive Views (`8` Total Pages):** Overview Dashboard (`/`), Unified Workspace (`/workspace`), Unidirectional Franco Converter (`/franco`), Language & Normalization Lab (`/text-processing`), Sentiment Analysis + Compare Mode (`/sentiment`), Intent Recognition + 60-Intent Taxonomy Catalog (`/intent`), Model Laboratory (`/laboratory`), and System Settings (`/settings`).
- **Bilingual & Theme Accessible UI:** Full **English (LTR)** and **Arabic (RTL)** localization, **Light** and **Dark** themes, responsive mobile/tablet/desktop layout (`0` horizontal overflow verified `360px–1440px`), and `spellCheck={false}` for Franco inputs.
- **Single-Worker FastAPI REST API (`v1.0.0`):** `11` `/api/v1` endpoints, lazy weight initialization (`0` VRAM on `/health` startup), bounded `4+4` concurrency (`HTTP 503` overload guard), zero-PII JSONL request metadata logging, and live Swagger docs (`/docs`).
- **Terminal Demos:** Interactive CLI workflows across `scripts/demo_engine.py`, `demo_masrinlp.py`, `demo_sentiment.py`, and `demo_intent.py`.

---

## System Architecture

```mermaid
flowchart LR
    UI["React 18 + Vite UI (:5173, 8 Views, EN/RTL-AR, Light/Dark)"] -->|REST JSON over localhost| API["FastAPI Backend (:8000 /api/v1)"]
    API -->|Bounded Thread Pool Max 4+4| ENG["MasriEngine Orchestrator (src/engine)"]
    ENG --> REG["ModelRegistry Lazy Singleton Cache"]
    ENG --> RM["ResourceManager (CUDA / CPU Guard)"]
    ENG --> PIPE["MasriNLPPipeline v2 (Detect -> CS -> Translit -> Norm)"]
    ENG --> SENT["SentimentClassifier (AraBERT / LogReg)"]
    ENG --> INT["IntentClassifier + ScopeEvaluator (AraBERT / LogReg)"]
    REG -.->|local_files_only=True| BYT5["models/byt5_short_expanded_v1"]
    REG -.->|local_files_only=True| SAR["models/sentiment/arabert_twitter"]
    REG -.->|local_files_only=True| IAR["models/intent/arabert_intent"]
```

All **7 architecture diagrams** (System, Pipeline, Franco Transliteration, Sentiment, Intent & Scope, Frontend–Backend Sequence, GPU Lifecycle) are documented in [docs/PROJECT_ARCHITECTURE.md](docs/PROJECT_ARCHITECTURE.md).

---

## NLP Processing Pipeline

```mermaid
flowchart TD
    IN["Input Text (<= 2,000 Chars)"] --> VAL["Validation & NFC Code-Point Offset Map"]
    VAL --> DET["LanguageDetector v2 (Token & Script Categories)"]
    DET --> CHECK{"Franco Spans Present?"}
    CHECK -- Yes --> CS["CodeSwitchingHandler v2 + Proclitic Wrapper"]
    CHECK -- No --> SKIP["Skip ByT5 (Save ~165 ms CUDA Latency)"]
    CS --> BY["Chunked ByT5-small Expanded (<= 180 Chars/Chunk)"]
    BY --> NORM["EgyptianArabicNormalizer (Conservative Display Mode)"]
    SKIP --> NORM
    NORM --> DOWN["Downstream Sentiment & Intent + ScopeEvaluator"]
    DOWN --> RESP["Versioned MasriEngine JSON Response"]
```

---

## Application Screenshots *(Verified Browser Capture)*

| Overview Dashboard (EN Light `1440px`) | Unified Workspace (Franco Positive `EN Light`) |
| :---: | :---: |
| ![Overview EN Light](reports/frontend/screenshots/01_overview_en_light_1440.png) | ![Workspace Franco EN Light](reports/frontend/screenshots/03_workspace_franco_result_en_light_1440.png) |

| Unified Workspace (Arabic RTL Dark `OOS Elevation`) | Model Laboratory (`Phase 09` Dark `1440px`) |
| :---: | :---: |
| ![Workspace Arabic RTL Dark](reports/frontend/screenshots/05_workspace_oos_ar_dark_1440.png) | ![Model Laboratory Dark](reports/frontend/screenshots/10_laboratory_en_dark_1440.png) |

---

## Models & Methodologies

1. **Franco Transliteration:** Full FP32 fine-tuning of `google/byt5-small` (`299.6M` params, `6,206` optimizer updates) compared against Rule-Based baseline (`models/rule_based/`), character BiLSTM+Attention trained from scratch (`models/seq2seq_lstm/`, `883,831` params), and `ByT5` Short Pilot (`models/byt5_short_pilot_v1/`). Inference uses greedy decoding (`num_beams=1`, `max_new_tokens=320`) inside chunked `Enhanced Pipeline v2`.
2. **4-Class Sentiment (`POSITIVE`, `NEGATIVE`, `MIXED`, `OBJECTIVE`):** Fine-tuned `aubmindlab/bert-base-arabertv02-twitter` with `sqrt_inverse_freq` weighted cross-entropy (`exp_b_weighted_ce`, Best Epoch `2`) vs. unweighted AraBERT (`exp_a_standard_ce`), TF-IDF Logistic Regression (`lr_char_C1.0_cwbalanced`), Linear SVM, Multinomial NB, and Majority baseline. Preserves `MIXED` (raw ASTD `NEUTRAL`) distinct from `OBJECTIVE`.
3. **60-Class Intent (`18` Domains):** Fine-tuned `aubmindlab/bert-base-arabertv02-twitter` (`arabert_intent_sqrt_inverse_freq`, Best Epoch `5`) vs. Logistic Regression (`lr_word_char_C3.0_balanced`), Linear SVM, Multinomial NB, and Majority baseline, coupled with rule-based `ScopeEvaluator`.

---

## Dataset Provenance

| Task | Source Dataset & Revision | Engineering & Splits | Verified Leakage Audit |
| --- | --- | --- | --- |
| **Transliteration** | `MBZUAI-Paris/Egyptian-SFT-Mixture` (`transliteration_efc`) | `36,148` raw -> `18,050` unique (`14,434` / `1,816` / `1,800`); short-text subset (`12,412` train / `1,692` val, `<= 20`w) | `0` leakage across `30` checks; `1,800` locked test rows are **paragraph-length (`44–118`w, `min=44`)** & `100%` `franco->arabic` oriented |
| **Sentiment** | `ASTD` (`mahmoudnabil/ASTD`, commit `0eac69a5`, EMNLP 2015) | `10,006` raw -> `9,973` cleaned (`7,979` train / `997` val / `997` locked test, seed `42`, `NEUTRAL->MIXED`) | `0` leakage across `14` exact/norm/group/8-shingle keys; `66.9%` `OBJECTIVE` imbalance |
| **Intent** | `AmazonScience/massive` (`ar-SA`, rev `ff6bd8e4` / `ed58ac42`) | `16,521` total (`11,165` train after `349` val-leak removals / `2,033` val / `2,974` test) | `284` official test rows match train/val norm keys -> **`2,690` strictly unseen rows** isolated & scored separately; `cooking_query` has `0` test rows |

Complete documentation: [docs/DATASET_DOCUMENTATION.md](docs/DATASET_DOCUMENTATION.md).

---

## Scientific Evaluation Tables *(Validation vs. Locked Independent Test Strictly Separated)*

### A. Franco Transliteration (`Validation n=1,692 <=20w` vs. `Locked Test n=1,800 Paragraphs`)
| System / Pipeline | Short Validation (`n=1,692`) | Locked Paragraph Test (`n=1,800`, `44–118`w) | Test WER ↓ | EOS ↑ |
| --- | --- | --- | ---: | ---: |
| Rule-Based Baseline | `35.86%` CER / `91.72%` WER | `36.46%` CER `[36.25, 36.68]` | `99.39%` | N/A |
| Seq2Seq BiLSTM + Attention | `92.27%` CER *(full val)* | `94.01%` CER `[89.41, 98.53]` | `125.44%` | `69.50%` |
| `ByT5-small` Pilot | `17.74%` CER / `49.42%` WER | `68.06%` CER `[67.63, 68.49]` | `82.55%` | `85.61%` |
| `ByT5-small` Expanded *(Single Pass, max=320)* | **`9.49%` CER** / **`37.13%` WER** | `56.14%` CER `[55.68, 56.57]` | `70.07%` | `39.22%` *(320B truncation)* |
| **Enhanced Pipeline v2 (`code_switched_raw_norm`)** | — | **`29.63%` CER** `[29.14, 30.17]` | **`52.19%`** | Chunked |
| **Enhanced Pipeline v2 (`normalized_text` Display)** | — | **`30.50%` CER** `[30.01, 31.02]` | `55.99%` | Chunked |

### B. ASTD 4-Class Sentiment (`Validation n=997` vs. `Locked Test n=997`)
| Classifier | Validation (`n=997`) Acc / MF1 | Test Acc (`95%` Wilson CI) | Test Bal Acc | Test Macro F1 | Test MIXED F1 | Test ECE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority Baseline | `66.90%` / `20.04%` | `66.90%` `[63.92, 69.75]` | `25.00%` | `20.04%` | `0.00%` | `0.3310` |
| Multinomial Naive Bayes | `58.58%` / `42.76%` | `59.28%` `[56.20, 62.29]` | `46.21%` | `43.55%` | `23.47%` | `0.2082` |
| Logistic Regression *(Sel. Classical)* | `59.78%` / `43.78%` | `59.68%` `[56.60, 62.68]` | `45.74%` | `43.47%` | `20.41%` | `0.1029` |
| Linear SVM | `67.20%` / `43.51%` | `68.30%` `[65.35, 71.12]` | `43.65%` | `45.42%` | `20.90%` | Margin |
| `AraBERTv02-Twitter` (`exp_a_standard_ce`) | `74.12%` / `59.41%` | `73.42%` `[70.59, 76.07]` | `59.94%` | `59.53%` | `40.00%` | `0.1321` |
| **`AraBERTv02-Twitter` (`exp_b_weighted_ce`, Sel.)** | **`73.72%` / `60.59%`** | **`72.12%`** `[69.25, 74.81]` | **`60.49%`** | **`58.51%`** | **`40.00%`** | **`0.0495`** |

- Selected `exp_b` beats Logistic Regression (`McNemar chi2 = 63.0375`, **`p = 2.0281e-15`**) and Linear SVM (`p = 1.1430e-02`). Under frozen uncertainty abstention (`p_max >= 0.50`, `margin >= 0.12`), accepted accuracy rises to **`76.10%`** across **`88.97%` coverage** (`27.71%` `MIXED` rejected). Validation-fit `T=1.063` lowers ECE to `0.0406`.

### C. MASSIVE `ar-SA` Intent (`Validation n=2,033` vs. `Locked Test n=2,974` / `Clean Unseen n=2,690`)
| Classifier | Val (`2,033`) Top-1 / MF1 | Test All (`2,974`) Top-1 / Top-3 | **Unseen Clean (`2,690`) Top-1** | Test MF1 (`59` / `60`) |
| --- | ---: | ---: | ---: | ---: |
| Majority Baseline | `—` | `7.03%` / `11.16%` | `7.51%` | `0.22%` / `0.22%` |
| Multinomial Naive Bayes | `—` | `77.14%` / `91.12%` | `76.17%` | `69.68%` / `68.52%` |
| Logistic Regression *(Sel. Classical)* | `78.65%` / `76.98%` | `78.04%` / `91.43%` | `77.03%` | `75.03%` / `73.78%` |
| Linear SVM | `—` | `79.15%` / `90.45%` | `78.22%` | `75.07%` / `73.82%` |
| **`AraBERTv02-Twitter` Intent (Selected)** | **`82.19%` / `76.87%`** | **`82.55%` / `94.05%`** | **`82.08%`** | **`77.34%` / `76.05%`** |

- `AraBERT` outperforms Logistic Regression on both all `2,974` rows (`McNemar p = 8.5987e-11`) and the `2,690` clean unseen subset (`McNemar chi2 = 47.9605`, **`p = 4.3489e-12`**). Confidence gate (`conf >= 0.40`, `margin >= 0.10`) reaches **`86.70%` accepted accuracy** across **`92.30%` coverage**; `ScopeEvaluator` had only **`1 / 2,974` (`0.03%`)** false OOD rejections on valid in-domain queries.

### D. Unified Engine Runtime (`NVIDIA RTX 3060 6 GiB` vs. CPU)
- **Warm CUDA Latency:** Arabic-only (skips `ByT5`): **`11.42 ms`** *(CPU `53.80 ms`)*; Franco CS default (`include_raw=false`): **`177.66 ms`** *(CPU `754.91 ms`)*.
- **Resource Usage:** Simultaneous 3-Transformer footprint **`2,232.92 MiB`** allocated VRAM / `5,356.71 MiB` RSS; `8` concurrent requests across `4` threads completed `100%` in `803.55 ms` wall time.

---

## Model Artifact Requirements

> **Trained model binaries are NOT tracked in Git.** Before inference or FastAPI launch can work on a fresh clone, place verified weights in the local directories below and check SHA-256 hashes per [docs/MODEL_ARTIFACT_MANIFEST.md](docs/MODEL_ARTIFACT_MANIFEST.md):
> - **Required Core Neural Models (`~2.29 GB`):** `models/byt5_short_expanded_v1/`, `models/sentiment/arabert_twitter/`, `models/intent/arabert_intent/`
> - **Optional Classical / Historical Models (`~1.51 GB`):** `models/sentiment/{logistic_regression,linear_svm,naive_bayes,majority_baseline}/`, `models/intent/{...}/`, `models/rule_based/`, `models/seq2seq_lstm/`, `models/byt5_short_pilot_v1/`, `models/pretrained/arabertv02_twitter/`

---

## Installation & Launch Instructions (Windows PowerShell)

All PowerShell paths below are quoted safely for directories containing spaces (e.g., `"F:\MNU\Lvl 400\NLP\MasriNLP"`):

```powershell
# 1. Clone source code (private repository)
git clone https://github.com/janaelessili/MasriNLP.git
cd MasriNLP

# 2. Setup Python 3.11.9 venv + caches kept cleanly inside project folder
py -3.11 -m venv .venv
. ".\scripts\activate_env.ps1"
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121  # or CPU: pip install torch==2.5.1
pip install -r requirements.txt

# 3. Install frontend dependencies
Set-Location ".\frontend"
$env:npm_config_cache = Join-Path (Split-Path -Parent (Get-Location)) ".cache\npm"
npm ci
Set-Location ".."

# 4. Place acquired trained weights under models/, then launch both servers:
powershell -ExecutionPolicy Bypass -File ".\scripts\start_masrinlp.ps1"
# From outside the project root when path contains spaces:
# powershell -ExecutionPolicy Bypass -File "F:\MNU\Lvl 400\NLP\MasriNLP\scripts\start_masrinlp.ps1"
# CPU-only mode:
# powershell -ExecutionPolicy Bypass -File ".\scripts\start_masrinlp.ps1" -Device cpu

# 5. Health check & clean shutdown:
powershell -ExecutionPolicy Bypass -File ".\scripts\check_backend.ps1"
powershell -ExecutionPolicy Bypass -File ".\scripts\stop_masrinlp.ps1"
```

Web UI: `http://localhost:5173` | Swagger API Docs: `http://127.0.0.1:8000/docs`. Detailed guide: [docs/INSTALLATION_GUIDE.md](docs/INSTALLATION_GUIDE.md).

---

## Known Limitations

1. **Short-Text vs. Paragraph `ByT5` Length Gap:** Trained on `<= 20`-word inputs (`max_new_tokens=320`); unchunked inference truncates paragraphs (`39.22%` EOS), requiring `Enhanced Pipeline v2` span chunking (`~1.26s/paragraph`).
2. **Un-digitized Franco & Rare Chunk Repetition:** Proper names (`Hossam`) and bare Franco terms lacking digits/dictionary hits are conservatively retained in Latin to safeguard `98.5%–100%` English preservation; occasional greedy vowel loops occur in long chunks.
3. **ASTD `MIXED` & Political Skew:** Test `MIXED F1` is `40.00%` (`27.71%` flagged uncertain) due to 2014–2015 political Twitter training data vs. modern product contrast/sarcasm.
4. **Saudi MSA Intent Shift & Heuristic Scope Rules:** `MASSIVE ar-SA` lacks native Egyptian dialect (`cooking_query` has `0` test rows), and regex rules in `ScopeEvaluator` missed unseen paraphrased banking (`ch_17`), medical (`ch_18`), and negated 2nd-person (`ch_15`) challenge prompts.
5. **Single-Worker GPU Execution:** Runs `--workers 1` with `4+4` concurrency limits to prevent 6 GiB VRAM exhaustion.

Full catalog: [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md).

---

## Academic References, Licensing & Attribution

### Licensing Boundaries
- **No Blanket Root License Auto-Applied:** Original application source code, scripts, frontend, and documentation are authored under `github.com/janaelessili/MasriNLP` without automatically applying a permissive license across third-party artifacts.
- **Third-Party Components Retain Original Licenses:**
  - `google/byt5-small`: **Apache-2.0**
  - `aubmindlab/bert-base-arabertv02-twitter`: **AraBERT Software License Agreement** (*Copyright 2020 American University of Beirut* — share-alike & notice preservation required; includes acknowledgments for **Farasa Segmenter**, **BERT**, and **PyArabic**). See `models/pretrained/arabertv02_twitter/LICENSE.arabert`.
  - `ASTD`: Code under **GPL-2.0**; raw tweet text excluded locally due to Twitter/X content restrictions.
  - `AmazonScience/massive` (`ar-SA`) & `MBZUAI-Paris/Egyptian-SFT-Mixture`: **CC BY 4.0** (retained locally outside Git).

### Academic Citations
- Xue et al. (2022), *ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models*, TACL.
- Antoun, Baly, & Hajj (2020), *AraBERT: Transformer-based Model for Arabic Language Understanding*, LREC.
- Nabil, Aly, & Atiya (2015), *ASTD: Arabic Sentiment Tweets Dataset*, EMNLP (`DOI: 10.18653/v1/D15-1299`).
- FitzGerald et al. (2022), *MASSIVE: A 1M-Example Multilingual NLU Dataset with 51 Typologically-Diverse Languages* (`arXiv:2204.08582`) & Bastianelli et al. (2020), *SLURP* (EMNLP).
- MBZUAI-IFM Paris Lab (2024), *Nile-Chat / Egyptian-SFT-Mixture*.

Full index of architecture, evaluation, dataset, reproducibility, demo, and audit docs under [docs/](docs/).
