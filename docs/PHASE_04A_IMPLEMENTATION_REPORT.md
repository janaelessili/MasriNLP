# MasriNLP — Phase 04A Implementation Report: Sentiment Analysis Dataset Engineering & Classical ML

**Status:** Completed  
**Workspace:** `F:\MNU\Lvl 400\NLP\MasriNLP`  
**Environment:** Python `3.11.9`, `scikit-learn==1.9.1`, `pandas==3.1.2`, `numpy==2.4.6`, `scipy==1.17.1`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `joblib==1.6.0`, `torch==2.5.1+cu121`, `transformers==4.57.1` (all caches & `.venv` constrained to `F:\`; `C:\` free space preserved at `3.62 GB`).

---

## 1. Delivered Components

| Component | Path | Purpose |
| --- | --- | --- |
| Configuration | [configs/sentiment.json](../configs/sentiment.json) | Canonical labels, raw-to-canonical mapping, seed `42`, paths |
| Raw Dataset + Provenance | `data/raw/sentiment/astd/` | Unmodified ASTD files pinned to commit `0eac69a5` (`GPL-2.0`) + [PROVENANCE.json](../data/raw/sentiment/astd/PROVENANCE.json) |
| Sentiment Preprocessing | [src/sentiment/preprocessing.py](../src/sentiment/preprocessing.py) | Strict 4-class mapper, sentiment normalizer, multi-key dedup builders, diagnostics |
| Dataset & Split Pipeline | [scripts/prepare_astd_sentiment.py](../scripts/prepare_astd_sentiment.py) | Deduplication (`9,973` kept, `33` removed), connected-group leakage-free `80/10/10` splits |
| EDA Script & Visuals | [scripts/eda_astd_sentiment.py](../scripts/eda_astd_sentiment.py), `reports/sentiment/*.png` | Class balance, split verification, length/discourse stats, OOV analysis (`train/val` only) |
| Model Training Pipeline | [scripts/train_sentiment_models.py](../scripts/train_sentiment_models.py) | `StratifiedGroupKFold` (`73` configs) + validation comparison + artifact persistence |
| Trained Model Artifacts | `models/sentiment/{naive_bayes,logistic_regression,linear_svm,selected}/` | `pipeline.joblib`, `model_config.json`, `label_mapping.json`, `metrics.json`, `training_manifest.json` |
| Unified Classifier API | [src/sentiment/sentiment_classifier.py](../src/sentiment/sentiment_classifier.py) | `SentimentClassifier`, `SentimentResult`, lazy Phase 03 pipeline integration |
| Interactive CLI | [scripts/demo_sentiment.py](../scripts/demo_sentiment.py) | Interactive REPL, `--text`, `--json` schema inspection |
| Authored Dev Benchmark | [phase04a_sentiment_dev_benchmark.json](../data/custom/phase04a_sentiment_dev_benchmark.json) | 96 manually authored examples (`24` per class, `16` AR–FR parallel pairs), SHA-256 frozen |
| Benchmark Evaluator | [scripts/evaluate_franco_sentiment.py](../scripts/evaluate_franco_sentiment.py) | Evaluates Arabic, Franco, Arabic-English, Franco-English & parallel consistency |
| Automated Tests | [tests/test_phase04a_sentiment.py](../tests/test_phase04a_sentiment.py) | 6 Phase 04A unit & integration tests alongside 26 regression tests (`32 / 32` passing) |
| Reports | `docs/SENTIMENT_*.md` | Dataset/EDA, Model Comparison, Failure Analysis, and Phase 04A Implementation Report |

---

## 2. Real-Model & Scientific Integrity Summary

- **Dataset Attribution & Integrity:** Original ASTD (`Nabil et al., EMNLP 2015`, DOI `10.18653/v1/D15-1299`, GPL-2.0) was acquired directly from GitHub (`mahmoudnabil/ASTD`). Raw `NEUTRAL` (Subjective Mixed) maps cleanly to `MIXED` (`832` raw / `829` cleaned) and is never collapsed into `OBJECTIVE`.
- **Leakage Elimination:** Removed `33` duplicate/conflicting rows and grouped near-duplicates before `StratifiedGroupKFold` splitting (`7,979` train / `997` validation / `997` test), reducing all cross-split overlaps (`group_id`, exact, basic/aggressive norm, content key, 8-word shingles) to **`0`**.
- **Test Split Locked:** `data/splits/sentiment/test.csv` (`997` samples) was excluded from EDA vocabulary analysis, CV tuning, validation selection, and CLI/benchmark runs (`test_split_accessed: false`).
- **Transparent Scores (`score_type`):** `SentimentClassifier` inspects whether the loaded scikit-learn pipeline exposes `predict_proba` (Logistic Regression, Multinomial NB) or `decision_function` (Linear SVM) and reports `score_type` explicitly without fabricating calibrated probabilities from raw SVM margins.
- **Lazy ByT5 Execution:** Arabic-only and English-only inputs bypass Franco transliteration (`1.60 ms` mean for pure Arabic), whereas Franco and mixed Franco-English inputs invoke the locally trained `MasriNLPPipeline` + `models/byt5_short_expanded_v1/`.
- **Security Guard:** `SentimentClassifier` enforces path containment under `models/sentiment/` unless `allow_untrusted_model_dir=True` is explicitly supplied in controlled tests.

---

## 3. Verified Metrics & Verification Snapshot

- **Selected Model (chosen strictly on ASTD CV & validation):** `Logistic Regression` (`lr_char_C1.0_cwbalanced`):
  - **ASTD 5-fold Group CV (`n=7,979`):** Macro F1 **`0.4552 ± 0.0095`**, Balanced Accuracy **`0.4868`**
  - **ASTD Validation (`n=997`):** Accuracy **`59.78%`**, Balanced Accuracy **`46.96%`**, Macro F1 **`0.4378`**, Weighted F1 **`0.6229`** (`POSITIVE=0.3383`, `NEGATIVE=0.3978`, `MIXED=0.2559`, `OBJECTIVE=0.7590`), single-item latency **`0.596 ms`**.
- **Majority Baseline (ASTD Validation `n=997`):** Accuracy `66.90%`, Balanced Accuracy `25.00%`, Macro F1 `0.2004`.
- **Authored Dev Benchmark (`n=96`, non-test diagnostic):** Accuracy **`47.92%`**, Macro F1 **`0.4511`**, Arabic–Franco parallel pair agreement **`93.75%` (`15 / 16`)**.
- **Automated Test Suite (`pytest -v tests`):** **`32 / 32` passed** in `29.34s` (`10` Phase 02 + `16` Phase 03 + `6` Phase 04A tests).
- **CLI (`scripts/demo_sentiment.py --json`):** Verified on Egyptian Arabic (`POSITIVE`, `MIXED`), Franco (`OBJECTIVE`), Arabic-English code-switched (`MIXED`), and English-only inputs (triggering explicit out-of-domain warning, `is_simulation: false`).

---

## 4. Next Recommended Phase

Both ASTD validation (`0.4378` Macro F1 ceiling across NB, LR, and Linear SVM; `0.2559` `MIXED` F1) and dev benchmark failures on litotes (`0/3`), sarcasm (`0/2`), and contrast clauses (`20.8%`) demonstrate that **Transformer fine-tuning (Phase 04B — MARBERTv2 / AraBERT)** on the existing `train.csv` / `validation.csv` splits is strongly justified, while retaining `lr_char_C1.0_cwbalanced` as the fast CPU classical baseline.
