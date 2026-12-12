# MasriNLP — Phase 04B Implementation Report: AraBERTv02-Twitter Sentiment Fine-Tuning

**Status:** Completed  
**Workspace:** `F:\MNU\Lvl 400\NLP\MasriNLP`  
**Environment:** Python `3.11.9`, `torch==2.5.1+cu121`, `transformers==4.57.1`, `RTX 3060 Laptop GPU` (`6,143.5 MiB`), `C:` free `~3.59 GB`, `F:` free `~449+ GB`.

---

## 1. Phase 04B Deliverables

| Deliverable | Path | Summary |
| --- | --- | --- |
| Configuration | [sentiment_transformer.json](../configs/sentiment_transformer.json) | Model revision, AraBERT preprocessing options, hyperparameters, selection thresholds |
| Base MLM Model (Separate) | `models/pretrained/arabertv02_twitter/` | Pinned `aubmindlab/bert-base-arabertv02-twitter` (`0decc2e7...`), SHA-256 verified + `LICENSE.arabert` |
| AraBERT Preprocessor | [arabert_preprocessing.py](../src/sentiment/arabert_preprocessing.py) | `normalize_for_arabert_twitter()`, `LABEL2ID`, `ID2LABEL` |
| Tokenization Analysis | [analyze_arabert_tokenization.py](../scripts/analyze_arabert_tokenization.py) | Measured ASTD train/val coverage, truncation, `[UNK]` reduction (`tokenization_analysis.json`, PNG) |
| GPU Feasibility Check | [gpu_feasibility_arabert.py](../scripts/gpu_feasibility_arabert.py) | Verified FP16 forward/backward finite grads and VRAM headroom on RTX 3060 (`gpu_feasibility_report.json`) |
| Resumable Trainer & CLI | [transformer_trainer.py](../src/sentiment/transformer_trainer.py), [train_arabert_sentiment.py](../scripts/train_arabert_sentiment.py) | Atomic checkpoints, disk/hash/config checks on resume, pilot + Exp A + Exp B + comparison charts |
| Exported Fine-Tuned Model | `models/sentiment/arabert_twitter/` | Exported Exp B (`exp_b_weighted_ce`) `safetensors`, tokenizer, label mapping, configs, provenance, validation metrics |
| Transformer Classifier | [transformer_classifier.py](../src/sentiment/transformer_classifier.py) | Local inference (`local_files_only=True`, `use_safetensors=True`), lazy ByT5, CPU VRAM fallback, `softmax_probability` |
| Unified Sentiment API | [sentiment_classifier.py](../src/sentiment/sentiment_classifier.py), [__init__.py](../src/sentiment/__init__.py) | Backward-compatible `SentimentClassifier` + explicit `classical`, `transformer`, and policy-driven `auto` modes |
| Extended CLI & Evaluator | [demo_sentiment.py](../scripts/demo_sentiment.py), [evaluate_transformer_sentiment.py](../scripts/evaluate_transformer_sentiment.py) | Multi-backend `--backend {auto,classical,transformer}` demo; 96-item dev benchmark & simultaneous VRAM probe |
| Phase 04B Tests | [test_phase04b_transformer_sentiment.py](../tests/test_phase04b_transformer_sentiment.py) | Unit, CPU/CUDA parity, fallback, policy, schema & integration tests (`37 / 37` total suite passing) |
| Reports & Visualizations | `docs/TRANSFORMER_SENTIMENT_*.md`, `reports/sentiment_transformer/*.png` | Training curves, confusion matrices, model comparison, failure analysis |

---

## 2. Selection Decision & Policy Outcome

Comparing against the Phase 04A classical baseline (`Logistic Regression`, `lr_char_C1.0_cwbalanced`, validation Macro F1 **`0.4378`**, `MIXED` F1 `0.2559`):
- **Selected Transformer Model (`exp_b_weighted_ce`, `sqrt_inverse_freq`, Epoch 2):**
  - **ASTD Validation (`n = 997`):** Accuracy **`73.72%`**, Balanced Accuracy **`61.94%`**, **Macro F1 `0.6059`** (`+0.1681` over classical LR; passes `>= 0.55` goal), **`MIXED` F1 `0.4581`** (`+0.2022` over LR; passes `> 0.35` goal).
  - **Frozen 96-Item Authored Dev Benchmark:** Accuracy **`76.04%`** (`+28.12 pts` over LR), Macro F1 **`0.7395`** (`+28.84 pts` over LR), `POSITIVE` recall `100%`, `OBJECTIVE` recall `100%`, `both_correct` parallel AR–FR pairs **`12 / 16` (`75%`)** with `93.75%` pair agreement.
  - **Simultaneous Inference Footprint:** Both `ByT5-small` (`1,148 MiB`) and `AraBERTv02-Twitter` fit simultaneously on RTX 3060 (`1,683.59 MiB` peak allocated, `2,467 MiB` free), with automatic CPU fallback warning if VRAM drops below `700 MiB`.

**Decision:** `resolve_auto_sentiment_policy()` selects **`models/sentiment/arabert_twitter/`** (`exp_b_weighted_ce`) when callers opt into `backend="auto"` (`create_sentiment_classifier` and `scripts/demo_sentiment.py`), while retaining **`models/sentiment/selected/`** (`lr_char_C1.0_cwbalanced`) explicitly as the `0.60 ms` lightweight classical alternative and backward-compatible default when `SentimentClassifier()` is instantiated with no `backend` parameter.

---

## 3. Audit of Phase 04A Test Assertion Edits (Section 12 Compliance)

An audit of the three Phase 04A assertion adjustments in [test_phase04a_sentiment.py](../tests/test_phase04a_sentiment.py) confirmed every change enforced the intended Phase 04A specification rather than masking implementation bugs:
1. `test_normalization_and_dedup_keys_preserve_signals`: Checked `normalize_for_sentiment()`'s intentional preservation of light Egyptian orthography (`أوي`), separation of `aggressive_norm_key` (retains punctuation) vs. `content_key` (strips punctuation), and exact diagnostic keys returned by `extract_text_diagnostics()` (`hashtag_count`, `emoji_count`, `has_arabic`, `has_latin`).
2. `test_splits_exist_have_all_four_classes_and_zero_leakage`: Corrected the column lookup from `"sentiment"` to the exported schema column `"canonical_label"` matching `train.csv` / `validation.csv` / `test.csv`.
3. `test_saved_model_artifacts_and_roundtrip_consistency`: Corrected the JSON key lookup in `selected/model_config.json` from `"selected_source_model"` to `"model_key"`.

All 32 previously passing tests (`10` ByT5 + `16` Phase 03 + `6` Phase 04A) plus `5` new Phase 04B test functions (**`37 / 37` total**) pass in `37.02s`.

---

## 4. Scientific Integrity & Locked Constraints

- ASTD `test.csv` (`997` rows) and the transliteration test split (`1,800` rows) remained completely untouched and unaccessed throughout Phase 04B (`test_split_accessed: false`).
- Existing ByT5 weights, classical models, splits, and Phase 04A benchmark examples remained unmodified.
- Transformer outputs explicitly label `score_type="softmax_probability"` cleanly distinct from `"predict_proba"` / `"decision_function"`.
- Intent classification, FastAPI backend, web frontend, and remote git push have not been started.
