# MasriNLP — Phase 05 Implementation Report: Intent Classification

**Status:** Complete (`44 / 44` `pytest` tests passing; `test` splits locked and untouched)  
**Workspace:** `F:\MNU\Lvl 400\NLP\MasriNLP`  
**Environment:** Python `3.11.9`, `torch==2.5.1+cu121`, `transformers==4.57.1`, `pyarrow==26.0.1`, `RTX 3060 Laptop GPU` (`6,143.5 MiB` VRAM). All caches and artifacts constrained to `F:\`.

---

## 1. Delivered Architecture & Artifacts

| Deliverable | Path | Purpose |
|---|---|---|
| Configuration | [configs/intent.json](../configs/intent.json) | MASSIVE revision/split metadata, `max_length=96`, training params, uncalibrated confidence/margin policy, `execute_external_actions=false` |
| Official Taxonomy | [taxonomy.py](../src/intent/taxonomy.py) | Official 60 MASSIVE intents (`0..59`) & 18 scenarios (`0..17`), bilingual English & Arabic labels, and separate `PREDICTION_STATUSES` |
| Intent Normalization | [preprocessing.py](../src/intent/preprocessing.py) | Negation/number/question-preserving classical & AraBERT normalization + URL preservation + multi-key leakage audit helpers |
| Recovery Progress Tracker | [progress.py](../src/intent/progress.py), [PHASE_05_PROGRESS.md](PHASE_05_PROGRESS.md) | Atomic JSON (`phase05_progress.json`) and Markdown checkpoint recovery state tracking |
| Dataset & EDA Scripts | [acquire_massive_intent.py](../scripts/acquire_massive_intent.py), [prepare_massive_intent.py](../scripts/prepare_massive_intent.py), [eda_massive_intent.py](../scripts/eda_massive_intent.py) | Pinned `AmazonScience/massive` `ar-SA` acquisition (`CC BY 4.0`), `349`-row val-leakage removal, zero-`[UNK]` tokenization audit, 4 EDA charts |
| Classical Models | [train_intent_classical.py](../scripts/train_intent_classical.py), `models/intent/{majority_baseline,naive_bayes,logistic_regression,linear_svm,selected_classical}/` | 3-fold `StratifiedGroupKFold` CV (`23` configs + dummy), `selected_classical` = `lr_word_char_C3.0_balanced` (`78.65%` Acc, `0.7698` Macro F1) |
| Resumable GPU Trainer | [transformer_trainer.py](../src/intent/transformer_trainer.py), [gpu_feasibility_intent.py](../scripts/gpu_feasibility_intent.py), [train_arabert_intent.py](../scripts/train_arabert_intent.py) | Fresh 60-class head on pinned AraBERTv02-Twitter, intra-epoch & epoch atomic checkpoints (`checkpoints/intent/`), pilot (`none` vs `sqrt_inverse_freq`) + 5-epoch training |
| Exported Transformer Weights | `models/intent/arabert_intent/` | Best Epoch 5 `model.safetensors` (`515.92 MB`), tokenizer, `label_mapping.json`, `provenance.json` (`initialized_from_sentiment_head: false`), `validation_metrics.json` |
| Inference & Selector API | [transformer_classifier.py](../src/intent/transformer_classifier.py), [intent_classifier.py](../src/intent/intent_classifier.py), [__init__.py](../src/intent/__init__.py) | `IntentClassifier` & `TransformerIntentClassifier` supporting `auto\|transformer\|classical`, lazy ByT5, CPU VRAM fallback warning, top-3 bilingual output, honest uncertainty statuses |
| Dev Benchmark & Evaluator | [phase05_intent_dev_benchmark.json](../data/custom/phase05_intent_dev_benchmark.json), [evaluate_intent_benchmark.py](../scripts/evaluate_intent_benchmark.py) | Frozen `136`-example Egyptian/Franco/CS/Negation/Ambiguous/Multi-Intent/OOD suite (`SHA-256 14466cac...`), validation confidence sweep & 3-model resource benchmark |
| Interactive CLI & Tests | [demo_intent.py](../scripts/demo_intent.py), [test_phase05_intent.py](../tests/test_phase05_intent.py) | Interactive & `--json` CLI demo; `7` new intent unit/integration/CUDA/checkpoint-recovery tests (`44 / 44` full suite passing) |
| Reports & Visualizations | `docs/INTENT_*.md`, `reports/intent/*.png` | Dataset/EDA, Transformer Training, Model Comparison, and Failure Analysis reports + 7 charts |

---

## 2. Combined Three-Model Resource Benchmark (`ByT5 + Sentiment + Intent`)

Measured simultaneously on `RTX 3060 Laptop GPU` ([combined_resource_benchmark.json](../results/intent/combined_resource_benchmark.json)):
- **GPU VRAM Progression:** `0 MiB` -> ByT5 (`1,157.01 MiB`) -> + AraBERT Sentiment (`1,673.84 MiB`) -> **+ AraBERT Intent (`2,190.62 MiB` allocated, `2,354.00 MiB` reserved)**.
- **Peak Combined Inference Footprint:** **`2,200.84 MiB` allocated** (`2,360.00 MiB` reserved), leaving **`1,917.00 MiB` free VRAM** (`all_3_fit_simultaneously_on_cuda: true`).
- **System RAM (`Windows`):** Process RSS `4,269.43 MiB` with all three models resident (`3,688.77 MiB` system RAM remaining free out of `16,109.12 MiB`).
- **Mean Combined Pipeline Latency:** `677.41 ms` across mixed Franco/Arabic queries (`12.60 ms` combined Sentiment + Intent latency when Arabic skips ByT5; `731–1,084 ms` when Franco invokes CUDA ByT5). Lazy ByT5 loading plus `700 MiB` free-VRAM CPU fallback guard remain active if external GPU pressure arises.

---

## 3. Integrity & Non-Action Guarantees

- All three locked test splits remain untouched and unaccessed: transliteration test (`1,800`), ASTD `test.csv` (`bdc07522...`), and MASSIVE `test.parquet` (`fabc7afe...`).
- Previous `models/byt5_short_expanded_v1/` and `models/sentiment/` SHA-256 checksums match baseline values identically after all Phase 05 runs.
- `IntentResult` predicts intent labels without executing real alarms, calendar edits, purchases, emails, or external API side effects (`execute_external_actions=false`, `is_simulation=false`).
- Full `pytest -v tests` passed **`44 / 44`** tests in `163.59s` (`10` ByT5 + `16` Phase 03 + `6` Phase 04A + `5` Phase 04B + `7` Phase 05, including live CUDA pause/resume checkpoint recovery verification).
