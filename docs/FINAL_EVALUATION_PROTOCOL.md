# MasriNLP — Final Independent Evaluation Protocol (Phase 09)

- **Protocol Version:** `1.0.0`
- **Frozen Timestamp (UTC):** `2026-12-12` (verified via [evaluation_protocol.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/evaluation_protocol.json))
- **Manifest File:** [frozen_artifact_manifest.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/frozen_artifact_manifest.json)
- **Status When Written:** **Frozen prior to inspecting any locked test dataset rows.**

---

## 1. Scientific Integrity Rules

1. **Zero Model Modification:** No training, fine-tuning, weight editing, checkpoint swapping, or model distillation may occur during Phase 09.
2. **Zero Test-Driven Tuning:** No thresholds, hyperparameters, code-switching lexicons, normalization rules, scope rules, or model-selection decisions may be altered after examining any locked test split.
3. **Zero Hidden Exclusions or Synthetic Data:** All `1,800` transliteration rows, `997` sentiment rows, and `2,974` intent rows (`5,771` total) must be scored without filtering difficult or long items out of headline accuracy.
4. **Honest Abstention Reporting:** Rejected/uncertain predictions are never counted as correct, and accepted-only accuracy is never presented without accompanying coverage and full-test accuracy.
5. **Strict Dataset Population Separation:** Training, validation, authored development, independent test, and supplementary challenge metrics remain strictly partitioned across every JSON artifact, Markdown report, and Model Laboratory table.

---

## 2. Frozen System Selections & Preprocessing Contracts

| Task | Frozen Selected Model | Frozen Baselines Compared | Frozen Preprocessing & Thresholds |
| --- | --- | --- | --- |
| **Transliteration** | `models/byt5_short_expanded_v1/` (Step `6,206`, FP32, `max_new_tokens=320`, `num_beams=1`, `do_sample=False`) | `models/rule_based/config.json`, `models/seq2seq_lstm/best.pt` (Epoch `13`), `models/byt5_short_pilot_v1/`, Enhanced `MasriNLPPipeline` (`configs/pipeline_v2.json`) | Prompt `"transliterate Franco to Egyptian Arabic: "`; eval norm `NFC` + collapsed whitespace |
| **Sentiment** | `models/sentiment/arabert_twitter/` (`exp_b_weighted_ce`, Epoch `2`) | `majority_baseline`, `naive_bayes`, `logistic_regression`, `linear_svm`, checkpoint `exp_a_standard_ce/best` | Transformer: `_preprocess_arabert_text()`; Classical: `normalize_for_sentiment(split_hashtags=True)`; Frozen uncertainty: `min_max_prob=0.50`, `min_margin=0.12`, `min_decision_margin=0.25` |
| **Intent** | `models/intent/arabert_intent/` (`arabert_intent_sqrt_inverse_freq`, Epoch `5`) | `majority_baseline`, `naive_bayes`, `logistic_regression`, `linear_svm` | Transformer: `normalize_for_intent_arabert`, `max_length=96`; Classical: `normalize_for_intent_classical`; Frozen uncertainty: `conf>=0.40`, `margin>=0.10` |
| **Unified Engine** | `MasriEngine` (`configs/engine.json`, `schema_version="1.0.0"`, `pipeline_profile="improved"`) | Legacy `pipeline.json`, Oracle Arabic inputs vs pipeline-transliterated Franco/Mixed inputs | `include_raw_transliteration_by_default = false`, bounded 4-slot execution |

---

## 3. Historical Provenance Pre-Verification (`test_rows_inspected = false`)

Verified in Stage 1 (`freeze_phase09_protocol.py`) prior to opening test datasets:
- `data/splits/train.csv` SHA-256 (`3a176878...`) matches `models/seq2seq_lstm/config.json["train_sha256"]` identically.
- `data/splits/validation.csv` SHA-256 (`1a0b65dc...`) matches `models/seq2seq_lstm/config.json["validation_sha256"]` identically.
- `data/splits/sentiment/test.csv` SHA-256 (`bdc07522...`) matches `data/splits/sentiment/split_manifest.json` identically.
- `data/splits/intent/test.parquet` SHA-256 (`fabc7afe...`) matches `data/splits/intent/split_manifest.json` identically.
- All `19 / 19` Phase 08B baseline artifact hashes remain unchanged.
- **Note on `short_text_v1`:** `MasriNLP_05` derived `train_candidates` (`12,412`) and `validation_candidates` (`1,692`) strictly from `train.csv` and `validation.csv` (`test.csv` never loaded), and those exact manifests already exist locally in `results/byt5_short_expanded_v1/{train_manifest.csv, validation_manifest.csv, run_config.json}`. Therefore, copying optional `data/processed/short_text_v1/` is **not required** for a defensible Phase 09 evaluation.

---

## 4. Reference-Policy Disclosure & Statistical Methodology

- **Transliteration Reference-Policy Mismatch:** Original `MBZUAI-Paris/Egyptian-SFT-Mixture` targets transliterate loanwords into Arabic script (e.g., *ميتنج* / *الاب*), whereas the Enhanced MasriNLP Pipeline intentionally preserves English tokens under code-switching protection. Both raw `ByT5` and Enhanced Pipeline are scored identically on the predefined reference policy overall **and** stratified cleanly by input word length (`<=20` vs `>20` words) and English-token presence so neither is conflated.
- **Sentiment Semantic Caveat:** ASTD's raw `NEUTRAL` label reflects subjective **mixed** sentiment per the EMNLP 2015 source definition (`832` total raw items); `MIXED` is preserved as its own canonical class alongside `POSITIVE`, `NEGATIVE`, and `OBJECTIVE`.
- **Intent Contamination Disclosure Gate:** Because `AmazonScience/massive` (`ar-SA`) official validation and test splits were kept unmodified (`2,033` & `2,974`) while `349` train-validation duplicates were purged in Phase 05, Stage 2 explicitly audits normalized overlap between `train`/`validation` and `test.parquet`; any discovered overlap is disclosed and reported separately alongside a clean-subset metric.
- **Statistical Tests:** `95%` Wilson score intervals for accuracies/binary rates, paired `1,000`-resample bootstrap `95%` CIs (`seed=42`) for CER/WER/Macro F1 deltas, and exact/chi-square McNemar paired significance tests for classifier comparisons.
