# MasriNLP — Project Handoff

> **Evidence Distinction Notice:** Local workspace inspection was performed on `2026-12-08`. At the time of handoff setup, `F:\MNU\Lvl 400\NLP\MasriNLP` contained **zero existing files**. Therefore, all dataset statistics, checkpoint contents, notebook names, and experiment metrics documented below are **supplied handoff information** originating from prior Google Colab / Google Drive work and must be independently verified against the actual notebooks, split files, and checkpoint metadata once transferred locally.

---

## 1. Verified Local Workspace State

- **Verified Project Root:** `F:\MNU\Lvl 400\NLP\MasriNLP`
- **Local Phase 02 Artifacts Present:**
  - Trained model weights & tokenizer: `models/byt5_short_expanded_v1/` (extracted from `MasriNLP_Final_Model.zip`, SHA-256 `25b583236cdc6e1d085a8862aa38c5fd65408d16a2fb2544899d0c44265a41aa`).
  - Expanded training evaluation outputs & manifests: `results/byt5_short_expanded_v1/` (16 exported files + `local_smoke_test_report.json`).
  - Colab notebooks `01`–`10A` under `notebooks/colab/` and Kaggle completion notebook `masrinlp-10b-kaggle-resume-extracted.ipynb` under `notebooks/kaggle/`.
  - Local inference package (`src/transliteration/`), config (`configs/byt5_inference.json`), smoke script (`scripts/smoke_test_byt5.py`), and tests (`tests/test_byt5_inference.py`).
- **Locked Test Split Status:** Absent locally and verified `test_loaded: false` in `results/byt5_short_expanded_v1/summary.json`.

---

## 2. Project Objectives

Build an end-to-end **Egyptian Arabic & Franco Language Understanding System** demonstrating traditional NLP techniques alongside modern Transformer architectures, with real model inference served via FastAPI and an interactive web UI:

1. Franco-Arabic (Arabizi) transliteration into Egyptian Arabic.
2. Egyptian Arabic text normalization.
3. Spelling variation handling.
4. Arabic–English–Franco code-switching analysis.
5. Sentiment analysis.
6. Intent classification.
7. Language and script detection.
8. Real inference backend (FastAPI) + interactive frontend.

**Non-negotiable technical integrity rule:** All inference must come from real trained/evaluated models and rule/NLP pipelines built inside this project—never external LLM APIs or simulated responses.

---

## 3. Dataset Engineering Summary (Supplied Handoff Data)

- **Primary Source Dataset:** `MBZUAI-Paris/Egyptian-SFT-Mixture`
- **Selected Subset:** `transliteration_efc`

### Main Split Pipeline (Deduplication & Leakage-Free Grouping)

| Metric | Supplied Value |
| --- | --- |
| Original samples | 36,148 |
| Successfully recovered samples | 36,148 |
| Exact duplicates removed | 18,098 |
| Unique Franco-Arabic pairs | 18,050 |
| Training split | 14,434 |
| Validation split | 1,816 |
| Testing split (**LOCKED**) | 1,800 |
| Splitting method | Group-based splitting using normalized text keys, connected groups, and shared 12-word sequences |
| Leakage checks passed | 18 / 18 defined checks |

### Short-Text Engineering Stage

| Metric | Supplied Value |
| --- | --- |
| Short training candidates | 12,414 |
| Short validation candidates | 1,692 |
| Median input length | 9 words |
| Excluded samples (audit) | 2 uncertain training samples |
| Expanded training dataset | 12,412 |

**Critical Split Rule:** The `1,800`-sample final test split must remain **completely untouched** until final model evaluation after training concludes.

---

## 4. Experiment History & Current Training Status (Supplied Handoff Data)

| Experiment | Architecture / Method | Key Params / Scope | Reported Validation / Dev Metrics | Status & Academic Notes |
| --- | --- | --- | --- | --- |
| **Rule-Based Baseline** | Char map + Franco digit map + Egyptian word dictionary | Deterministic rule pipeline | Val CER: `36.42%`, Val WER: `99.13%`, Exact Match: `~0.06%` | Completed; preserve as baseline. |
| **Seq2Seq LSTM + Attention** | Char-level BiLSTM encoder + attention decoder (from scratch) | `883,831` trainable params; 15 epochs (best: 13) | Val CER: `92.27%`, Val WER: `125.85%` | Completed; suffered repetitive generation & incomplete sequences. Preserve for academic comparison. |
| **ByT5-small LoRA** | PEFT/LoRA on `google/byt5-small` | Parameter-efficient tuning | Unsuccessful | Repetitive generation and long-sequence failures. Preserve experiment & logs. |
| **ByT5 Diagnostic Overfit** | Full fine-tuning controlled overfit test | Small diagnostic subset | CER: `0.71%`, WER: `1.15%`, EM: `90%`, EOS: `100%` | Passed **memorization diagnostic** (NOT independent validation accuracy). |
| **ByT5 Short-Text Pilot** | Full fine-tuning of `google/byt5-small` | `1,024` train / `128` val; 3 epochs | Val CER: `15.98%`, Val WER: `49.04%`, EM: `4.69%`, EOS: `99.22%` | Completed pilot confirming pipeline & convergence. |
| **ByT5 Expanded Training** | Full fine-tuning of `google/byt5-small` (FP32 + AdamW) | `12,412` train; 2 epochs (`6,206` total updates); resumed `5,632 -> 6,206` on Kaggle Tesla T4 | **Dev (256):** CER `9.00%`, WER `36.76%`, EM `8.98%`, EOS `100%`<br>**Full Validation (1,692, verified locally):** CER `9.49%` (`0.094898`), WER `37.13%` (`0.371339`), EM `9.81%` (`0.098109`), EOS `99.94%` (`1691/1692`) | **COMPLETED (Validation verified; test split untouched).** Exported to `models/byt5_short_expanded_v1/`. |

### Expanded Training Completion Notes (`models/byt5_short_expanded_v1/`)

- **Completed optimizer updates:** `6,206 / 6,206` (`100%`; resumed from `5,632` in `notebooks/kaggle/masrinlp-10b-kaggle-resume-extracted.ipynb`).
- **Model format:** `T5ForConditionalGeneration` (`float32`, `ByT5Tokenizer`, `transformers==4.57.1`), `model.safetensors` (`1,198,571,496` bytes).
- **Verified validation comparison (`results/byt5_short_expanded_v1/summary.json` & `selected_full_validation_predictions.csv`, `1,692` samples):**
  - Rule-Based: CER `35.86%`, WER `91.72%`, Exact Match `0.47%`
  - ByT5 Pilot: CER `17.74%`, WER `49.42%`, Exact Match `3.31%`, EOS `98.94%` (`1674/1692`)
  - ByT5 Selected (Step `6,206`): CER `9.49%`, WER `37.13%`, Exact Match `9.81%`, EOS `99.94%` (`1691/1692`)
- **Note on Metrics:** All reported scores above are **validation/development** metrics (`test_loaded: false`), not final independent test results.

---

## 5. Experiment Notebooks Inventory

1. `notebooks/colab/MasriNLP_01_Dataset_Engineering.ipynb`
2. `notebooks/colab/MasriNLP_02_Baseline_Models.ipynb`
3. `notebooks/colab/MasriNLP_03_Seq2Seq_LSTM.ipynb`
4. `notebooks/colab/MasriNLP_04_ByT5_LoRA.ipynb`
5. `notebooks/colab/MasriNLP_05_Short_Text_Engineering.ipynb`
6. `notebooks/colab/MasriNLP_06_ByT5_Short_Overfit_Test.ipynb`
7. `notebooks/colab/MasriNLP_07_ByT5_Gradient_Diagnostic.ipynb`
8. `notebooks/colab/MasriNLP_08_ByT5_Short_Pilot (1).ipynb`
9. `notebooks/colab/MasriNLP_09_ByT5_Expanded_Training(2).ipynb`
10. `notebooks/colab/MasriNLP_10A_Colab_Resume_Transfer.ipynb`
11. `notebooks/kaggle/masrinlp-10b-kaggle-resume-extracted.ipynb`

---

## 6. Guardrails & Unresolved Verification Tasks

1. **Do not restart ByT5 training from scratch** or alter model architecture/hyperparameters/optimizer before completing the remaining `574` updates.
2. **Do not overwrite `latest.pt`** or modify train/val/test split files.
3. **Verify all handoff figures locally** once Drive artifacts are transferred (`latest.pt` inspection script, split counts, leakage verification, notebook outputs).
4. **Verify licensing** of `MBZUAI-Paris/Egyptian-SFT-Mixture` and `google/byt5-small` before any dataset or weight distribution.
