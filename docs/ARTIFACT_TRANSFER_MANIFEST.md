# MasriNLP — Artifact Transfer Manifest

**Project Root (Local):** `F:\MNU\Lvl 400\NLP\MasriNLP`  
**Google Drive Source Root:** `MyDrive/MasriNLP/`  
**Current Status (Phase 02 Updated):** Expanded ByT5 training finished on Kaggle (`masrinlp-10b-kaggle-resume-extracted.ipynb`) and `MasriNLP_Final_Model.zip` (SHA-256 verified) has been extracted into `models/byt5_short_expanded_v1/` and `results/byt5_short_expanded_v1/`. Colab notebooks `01`–`10A` are present in `notebooks/colab/`, and the Kaggle completion notebook is preserved in `notebooks/kaggle/`. Raw/split datasets, checkpoint `latest.pt`, and earlier baseline/pilot model folders remain absent locally.

---

## 1. Transfer Priority Legend

- **P1 — Training Resume (Cloud GPU):** Required to complete the remaining `574` updates (`5,632 -> 6,206`) on Kaggle/Colab.
- **P2 — Final Evaluation & Reproducibility:** Required for final held-out testing (`1,800` test samples) and verifying handoff metrics.
- **P3 — Local Inference & Serving:** Required locally to power FastAPI endpoints and offline/online model testing.
- **P4 — Academic Archive & Audit:** Required for experiment lineage, thesis/report citations, and comparison tables.

---

## 2. Manifest Table

| Artifact / Folder | Google Drive Source (`MyDrive/MasriNLP/...`) | Local Target (`F:\MNU\Lvl 400\NLP\MasriNLP\...`) | Local Status | Priority | Usage Category | Path Resolution Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **Expanded Training Checkpoint** | `checkpoints/byt5_short_expanded_v1/latest.pt` (~3.35 GiB) | `checkpoints/byt5_short_expanded_v1/latest.pt` | **MISSING** | **P4** | **Training Archive** | Resume already completed on Kaggle (`5,632 -> 6,206`). Not needed for local inference; optional archival backup only. |
| **Kaggle Completion Notebook (10B)** | Kaggle export | `notebooks/kaggle/masrinlp-10b-kaggle-resume-extracted.ipynb` | **PRESENT** | **P2 / P4** | **Training Provenance & Eval** | Verified locally (`72,809` bytes; also kept untouched at root download path). |
| **Colab Notebooks 01–10A** | `MasriNLP_01...ipynb` … `MasriNLP_10A_Colab_Resume_Transfer.ipynb` | `notebooks/colab/` | **PRESENT** | **P2 / P4** | **Experiment Docs & Audit** | All 10 Colab notebooks (`01`–`10A`) verified present under `notebooks/colab/`. |
| **Locked Train / Val / Test Splits** | `data/splits/` *(contents TBD)* | `data/splits/` | **MISSING** | **P2** | **Final Test Evaluation** | **UNRESOLVED FILENAMES:** `14,434 / 1,816 / 1,800` splits not yet transferred. Locked `1,800`-sample test split remains untouched. |
| **Processed Short-Text Candidates** | `data/processed/short_text_v1/` | `data/processed/` *(manifests also in `results/byt5_short_expanded_v1/`)* | **PARTIAL** | **P2 / P4** | **Reproducibility & Audit** | `train_manifest.csv` (`12,412` rows) & `validation_manifest.csv` (`1,692` rows) are present inside `results/byt5_short_expanded_v1/`; `data/processed/` itself is empty. |
| **Raw Dataset Snapshot** | `data/raw/` *(contents TBD)* | `data/raw/` | **MISSING** | **P4** | **Experiment Documentation** | **UNRESOLVED FILENAMES:** Raw `MBZUAI-Paris/Egyptian-SFT-Mixture` (`transliteration_efc`, 36,148 rows). |
| **Final Expanded ByT5 Export** | `MasriNLP_Final_Model.zip` (`model/`) | `models/byt5_short_expanded_v1/` | **PRESENT (VERIFIED)** | **P2 / P3** | **Evaluation & Inference** | Extracted from verified ZIP (`SHA256: 25b58323...`). Contains `model.safetensors`, `config.json`, `generation_config.json`, `tokenizer_config.json`, `special_tokens_map.json`, `added_tokens.json`. |
| **ByT5 Short Pilot Model** | `models/byt5_short_pilot_v1/` | `models/byt5_short_pilot_v1/` | **MISSING** | **P4** | **Academic Comparison** | Pilot predictions on 1,692 val rows are present in `results/byt5_short_expanded_v1/pilot_full_validation_predictions.csv`; weights absent locally. |
| **Baseline & Early Experiment Models** | `models/rule_based/`, Seq2Seq LSTM, LoRA | `models/` | **MISSING** | **P3 / P4** | **Comparison & Fallback** | `models/rule_based/config.json` (used in Notebook 10B) and LSTM/LoRA weights are absent locally (`rule_full_validation_predictions.csv` is present in `results/`). |
| **Expanded Run Results** | `MasriNLP_Final_Model.zip` (`results/`) | `results/byt5_short_expanded_v1/` | **PRESENT (VERIFIED)** | **P2 / P4** | **Evaluation & Documentation** | 16 exported files verified (`summary.json` matches recomputed CSV metrics), plus `local_smoke_test_report.json`. |
| **Pilot / Earlier Results & Reports** | `results/byt5_short_pilot_v1/`, `reports/` | `results/`, `reports/` | **MISSING** | **P4** | **Documentation & Audit** | Not included in `MasriNLP_Final_Model.zip`. |

---

## 3. Resume vs. Inference/Evaluation Split

### Minimum Files Needed on Cloud GPU (to Resume Remaining 574 Updates)
1. `notebooks/MasriNLP_09_ByT5_Expanded_Training.ipynb`
2. `checkpoints/byt5_short_expanded_v1/latest.pt` (~3.35 GiB)
3. `checkpoint["best_path"]` target (if Notebook 09 reads/validates it)
4. Processed/short-text training and dev/validation files read by Notebook 09 (from `data/processed/` and/or `data/splits/`)

### Minimum Files Needed Locally (for Inference & Backend Development)
1. Exported `models/byt5_short_expanded_v1/` weights + tokenizer/config *(once step 6,206 completes)* — or `models/byt5_short_pilot_v1/` for initial integration testing.
2. Rule-based baseline dictionaries/maps (from Notebook 02 / `models/` or `src/`) if exposed as a comparison mode.
3. Newly built normalization, language detection, code-switching, sentiment, and intent modules/models (`src/` + `models/`).
4. `data/splits/` (only when running local evaluation scripts — test split strictly read-only!).

---

## 4. Pre-Transfer & Post-Transfer Verification Checklist

- [ ] Enumerate exact filenames and byte sizes inside `MyDrive/MasriNLP/` before downloading.
- [ ] Do **not** download `latest.pt` (~3.35 GiB) directly into `C:\` temp folders without verifying free space (`C:\` only has `8.57 GB` free — download straight to `F:\MNU\Lvl 400\NLP\MasriNLP\...`).
- [ ] Verify checksum / file size of `latest.pt` after download and confirm `step == 5632` via read-only CPU inspection.
- [ ] Record SHA-256 hashes of `data/splits/*` to guarantee immutability of train, val, and the untouched `1,800`-sample test split.
- [ ] Verify dataset (`MBZUAI-Paris/Egyptian-SFT-Mixture`) and base model (`google/byt5-small`) licenses prior to any external sharing or GitHub publishing.
