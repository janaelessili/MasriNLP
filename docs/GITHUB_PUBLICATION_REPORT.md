# MasriNLP — Phase 10B GitHub Publication Report

- **Phase Status:** `COMPLETE`
- **Published Timestamp (UTC):** `2026-12-12T20:07:15Z`
- **Repository URL:** `https://github.com/janaelessili/MasriNLP`
- **Owner / Authenticated Account:** `janaelessili`
- **Visibility:** `private` (`private: true`, verified both before and after push)
- **Default Branch:** `main`
- **Initial Release Commit SHA:** `c2f7f196e7249f2bb5add1ad4fc72f92b59df87a`
- **Initial Release Commit Message:** `feat: initial MasriNLP release — Egyptian Arabic NLP platform`

---

## 1. Published Repository Summary

| Metric | Verified Initial Push Value | Notes |
|---|---:|---|
| GitHub Account | `janaelessili` | Authenticated via Windows Git Credential Manager (`gist, repo, workflow`) |
| Repository Name | `janaelessili/MasriNLP` | Created cleanly via `POST /user/repos` after confirming HTTP `404` pre-creation |
| Visibility | `private` | Verified `private=True`, `visibility="private"` before push and after push |
| Branch | `main` | Initialized cleanly via `git init -b main` |
| Initial Release Commit SHA | `c2f7f196e7249f2bb5add1ad4fc72f92b59df87a` | Matched `branches/main.commit.sha` identically (`SHA_MATCH=True`) |
| Published Tree Files (Initial Commit) | `358` | Audited via `git ls-tree -r` and GitHub Git Trees API (`REMOTE_BLOB_COUNT=358`) |
| Remote Blob Payload (Initial Commit) | `9.996 MiB` (`10.075 MB` on disk) | Zero tracked files `>= 1 MiB` (`max_file = 655,953 bytes`) |
| Subsequent Docs Sync Commit | Added `docs/GITHUB_PUBLICATION_REPORT.md` + updated Phase 10B progress files | Brings `main` to `359` tracked files while preserving a completely clean local working tree |

---

## 2. Security, Privacy & Licensing Audit Results

### Pre-Commit & Post-Push Security Checks
- **Secret / Credential Scan (`358` staged files + `11` `.ipynb` notebooks):** `0` leaked API keys, Hugging Face tokens (`hf_*`), GitHub PATs (`ghp_*`, `github_pat_*`), Google API keys (`AIza*`), OpenAI-style keys (`sk-*`), or PEM private keys.
- **Notebook Output Audit (`11` notebooks under `notebooks/`):** `0` personal email addresses or leaked tokens.
- **Remote URL Hygiene:** `origin` is configured strictly as `https://github.com/janaelessili/MasriNLP.git` with **zero embedded credentials**.
- **Code Hygiene Fix Applied Pre-Commit:** Removed the remaining escaped local path in [scripts/train_arabert_intent.py](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/scripts/train_arabert_intent.py) (`tests/test_phase10_release.py` passed `6/6` after editing).

### Data Privacy & Licensing Boundaries
- **No Auto-Applied Root `LICENSE`:** Preserved distinct third-party licenses cleanly in [LICENSE_AND_ATTRIBUTION_AUDIT.md](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/docs/LICENSE_AND_ATTRIBUTION_AUDIT.md) and [GITHUB_RELEASE_PLAN.md](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/docs/GITHUB_RELEASE_PLAN.md) (`aubmindlab/bert-base-arabertv02-twitter` custom AraBERT terms in `LICENSE.arabert`, ASTD `GPL-2.0` + Twitter Tweet-ID redistribution constraints, `AmazonScience/massive` `CC BY 4.0`, and `google/byt5-small` `Apache-2.0`). Original MasriNLP engineering rights remain clearly distinguished from upstream dependencies.
- **No Restricted Raw Datasets Published:** All `data/raw/`, `data/processed/`, `data/splits/`, `data/custom/*.json`, and prediction `.csv` files are excluded by `.gitignore` (only `.gitkeep` directory markers are tracked under `checkpoints/`, `data/*`, and `models/`).
- **Screenshots Audited:** Verified clean visual output across light/dark and EN/AR views with zero personal workspace leakage or test-set contamination.

---

## 3. Excluded Local Artifacts Summary (`38.321 GB` Preserved Locally)

None of the excluded weights, checkpoints, datasets, virtual environments, caches, or archives were deleted or uploaded externally (no Hugging Face, GitHub Releases, or Git LFS uploads):

| Local Directory / Group | Excluded Files | Excluded Size | Exclusion Reason / Rules |
|---|---:|---:|---|
| `checkpoints/` | `128` | `24,800.20 MB` | ByT5 / AraBERT training & optimizer checkpoints (`*.pt`, `*.safetensors`, `checkpoints/*`) |
| `.venv/` | `39,520` | `5,125.11 MB` | Local F-drive Python 3.11.9 + CUDA virtualenv |
| `models/` | `100` | `4,970.55 MB` | Fine-tuned & pretrained model binaries (`*.safetensors`, `*.joblib`, `models/*`) |
| `.cache/` | `2,909` | `2,814.56 MB` | Local Hugging Face / pip / npm caches |
| Workspace Root `(*.zip, /masrinlp-*.ipynb)` | `2` | `1,061.30 MB` | `MasriNLP_Final_Model.zip` & root extracted Kaggle notebook copy (archived copy preserved under `notebooks/kaggle/`) |
| `.tmp/` | `3,666` | `238.47 MB` | Local F-drive temporary build/test staging files |
| `frontend/node_modules/` & `frontend/dist/` | `15,981` | `161.80 MB` | Reconstructible frontend npm dependencies & compiled bundle |
| `data/` (`raw`, `processed`, `splits`, `custom/*.json`) | `47` | `50.87 MB` | Restricted ASTD / Egyptian-SFT-Mixture / MASSIVE data + dev benchmark JSONs (`*.csv`, `*.parquet`) |
| `results/` (`*.csv`, `token*.json`) | `28` | `15.89 MB` | Prediction CSV dumps (all JSON metrics/summaries remain tracked) |
| `logs/`, `.pytest_cache/`, `__pycache__/` | `83` | `1.85 MB` | Local runtime logs & Python caches |

Verify live artifact count (`358` tracked files / `10.075 MB`; `38.321 GB` excluded) in [github_file_inventory.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/release/github_file_inventory.json).

---

## 4. Verification Summary

| Verification Gate | Result | Notes |
|---|---|---|
| Post-Edit Release Audit (`scripts.audit_phase10_release --reuse-checksums`) | **PASSED** (`RELEASE_AUDIT_OK`) | `tracked_files=358`, `tracked_mb=10.075`, `large_tracked=0` |
| Release Hygiene Tests (`pytest -q tests/test_phase10_release.py`) | **6/6 PASSED** (`1` DeprecationWarning) | Verified `.gitignore`, `requirements.txt`, quoted launcher scripts, zero leaked hardcoded paths |
| Pre-Push Remote Privacy Check (`GET /repos/janaelessili/MasriNLP`) | **PASSED** | `owner=janaelessili`, `private=True`, `visibility=private` verified before `git push` |
| Push & Remote Tree Verification (`main`) | **PASSED** | `LOCAL_SHA == REMOTE_SHA == c2f7f196e7249f2bb5add1ad4fc72f92b59df87a`, `REMOTE_BLOB_COUNT=358`, `FORBIDDEN=[]` |
| Local Models & Locked Test Splits Intact | **PASSED** | `models/byt5_short_expanded_v1`, `models/sentiment/arabert_twitter`, `models/intent/arabert_intent`, `models/pretrained/arabertv02_twitter`, `models/byt5_short_pilot_v1`, `models/seq2seq_lstm`, `models/rule_based`, `data/splits/test.csv`, `data/splits/sentiment/test.csv`, `data/splits/intent/test.parquet`, and `MasriNLP_Final_Model.zip` verified present |
| Live Local Application Stack | **OPERATIONAL** | FastAPI `PID=15100` (`http://127.0.0.1:8000`, `cuda=True`, all 3 transformers loaded) + Vite `PID=17192` (`http://localhost:5173`, HTTP `200`); verified live `POST /api/v1/analyze` returned HTTP `200` (`ana far7ana awy` → `أنا فرحانة أوي`, `POSITIVE`, `general_quirky`) |

---

## 5. Instructions to Clone & Reconstruct on Another Machine

1. **Clone the private repository** (authenticating as `janaelessili`):
   ```powershell
   git clone https://github.com/janaelessili/MasriNLP.git
   cd MasriNLP
   ```
2. **Acquire required model artifacts separately (mandatory before inference works):**
   - Because model binaries are intentionally excluded from Git (`4.854 GiB` across `models/`), populate the directory layout described in [MODEL_ARTIFACT_MANIFEST.md](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/docs/MODEL_ARTIFACT_MANIFEST.md) under `models/`:
     - `models/byt5_short_expanded_v1/` (fine-tuned ByT5 weights)
     - `models/sentiment/arabert_twitter/` (fine-tuned AraBERT sentiment weights + `classical/` artifact)
     - `models/intent/arabert_intent/` (fine-tuned AraBERT intent weights + `classical/` artifact)
   - Verify checksums cleanly with `python -m scripts.audit_phase10_release`.
3. **Create Python 3.11 environment & install dependencies** (following [INSTALLATION_GUIDE.md](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/docs/INSTALLATION_GUIDE.md)):
   ```powershell
   python -m venv .venv
   . ".\scripts\activate_env.ps1"
   pip install -r requirements.txt
   cd frontend
   npm ci
   cd ..
   ```
4. **Launch backend & frontend safely (handles spaces in workspace paths):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File ".\scripts\start_masrinlp.ps1"
   ```
   Open `http://localhost:5173` (or run `powershell -ExecutionPolicy Bypass -File ".\scripts\stop_masrinlp.ps1"` to shut down cleanly).
