# MasriNLP — Installation & Setup Guide

This guide covers full local setup on **Windows 10/11 (PowerShell 5.1+)** and **Linux/macOS** while keeping all Python virtual environments, package caches, Hugging Face artifacts, Node dependencies, and logs cleanly inside the project directory (avoiding OS system drive bloat).

---

## 1. Prerequisites

| Dependency | Verified Version | Notes |
| --- | --- | --- |
| **Python** | `3.11.9` | Isolated `.venv` recommended (`3.11.x` required for pinned `torch==2.5.1+cu121`) |
| **Node.js & npm** | Node `18+` / `20+` / `24.x` (`npm 10+`) | Required for the React + TypeScript + Vite frontend |
| **Git** | Standard Git (`2.40+`) | Only needed if cloning from GitHub |
| **GPU (Optional)** | NVIDIA CUDA 12.1 compatible GPU (`>= 6 GiB VRAM` tested) | Recommended for low-latency neural inference; CPU-only mode works out of the box |
| **Disk Space** | `~10–12 GB` free on target project drive | `~5 GB` `.venv` + `~2.3 GB` active deployable neural models + `~161 MB` `node_modules` |

---

## 2. Clone Repository & Acquire Trained Weights Separately

```powershell
git clone https://github.com/janaelessili/MasriNLP.git
cd MasriNLP
```

> **Important — Models & Datasets Must Be Acquired Separately:** This repository tracks source code, configs, evaluation JSONs/charts, notebooks, documentation, and structural `.gitkeep` folders **only**. Trained model weights (`*.safetensors`, `*.pt`, `*.joblib`, `4.854 GiB`) and datasets (`data/*`) are excluded via `.gitignore` and **not hosted on GitHub**. Local NLP inference, the FastAPI backend, and neural `pytest` modules **will fail preflight checks on another machine until trained models are placed under `models/`** and verified using [MODEL_ARTIFACT_MANIFEST.md](MODEL_ARTIFACT_MANIFEST.md):

- `models/byt5_short_expanded_v1/` *(Required for Franco transliteration)*
- `models/sentiment/arabert_twitter/` *(Required for Transformer sentiment)*
- `models/intent/arabert_intent/` *(Required for Transformer intent)*
- `models/sentiment/{logistic_regression,linear_svm,naive_bayes,majority_baseline}/` *(Optional classical comparison)*
- `models/intent/{logistic_regression,linear_svm,naive_bayes,majority_baseline}/` *(Optional classical comparison)*

---

## 3. Configure Drive-Local Caches (Recommended on Windows)

Run `. ".\scripts\activate_env.ps1"` inside every PowerShell session before installing packages or executing Python scripts. It redirects `HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, `TEMP`, and `TMP` into `.cache/` and `.tmp/` inside the MasriNLP project root rather than your OS home directory.

---

## 4. Python Backend & NLP Environment Setup

### Step 4.1 Create Virtual Environment
```powershell
py -3.11 -m venv .venv
. ".\scripts\activate_env.ps1"
python -m pip install --upgrade pip
```

### Step 4.2 Install PyTorch (`CUDA 12.1` or `CPU-Only`)
- **NVIDIA GPU (CUDA 12.1 / Driver >= 531, RTX 3060 verified):**
  ```powershell
  pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
  ```
- **CPU-Only Machines:**
  ```powershell
  pip install torch==2.5.1
  ```

### Step 4.3 Install Core NLP, Backend & Test Dependencies
```powershell
pip install -r requirements.txt
# Optional: exact tested MasriNLP environment pins
# pip install -r requirements-lock.txt
```

Verify installation and CUDA visibility:
```powershell
python -c "import torch, transformers, fastapi; print(torch.__version__, 'CUDA:', torch.cuda.is_available(), transformers.__version__)"
```

---

## 5. Frontend Installation (`React + TypeScript + Vite`)

```powershell
cd frontend
$env:npm_config_cache = Join-Path (Split-Path -Parent (Get-Location)) ".cache\npm"
npm ci
cd ..
```

---

## 6. Configure Optional Environment Overrides

Copy the local example files only if overriding defaults:
- Backend: copy `backend/.env.example` to `backend/.env` (sets `MASRINLP_API_HOST`, `MASRINLP_API_PORT`, `MASRINLP_API_DEFAULT_DEVICE=auto`, `MASRINLP_API_MIN_CUDA_FREE_MIB=700.0`).
- Frontend: copy `frontend/.env.example` to `frontend/.env` (`VITE_API_BASE_URL=http://127.0.0.1:8000`).

---

## 7. Quick Verification & One-Command Launch

*(All commands below quote script paths safely so directories containing spaces, such as `"F:\MNU\Lvl 400\NLP\MasriNLP\scripts\start_masrinlp.ps1"`, work reliably in PowerShell.)*

1. **Run offline automated verification (with backend stopped so GPU memory is free):**
   - Frontend unit tests & production build (`vitest` / `vite build`, runs cleanly even before placing `models/` weights using mocked UI API responses):
     ```powershell
     Set-Location ".\frontend"
     npm test
     npm run build
     Set-Location ".."
     ```
   - Full Python `pytest` regression (`requires acquired trained weights under models/`):
     ```powershell
     . ".\scripts\activate_env.ps1"
     python -m pytest -q tests
     ```
2. **Launch full-stack application (`http://localhost:5173` + `http://127.0.0.1:8000`, requires acquired models):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File ".\scripts\start_masrinlp.ps1"
   # From another working directory when the path contains spaces:
   # powershell -ExecutionPolicy Bypass -File "F:\Path With Spaces\MasriNLP\scripts\start_masrinlp.ps1"
   # Optional CPU-only override:
   # powershell -ExecutionPolicy Bypass -File ".\scripts\start_masrinlp.ps1" -Device cpu
   ```
3. **Check live server health / stop cleanly:**
   ```powershell
   powershell -ExecutionPolicy Bypass -File ".\scripts\check_backend.ps1"
   powershell -ExecutionPolicy Bypass -File ".\scripts\check_frontend.ps1"
   powershell -ExecutionPolicy Bypass -File ".\scripts\stop_masrinlp.ps1"
   ```

---

## 8. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Required trained model artifact(s) missing` | Weights not placed under `models/` | Verify directory layout and SHA-256 checksums via [MODEL_ARTIFACT_MANIFEST.md](MODEL_ARTIFACT_MANIFEST.md). |
| CUDA Out-of-Memory (`< 700 MiB` free) | Concurrent GPU apps or second worker process | Run with `--workers 1` (default) or launch `-Device cpu`. |
| `Backend Is Offline` banner in UI | FastAPI server not started on port `8000` | Execute `scripts\start_backend.ps1` and verify `http://127.0.0.1:8000/api/v1/health`. |
| Port `8000` or `5173` already in use | Previous daemon running or external service | Run `scripts\stop_masrinlp.ps1` or pass custom `-BackendPort` / `-FrontendPort`. |
| `npm` writing to `C:\Users\...` | Global npm cache not redirected | Set `$env:npm_config_cache` to `<project>\.cache\npm` or use `scripts\start_frontend.ps1`. |
