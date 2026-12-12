# MasriNLP — Hardware & Environment Audit

**Audit Date:** 2026-12-08  
**Verified Workspace Path:** `F:\MNU\Lvl 400\NLP\MasriNLP`  
**Audit Scope:** Safe, read-only system inspection (no drivers modified, no system packages installed or upgraded).

---

## 1. Verified Hardware Specifications

| Component | Observed Value | Notes |
| --- | --- | --- |
| **Operating System** | Microsoft Windows 11 Home (64-bit, `10.0.26300`) | — |
| **CPU Model** | `12th Gen Intel(R) Core(TM) i7-12650H` | GenuineIntel, `10` physical cores, `16` logical processors, `2300 MHz` |
| **System RAM (Total)** | `15.73 GB` usable (`2 × 8 GB` SK Hynix @ `3200`) | 16 GB physical installed |
| **System RAM (Available)** | `5.71 GB` free at inspection time | Normal desktop idle load |
| **System Pagefile** | `D:\pagefile.sys` (`10,240 MB` allocated) | Current: 28 MB, Peak: 129 MB |
| **Discrete GPU** | `NVIDIA GeForce RTX 3060 Laptop GPU` | Ampere, Compute Capability `8.6`, `80 W` cap, WDDM mode |
| **Integrated GPU** | `Intel(R) UHD Graphics` | Driver `31.0.101.1999` (2022-05-31) |
| **Dedicated GPU VRAM** | `6,144 MiB` (`6.00 GiB`) total; **`6,009 MiB` free** | Verified via `nvidia-smi` (`0 MiB` used by processes; WMI `AdapterRAM` caps reporting at 4 GiB) |

---

## 2. Verified Storage & Disk Space

| Drive | Used | Free | Implications for MasriNLP |
| --- | --- | --- | --- |
| `F:\` (Project Drive) | `466.65 GB` | **`464.83 GB`** | Ample capacity for datasets, checkpoints, virtual environment, model weights, and caches. |
| `C:\` (OS & `%USERPROFILE%`) | `174.23 GB` | **`8.57 GB`** | **CRITICAL BOTTLENECK:** Default HuggingFace (`~/.cache/huggingface`), PyTorch, pip caches, and Python venvs on `C:\` would risk exhausting OS disk space. Set `HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, and `.venv` on `F:\`. |
| `D:\` | `225.22 GB` | `67.75 GB` | Hosts `D:\pagefile.sys`. |

---

## 3. GPU Driver, CUDA & Software Toolchain

### NVIDIA & CUDA Status

- **`nvidia-smi` Status:** Available and operational.
- **NVIDIA Driver Version:** `537.70` (WDDM `31.0.15.3770`, date `2023-10-18`).
- **Driver-Reported Max CUDA Version:** `CUDA 12.2`.
- **Standalone CUDA Toolkit (`nvcc`):** **Not installed** (`nvcc` not found; `CUDA_PATH` and `CUDA_HOME` unset; `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA` absent).
  - *Note:* PyTorch CUDA wheels bundle their own CUDA runtime libraries, so `nvcc` is not required for standard PyTorch CUDA execution; however, driver `537.70` limits wheel compatibility to CUDA `<= 12.2` (e.g., `cu118` or `cu121`) unless drivers are updated later by the user.

### Python Installations & Packages

| Interpreter | Path | Key Observed Packages | CUDA Support in PyTorch |
| --- | --- | --- | --- |
| **Python `3.14.5`** (Default `py`) | `C:\Users\Admin\AppData\Local\Programs\Python\Python314\python.exe` | `torch==2.13.0+cpu`, `transformers==5.14.1`, `accelerate==1.14.0`, `uvicorn==0.51.0`, `scikit-learn==1.8.0`, `numpy==2.4.6`, `pandas==3.0.3`, `streamlit==1.59.2`, `huggingface_hub==1.24.0`, `safetensors==0.8.0`, `ipykernel==7.2.0` (`fastapi`, `datasets`, `peft` NOT installed) | **`False`** (`torch.version.cuda == None`, CPU-only build) |
| **Python `3.11.9`** | `C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe` | Clean base environment (`pip 24.0` only; no ML/web libs installed) | N/A (`torch` not installed) |
| **Conda / `uv`** | — | Neither `conda` nor `uv` installed | — |

### Developer Tools

- **Git:** `git version 2.46.0.windows.1`
- **Node.js:** `v24.14.0`
- **npm:** `11.9.0`

---

## 4. Local Training Feasibility Analysis (`ByT5-small` Full FP32 Resume)

### Task Under Evaluation
Resume **full FP32 fine-tuning of `google/byt5-small` with AdamW** from `checkpoints/byt5_short_expanded_v1/latest.pt` (`~3.35 GiB` supplied checkpoint size; `574` updates remaining out of `6,206`) without modifying architecture, optimizer, or hyperparameters.

### Why Local Resumption Is NOT Feasible

1. **No CUDA-enabled PyTorch Currently Installed (Verified):**
   - Python `3.14.5` has a CPU-only build (`2.13.0+cpu`, `torch.cuda.is_available() == False`), and Python `3.11.9` has no packages installed.
   - Training 574 steps of `google/byt5-small` on CPU is prohibitively slow and risks host RAM exhaustion.

2. **Insufficient Dedicated GPU VRAM Even After Installing CUDA PyTorch (Estimated from Verified Specs + Supplied Checkpoint Size):**
   - **RTX 3060 Laptop GPU** has `6,144 MiB` (`6.00 GiB`) total VRAM and `6,009 MiB` (`~5.87 GiB`) free at idle under Windows WDDM.
   - The supplied `latest.pt` checkpoint size of **`~3.35 GiB`** reflects **FP32 model parameters (~1.12 GiB for ~300M parameters)** plus **FP32 AdamW first and second moment buffers (~2.24 GiB)**.
   - During active FP32 training on GPU, VRAM must simultaneously hold:
     - FP32 model parameters: `~1.12 GiB` *(architectural estimate)*
     - FP32 AdamW optimizer states (`exp_avg` + `exp_avg_sq`): `~2.24 GiB` *(corroborated by 3.35 GiB checkpoint)*
     - FP32 gradients: `~1.12 GiB` *(architectural estimate)*
     - **Static training state subtotal:** **`~4.48 GiB`** before any forward/backward pass!
     - PyTorch CUDA context / cuBLAS workspace / WDDM display overhead: `~0.4–0.8 GiB` *(typical Windows WDDM estimate)*
     - Forward activations, byte-level attention maps, and decoder logits: ByT5 operates on raw UTF-8 bytes rather than subwords, multiplying sequence length (`median 9 words` -> dozens to 100+ byte tokens). Activations + allocator fragmentation typically add `1.5–4.0+ GiB` depending on batch size and max sequence length in `settings`.
   - **Result:** Total required VRAM exceeds `6,009 MiB` and would trigger **CUDA Out-of-Memory (OOM)** or severe Windows WDDM shared-RAM thrashing.

3. **Host RAM Tightness for Checkpoint Deserialization (Verified vs Supplied Size):**
   - At inspection time, only `5.71 GB` physical RAM was free out of `15.73 GB`.
   - Loading a `~3.35 GiB` checkpoint (`torch.load(..., map_location="cpu")`) alongside Python, PyTorch, HuggingFace tokenizers/datasets, and OS processes leaves virtually zero headroom before hitting `D:\pagefile.sys`.

4. **Hyperparameter & Precision Lock:**
   - Switching to FP16 is known to cause numerical instability/overflow in T5/ByT5 models, and changing optimizer/precision/batch configuration violates project continuity (`latest.pt` already holds FP32 AdamW state at update `5,632`).

### Verdict & Recommended Strategy

| Workload | Local Feasibility | Recommendation |
| --- | --- | --- |
| **Resume ByT5-small Expanded Training (574 remaining updates)** | **NOT FEASIBLE** | Run remaining 574 updates on **Kaggle GPU (T4 16 GB / P100 16 GB)** or **Google Colab (T4 15 GB / L4 24 GB)** using `latest.pt` as-is. |
| **Evaluation & Inference (`ByT5-small` FP32/inference mode)** | **FEASIBLE (VERIFIED)** | Verified in Phase 02 on `.venv` (`torch==2.5.1+cu121`, `transformers==4.57.1`): `1,178.85 MiB` peak allocated VRAM (`1,284.0 MiB` peak reserved), `163.29 ms` mean single-item latency (`66.23 ms/item` batch-4) on CUDA; `584.15 ms` mean single-item latency on CPU. |
| **Traditional NLP / Classifier Training (TF-IDF, Linear/SVM, compact encoders)** | **FEASIBLE** | Well within `i7-12650H` + `15.73 GB` RAM + `6 GB` RTX 3060 VRAM. |
| **FastAPI Backend + Frontend Development** | **FEASIBLE** | Node `v24.14.0`, npm `11.9.0`, Git `2.46.0`, and `450.09 GB` free on `F:\` are ready. |

---

## 5. Phase 02 Local Environment & Inference Verification (`2026-12-08`)

- **Project Virtual Environment:** `F:\MNU\Lvl 400\NLP\MasriNLP\.venv` (Python `3.11.9`)
- **Cache & Temp Redirection (`F:\`):** `HF_HOME=.cache/huggingface`, `TORCH_HOME=.cache/torch`, `PIP_CACHE_DIR=.cache/pip` (also set in `.venv\pip.ini`), `TEMP`/`TMP=.tmp` (`scripts/activate_env.ps1`).
- **Disk Space After Setup:** `C:\` at `3.63 GB` free (untouched by package caches); `F:\` at `450.09 GB` free.
- **Installed Versions:** `torch==2.5.1+cu121` (SHA-256 verified wheel), `transformers==4.57.1` (matching Kaggle training), `huggingface-hub==0.36.2`, `tokenizers==0.22.2`, `safetensors==0.8.0`, `numpy==2.4.6`, `rapidfuzz==3.14.7`, `pytest==9.2.0`.
- **Compatibility Findings:**
  - `cu121` integrates natively with existing NVIDIA driver `537.70` (`CUDA 12.2` max) with `torch.cuda.is_available() == True`.
  - `pip 24.0` threw `cachecontrol` `PermissionError` on the `2.45 GB` wheel; resolved by downloading via `curl.exe`/HTTP range requests, verifying the official SHA-256 checksum, and installing with `--no-cache-dir`.
  - `results/byt5_short_expanded_v1/local_smoke_test_report.json` captures full CPU and CUDA latency, RAM/VRAM usage, and 100% CPU-vs-CUDA output agreement.
