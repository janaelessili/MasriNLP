# MasriNLP — Reproducibility Guide

This guide specifies how to reproduce MasriNLP inference, unit/integration verification, and locked test evaluations deterministically from scratch.

---

## 1. Environment & Dependency Pinning

- **Python Runtime:** `3.11.9` (`requirements.txt` for portable installs; `requirements-lock.txt` for exact `.venv` pins including `torch==2.5.1+cu121`, `transformers==4.57.1`, `safetensors==0.8.0`, `fastapi==0.167.0`, `scikit-learn==1.9.1`).
- **Node Frontend:** `frontend/package.json` + exact `frontend/package-lock.json` (`react==18.3.1`, `vite==5.4.21`, `vitest==2.1.8`, `typescript==5.7.2`, `recharts==2.15.1`).
- **Zero-Telemetry / Local-Only Model Loading:** Every Python inferencer sets `local_files_only=True` and `trust_remote_code=False`, preventing silent weight drift or remote code execution.

---

## 2. Determinism & Fixed Random Seeds

- **Global Training & Sampling Seed:** `42` across dataset splits (`StratifiedGroupKFold(..., random_state=42)`), bootstrap CIs (`np.random.default_rng(42)`), PyTorch training scripts (`torch.manual_seed(42)`), and PyTorch/Transformers classification training.
- **Greedy Decoding Contract (`ByT5`):** `do_sample=False`, `num_beams=1`, `max_new_tokens=320`, `use_cache=True`, FP32 dtype — empirically verified in Phase 10 with **`24 / 24` (`100%`)** exact character-level and EOS agreement between single-item inference (`batch_size=1`) and batched evaluation (`batch_size=12`).
- **Hardware Parity:** CPU vs. CUDA single-request inference verified on `ByT5`, `SentimentClassifier`, `IntentClassifier`, and `MasriEngine` across Phases 02–10. Note that minor floating-point variations (`~1e-5`) between FP32/FP16 hardware backends cannot be zeroed across GPU generations, while argmax decisions remain deterministic.

---

## 3. Reproducing Phase 09 & Phase 10 Evaluations (Read-Only Over Frozen Splits)

Provided verified model weights ([MODEL_ARTIFACT_MANIFEST.md](MODEL_ARTIFACT_MANIFEST.md)) and frozen test splits exist locally:

```powershell
. .\scripts\activate_env.ps1

# 1. Verify 84 pre-evaluation artifact hashes
python -m scripts.freeze_phase09_protocol

# 2. Verify dataset integrity & zero train/val leakage
python -m scripts.audit_phase09_dataset_integrity

# 3. Stop FastAPI server first so RTX 3060 VRAM is free, then run evaluations:
powershell -ExecutionPolicy Bypass -File scripts\stop_masrinlp.ps1
python -m scripts.eval_phase09_sentiment
python -m scripts.eval_phase09_intent
python -m scripts.eval_phase09_transliteration
python -m scripts.eval_phase09_engine_and_perf
python -m scripts.build_phase09_summary_and_frontend_data

# 4. Run full automated regression suite
python -m pytest -q tests
```

---

## 4. Portable Path & Multi-Directory Compliance

All `src/`, `backend/`, `tests/`, and active `scripts/` resolve paths dynamically via `Path(__file__).resolve().parents[...]` or `$PSScriptRoot` (plus `MASRINLP_ROOT` when activated via `activate_env.ps1`), allowing the project to run cleanly regardless of current working directory or target drive letter.
