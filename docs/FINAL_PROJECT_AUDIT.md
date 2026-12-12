# MasriNLP — Final Comprehensive Project Audit (Phases 01–10)

- **Audit Date (UTC):** `2026-12-12`
- **Project Root:** `F:\MNU\Lvl 400\NLP\MasriNLP`
- **Target GitHub Account:** `janaelessili` *(Approval gate active; zero Git initialization/push performed)*

---

## 1. Phase Completion & Continuity Verification (`Phases 01–10`)

| Phase | Core Deliverables | Integrity Status |
| --- | --- | --- |
| **01–02** | Dataset splits, baseline/BiLSTM/pilot artifacts, cloud `ByT5` completion (`6,206` updates), `src/transliteration/` (`byt5_inferencer.py`) | Intact (`SHA-256` verified) |
| **03** | `src/language_detection/`, `src/code_switching/`, `src/normalization/`, `src/pipeline/`, `demo_masrinlp.py` | Intact & Active (`v2`) |
| **04A–04B** | ASTD leakage-safe splits (`7,979/997/997`), Classical baselines + `AraBERTv02-Twitter` Sentiment (`exp_b_weighted_ce`) | Intact (`SHA-256` verified) |
| **05** | `MASSIVE ar-SA` splits (`11,165/2,033/2,974`), Classical + `AraBERTv02-Twitter` 60-intent classifier | Intact (`SHA-256` verified) |
| **06** | Thread-safe single-pass `MasriEngine` (`schema_version 1.0.0`), `ModelRegistry`, `ResourceManager`, `ScopeEvaluator`, `v2` routing | Intact & Tested |
| **07** | Single-worker FastAPI backend (`11` `/api/v1` endpoints, lazy loads, `4+4` bounded concurrency, OpenAPI export) | Intact & Live |
| **08–08B** | React `18` + TS + Vite SPA (`8` views, EN/AR RTL, Light/Dark), sentiment uncertainty & OOS UI hierarchy, `include_raw=false` speedup | Intact & Updated in Phase 09 |
| **09** | Pre-frozen protocol (`84` files), provenance audit (`5,771` locked test rows), evaluations, Model Laboratory Independent Test section | Audited & Corrected in Phase 10 |
| **10** | Scientific audit, root dependency pins, hardcoded path removal, `.gitkeep` & `.gitignore` hardening, release/license/architecture docs | **Verified** |

---

## 2. Issues Found During Phase 10 Audit & Exact Remediations

1. **Statistical Rounding Truncation (`McNemar p = 0.0`):**
   - *Finding:* `eval_phase09_sentiment.py` (`round(..., 8)`) and `eval_phase09_intent.py` (`round(..., 10)`) rounded survival probabilities `2.0281e-15` (`exp_b` vs. `Logistic Regression`, `chi2=63.0375`) and `4.3489e-12` (`AraBERT` vs. `Logistic Regression` on unseen `n=2,690`, `chi2=47.9605`) down to `0.0`.
   - *Remediation:* Preserved the exact Phase 09 snapshot in [historical_phase09_mcnemar_before_fix.json](../results/release/historical_phase09_mcnemar_before_fix.json), removed decimal truncation in `mcnemar_test()`, added `p_value_scientific` and `log10_p`, recomputed ONLY `paired_significance_mcnemar` directly from the untouched test prediction CSVs, regenerated `final_model_comparison.json`, and updated all Phase 09 Markdown reports.
2. **Transliteration Orientation & Batch Parity Verification:**
   - *Verification:* Audited all `1,800` locked test rows programmatically: `0` source rows contain Arabic script, `1,800 / 1,800` references contain Arabic script, and all `933` rows with source history `arabic_to_franco` plus all `867` `franco_to_arabic` rows are **100% oriented `franco -> arabic`**.
   - *Batch Decoding Parity:* Empirically compared single-item (`batch_size=1`) vs. batched (`batch_size=12`) `ByT5` FP32 decoding across `24` stratified test paragraphs (`12` per source direction): **`24 / 24` (`100%`)** identical prediction text and EOS flags matching the saved CSV.
   - *Metric Cross-Check:* Recomputed CER/WER/EM/EOS and classification metrics from all three CSVs + frontend `finalEvaluationData.json`: **`100%` agreement**.
3. **Hardcoded Paths in Auxiliary Scripts & Caches:**
   - *Finding:* `src/` and `backend/` already used relative path resolution, but `scripts/verify_browser_cdp.mjs`, `verify_phase08b_after.py`, `probe_phase08b_before.py`, `generate_phase08b_manifest.py`, `investigate_phase08b_diagnostics.py`, and `7` recovery strings contained literal `F:\MNU\Lvl 400\NLP\MasriNLP` paths.
   - *Remediation:* Converted all runtime scripts to `Path(__file__).resolve().parents[1]` / `fileURLToPath(import.meta.url)` and relative `.\scripts\activate_env.ps1` instructions (`0` hardcoded path hits remain).
4. **Missing Reproducibility Root Manifests & `.gitkeep` Placeholders:**
   - *Remediation:* Added root [requirements.txt](../requirements.txt) + [requirements-lock.txt](../requirements-lock.txt), created all `6` missing `.gitkeep` files referenced by `.gitignore` (`models/`, `checkpoints/`, `data/{raw,processed,splits,custom}/`), and added `-Device auto|cpu|cuda` + missing-model preflight diagnostics to [start_masrinlp.ps1](../scripts/start_masrinlp.ps1) / [start_backend.ps1](../scripts/start_backend.ps1) / [start_frontend.ps1](../scripts/start_frontend.ps1).
5. **Duplicate Root Notebook & Secrets Audit:**
   - *Finding:* Zero leaked API keys, passwords, GitHub/HF tokens, or private keys across `src/`, `backend/`, `configs/`, `scripts/`, `logs/`, `frontend/src/`, and all `11` notebooks. Found `masrinlp-10b-kaggle-resume-extracted.ipynb` duplicated identically (`00096c92...`) at workspace root and `notebooks/kaggle/`.
   - *Remediation:* Added `/masrinlp-*.ipynb` in `.gitignore` while retaining `notebooks/kaggle/masrinlp-10b-kaggle-resume-extracted.ipynb` without deleting any file on disk.
