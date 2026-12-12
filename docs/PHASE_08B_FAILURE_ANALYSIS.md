# MasriNLP — Phase 08B Failure Analysis & Residual Limitations

Phase 08B resolved presentation hierarchies, misleading token warnings, Arabic RTL coverage, browser spellcheck friction, Arabizi `-eer` English misclassification, redundant double-pass `ByT5` latency, and silent overconfident sentiment errors. However, under Phase 08B's strict **"no model retraining, no LLM API substitution, and no hardcoded benchmark overrides"** policy, several underlying NLP and operational limitations remain and are explicitly documented below.

---

## 1. Transliteration Limitations (ByT5 without Retraining)

- **Code-Switching Context Starvation + Unseen Imperative Verbs (`zabat` -> `زبات`):**
  - Input: `"zabat el alarm el sa3a 8"` → `"زبات الـ alarm الساعة 8"` (vs. `"ظبط المنابيه الساعة 8"` when given `"zabat el monabeh el sa3a 8"`).
  - Input: `"zabot el alarm el sa3a 8"` → `"زبوط الـ alarm الساعة 8"`.
  - Input: `"zabbat el alarm el sa3a 8"` → `"زبات الـ alarm الساعة 8"`.
  - Root Cause: Segmenting around protected English words passes `zabat` as an isolated single-word chunk to `ByT5`, which was fine-tuned on sentence-length `transliteration_efc` pairs without focused imperative+loanword Egyptian training pairs. Zero weights were retrained and zero dictionary cheat patches were applied.

---

## 2. Sentiment Classification Limitations (`MIXED` & Contrastive Discourse)

- **`MIXED` Class Weakness on Product Reviews & Contrast Structures:**
  - On ASTD validation (`n = 997`), `exp_b_weighted_arabert` achieves `0.4581` `MIXED` F1 (`41/83` recall; `28` `MIXED` samples misclassified as `OBJECTIVE` and `12` as `NEGATIVE`).
  - On 30 Phase 08B focused dev probes (`data/custom/phase08b_sentiment_dev_probes.json`), `exp_b` achieves only `6.67%` (`1/15`) `MIXED` recall (`8` predicted `OBJECTIVE`, including `"الموبايل حلو بس البطارية ضعيفة"` at `OBJECTIVE 27.10%` vs `NEGATIVE 26.35%` vs `MIXED 24.99%`).
  - **What Phase 08B Mitigated:** `assess_sentiment_uncertainty` flags `prediction_status = "uncertain"` (`top1 < 0.50` or `margin < 0.12`), surfacing an explicit amber advisory (`"Uncertain Polarity"`) and rejecting `60.0%` (`9/15`) of difficult `MIXED` dev probes instead of presenting `OBJECTIVE` with false authority. Selective abstention improves accepted accuracy (`73.72% -> 76.80%` raw at `87.76%` coverage on `n=997`), but does **not** fix the underlying model's `MIXED` confusion — `191`–`203` accepted validation items remain misclassified (`19.16%`–`20.36%`).

---

## 3. Cross-Script & Dialect Error Propagation in Intent Recognition

- **Accuracy Degradation Across Code-Switched Franco Prompts (`n = 40` parallel benchmark):**
  - Pure Arabic Top-1: **`100.0%`** (`Macro F1 1.0000`, mean score `0.8987`)
  - Pure Franco Top-1: **`90.0%`** (`Macro F1 0.8889`, mean score `0.7553`)
  - Mixed Arabic + English Top-1: **`70.0%`** (`Top-3 80.0%`, `Macro F1 0.6667`, mean score `0.7073`)
  - Mixed Franco + English Top-1: **`50.0%`** (`Top-3 80.0%`, `Macro F1 0.3852`, mean score `0.5676`; `4` false acceptances, `3` false rejections)
- **Compounding Mechanisms:**
  1. Preserved English assistant nouns (`alarm`, `lights`, `volume`, `milk`) create domain shift relative to `MASSIVE ar-SA` (Saudi/MSA Arabic training sentences without Latin nouns).
  2. ByT5 spelling errors (`zabat` -> `زبات`) cut AraBERT softmax confidence (`0.8340 -> 0.3444` on `alarm_set`), tripping uncertainty abstention cleanly when severe, though partially confident misclassifications (`lists_createoradd` -> `play_music` `0.6300` on `"ضيف milk للـ shopping list"`) still produce `4` false acceptances in mixed mode.
  3. One official MASSIVE intent remains unsupported in `MASSIVE ar-SA` validation (`n = 2,033`, `59/60` represented classes).
  4. Out-of-scope detection (`ScopeEvaluator`) uses interpretable lexical/domain heuristics (`ood_banking_or_tax`, negation patterns) rather than open-world OOD representation learning, and therefore only catches explicitly modeled OOD/negation signatures.

---

## 4. Operational Constraint: 6 GiB Windows WDDM Single-Process CUDA Residency

- **Verified Multi-Process VRAM Contention Behavior:**
  - All three neural models load smoothly **together inside one process** (`2,199.50 MiB` CUDA allocated / `2,380.0 MiB` reserved out of `6,143.5 MiB` total VRAM in the live FastAPI worker).
  - Running a *second* full CUDA test process (`pytest`) **concurrently** while the live FastAPI CUDA daemon already holds `~2.38 GiB` CUDA memory alongside Windows WDDM desktop allocations exhausted remaining free VRAM during multi-model GPU parity tests (`RuntimeError: Insufficient free CUDA VRAM (0.0 MiB < 700.0 MiB required)` on `TransformerIntentClassifier`), causing 3 CUDA tests (`test_phase05_intent.py::test_cuda_parity_franco_code_switching_and_vram_fallback`, `test_phase06_engine.py::test_real_cuda_engine_parity_and_vram`, `test_phase07_backend.py::test_concurrent_requests_and_real_cuda_api_parity`) to fail until the duplicate daemon released VRAM.
  - Once the live backend was temporarily stopped (`6,009 MiB` free VRAM reported by `nvidia-smi`), all `59/59` Python tests passed in `191.83s`, after which the FastAPI backend was cleanly restarted (`PID=22252`). Production deployment must retain single-worker GPU execution (`--workers 1`) and shut down redundant GPU processes on 6 GiB cards before launching secondary CUDA test suites.
