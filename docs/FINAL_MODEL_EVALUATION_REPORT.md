# MasriNLP — Final Independent Model Evaluation Report (Phase 09)

- **Evaluation Date (UTC):** `2026-12-12`
- **Protocol & Pre-Registration:** [FINAL_EVALUATION_PROTOCOL.md](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/docs/FINAL_EVALUATION_PROTOCOL.md) & [frozen_artifact_manifest.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/frozen_artifact_manifest.json)
- **Total Verified Locked Test Samples:** **`5,771`** (`1,800` Transliteration + `997` ASTD Sentiment + `2,974` MASSIVE Intent)
- **Verification of Zero Post-Freeze Drift:** **`84 / 84`** frozen model, config, and locked test split SHA-256 checksums re-verified unchanged after all evaluation runs.

---

## 1. Executive Summary Across All Three Tasks

| Task | Dataset & Test Size | Leakage Audit | Frozen Selected System | Historical Validation | Independent Test Result |
| --- | --- | --- | --- | --- | --- |
| **Franco -> Egyptian Arabic** | `Egyptian-SFT-Mixture` (`n = 1,800` paragraphs, min `44` words) | **`0`** overlaps (`30/30` checks) | `ByT5-small Expanded` + **Chunked `Enhanced Pipeline v2`** | `9.49%` CER *(short `n=1,692` val)* | **`30.50%` CER** *(Norm)* / **`29.63%` CER** *(CS raw-norm)* vs `56.14%` single-pass `ByT5` & `36.46%` rule-based |
| **Sentiment Analysis (4-Class)** | `ASTD` (`n = 997`; `OBJ=667`, `NEG=168`, `MIXED=83`, `POS=79`) | **`0`** overlaps (`14/14` checks) | `AraBERTv02-Twitter Weighted CE` (`exp_b`, `ep 2`) | `73.72%` Acc / `60.59%` Macro F1 (`n=997`) | **`72.12%` Acc** `[69.25, 74.81]`, **`58.51%` Macro F1**, `40.00%` MIXED F1, `ECE 0.0495`; **`76.10%` accepted Acc** at `88.97%` coverage |
| **Intent Classification (60-Class)** | `MASSIVE ar-SA` (`n = 2,974`, `59` test classes; `2,690` clean unseen + `284` norm overlaps) | `0` IDs; **`284` official norm overlaps** disclosed | `AraBERTv02-Twitter Intent` (`sqrt_inv_freq`, `ep 5`) | `82.19%` Acc / `76.87%` MF1_59 (`n=2,033`) | **`82.55%` Top-1** *(All `2,974`)* / **`82.08%`** *(Unseen `2,690`)*, **`94.05%` Top-3**, **`77.34%` MF1 (59)** / `76.05%` (60) |
| **Unified Engine (`RTX 3060`)** | Mixed AR / Franco / CS live requests + `24`-item challenge | Strictly disjoint | `MasriEngine v1.0.0` (`improved` + `CUDA`) | `11.33 ms` AR warm (Phase 06) | **`11.42 ms` AR** / **`177.66 ms` Franco CS**, `2,232.92 MiB` VRAM, **`40/40`** protected tokens (`100%`), `8/8` actionable challenge intents |

---

## 2. Detailed Synthesis & Scientific Interpretation

1. **Why Chunked `Enhanced Pipeline v2` Is Essential for Deployment (`-25.64` CER pts vs. Unchunked `ByT5`):**
   Auditing `data/splits/test.csv` explained a crucial deployment phenomenon that short-text validation (`n=1,692`, `<=20` words) alone could not surface: the locked `1,800`-row test split consists exclusively of long paragraphs (`44`–`118` words). Single-pass `ByT5` trained on `<=20`-word examples stops cleanly in only `39.22%` of paragraphs (`312,817` deletions, `56.14%` CER). Applying frozen `Enhanced Pipeline v2`'s `180`-character clause chunking + code-switching spans restores output length (`1.039` len ratio) and drops CER to `30.50%` (and `29.63%` pre-display-normalization), beating Rule-Based (`36.46%` CER / `99.39%` WER), Seq2Seq LSTM (`94.01%` CER / `125.44%` WER), and `ByT5 Pilot` (`68.06%` CER / `82.55%` WER).
2. **Calibration and Selective Abstention Outweigh Raw Accuracy Alone in Sentiment (`p = 2.0281e-15` vs. Classical ML):**
   On `n=997` locked ASTD tweets, weighted AraBERT (`exp_b`) strongly outperforms selected Logistic Regression (`72.12%` vs. `59.68%` Acc; `58.51%` vs. `43.47%` Macro F1; McNemar `p = 2.0281e-15`, corrected from 8-decimal rounding `0.0`) and Linear SVM (`68.30%` Acc / `45.42%` Macro F1; McNemar `p = 1.1430e-02`). While unweighted checkpoint `exp_a` reached `73.42%` test Acc / `59.53%` Macro F1 (`p = 1.4856e-01` vs. `exp_b`), `exp_b` achieves nearly `3x` better calibration (`ECE = 0.0495` vs. `0.1321`, further reaching `0.0406` under frozen `T=1.063`) and slightly higher balanced accuracy (`60.49%` vs. `59.94%`). Applying the untouched Phase 08B uncertainty filter (`0.50/0.12`) lifts accepted accuracy from `72.12%` to **`76.10%`** across `88.97%` coverage, abstaining on `27.71%` of `MIXED` items where subjective ambiguity peaks (`MIXED F1 = 40.00%`).
3. **Genuine Unseen Intent Generalization Verified Under Explicit Overlap Audit (`82.08%` Unseen Top-1, `p = 4.3489e-12` vs. LogReg):**
   Even after isolating and stripping all `284` official train/validation normalized-utterance overlaps from `test.parquet`, AraBERT retains **`82.08%` Top-1 (`93.64%` Top-3, `75.97%` MF1_59)** on the `2,690` strictly unseen clean utterances — compared to `77.03%` Logistic Regression (`p = 4.3489e-12`, corrected from 10-decimal rounding `0.0`) and `78.22%` Linear SVM (`p = 1.0953e-06` overall, `p = 8.5987e-11` for AraBERT vs. LogReg on all `2,974`). In addition, frozen `ScopeEvaluator` falsely triggers `possible_out_of_scope` on only `1 / 2,974` (`0.03%`) valid MASSIVE test queries.

---

## 3. Genuine Limitations & Phase 10 Recommendations

- **Dialect & Domain Mismatches:** MASSIVE `ar-SA` represents Saudi MSA assistant commands rather than Egyptian dialect, and ASTD reflects 2014–2015 political Twitter sentiment rather than modern e-commerce reviews (`MIXED F1 = 40.00%`). Future data curation should collect annotated Egyptian colloquial intent and multi-polarity review corpora.
- **Un-digitized Franco & Proper Names:** Words without Arabizi digits or dictionary coverage (`Hossam`, `henak`, `katabna`) can remain in Latin when surrounding context lacks Arabizi density, and occasional chunk repetitions occurred in long paragraphs (`efc_14356`).
- **Heuristic Scope/OOD Coverage:** Frozen regex rules in `ScopeEvaluator` had `0.03%` false rejection on valid MASSIVE queries, yet missed unseen paraphrased medical (`ch_18`), credit-card transfer (`ch_17`), and negated second-person imperative (`ch_15`) out-of-scope prompts. Replacing regex rules with a lightweight trained binary/multi-label OOD + multi-intent classifier is the primary architectural upgrade for future iterations.

---

## 4. Companion Reports & Data Artifacts

- [FINAL_EVALUATION_PROTOCOL.md](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/docs/FINAL_EVALUATION_PROTOCOL.md)
- [FINAL_TRANSLITERATION_EVALUATION.md](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/docs/FINAL_TRANSLITERATION_EVALUATION.md)
- [FINAL_SENTIMENT_EVALUATION.md](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/docs/FINAL_SENTIMENT_EVALUATION.md)
- [FINAL_INTENT_EVALUATION.md](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/docs/FINAL_INTENT_EVALUATION.md)
- [FINAL_ENGINE_EVALUATION.md](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/docs/FINAL_ENGINE_EVALUATION.md)
- [FINAL_ERROR_ANALYSIS.md](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/docs/FINAL_ERROR_ANALYSIS.md)
- Consolidated JSON: [final_model_comparison.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/final_model_comparison.json) | Audit JSON: [dataset_integrity_audit.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/dataset_integrity_audit.json)
