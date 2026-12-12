# MasriNLP — Phase 06 Reliability & Before/After Evaluation Report

## 1. Training-Inference Preprocessing & Auto-Selection Audit

Verification script: [scripts/audit_phase06_prerequisites.py](../scripts/audit_phase06_prerequisites.py) | Output: [results/engine/preprocessing_and_policy_audit.json](../results/engine/preprocessing_and_policy_audit.json).

- **MASSIVE `ar-SA` URL-Masking Consistency:** Audited all `11,165` training rows and `2,033` validation rows. **Zero** (`0 / 11,165` train, `0 / 2,033` val) texts changed after the Phase 05 URL-masking normalization fix. All serialized classical pipelines (`majority_baseline`, `naive_bayes`, `logistic_regression`, `linear_svm`, `selected_classical`) reproduced their exact Phase 05 saved Accuracy, Macro F1, and Weighted F1 with `diff_prediction_count = 0` (`accuracy_delta = 0.0`, `macro_f1_delta = 0.0`).
- **Sentiment Classical Consistency:** Verified `saved_accuracy = live_accuracy = 0.597793` and `saved_macro_f1 = live_macro_f1 = 0.437760`.
- **Intent `auto` Selection Policy Trade-off:** Explicitly documented why `resolve_auto_intent_policy()` picks `AraBERTv02-Twitter` (`arabert_intent_sqrt_inverse_freq`): `Logistic Regression` (`lr_word_char_C3.0_balanced`) held a tiny `0.001085` lead on unweighted 59-class validation Macro F1 (`0.769822` vs. `0.768737`), whereas AraBERT outperformed substantially on Accuracy (`0.821938` vs. `0.786522`, `+3.54%`), Weighted F1 (`0.818364` vs. `0.788820`), Balanced Accuracy (`0.782581` vs. `0.765300`), and Top-3 Accuracy (`0.934088` vs. `0.918347`). Both classifiers remain available via explicit `backend="transformer" | "classical" | "auto"`.
- **MASSIVE Raw Count Clarification:** Verified `11,514 + 2,033 + 2,974 = 16,521` raw utterances across official MASSIVE `ar-SA` documentation.
- **Locked Test Sets & Integrity:** All 19 baseline weights, frozen dev sets, and locked test sets (`sentiment/test.csv`, `intent/test.parquet`, absent local transliteration test set) remained untouched (`results/engine/baseline_snapshot.json`).

---

## 2. Before vs. After Results on Untouched Existing Benchmarks

Measured identically on CUDA in [results/engine/before_after_existing_benchmarks.json](../results/engine/before_after_existing_benchmarks.json) comparing `pipeline_profile="legacy"` (`v1`) vs. `pipeline_profile="improved"` (`v2`):

### A. Phase 03 Language Processing & Code-Switching Benchmark (`92` items, `539` aligned tokens)

| Metric | Legacy (`v1`) | Improved (`v2`) | Delta |
| --- | ---: | ---: | ---: |
| Token Language Detection Accuracy (`539` tokens) | `97.22%` (`0.972171`) | **`99.81%`** (`0.998145`) | **`+2.59 pts`** |
| Sentence Language Accuracy (`92` items) | `96.74%` (`0.967391`) | **`100.00%`** (`1.000000`) | **`+3.26 pts`** |
| Model Routing Accuracy (`92` items) | `95.65%` (`0.956522`) | **`98.91%`** (`0.989130`) | **`+3.26 pts`** |
| English Token Preservation (`125` tokens) | `96.00%` (`120/125`) | **`100.00%`** (`125/125`) | **`+4.00 pts`** |
| Structured Token Preservation | `100.00%` | `100.00%` | `0.00` |
| Enhanced Pipeline CER | `2.82%` (`0.028181`) | **`0.88%`** (`0.008807`) | **`-1.94 pts`** |
| Enhanced Pipeline WER | `6.89%` (`0.068884`) | **`3.56%`** (`0.035629`) | **`-3.33 pts`** |
| Enhanced Pipeline Exact Match | `76.19%` (`0.761905`) | **`85.71%`** (`0.857143`) | **`+9.52 pts`** |

Observed improvements across `14` changed outputs include preserving `Friday`, `tonight`, `coffee`, `delay`, `results` (`cs_afe_10`: `على الدلاي ده` → `على الـ delay ده` without loading ByT5), resolving ambiguous `tamam` → `تمام` (`cs_afe_05`) and `men` → `من` (`cs_afe_02`), and keeping single-letter proclitic tatweels (`لـ ahmed` in `cs_afe_03`).

### B. Phase 04A Sentiment Benchmark (`96` items, `16` parallel pairs, `sha256: e70bde59...`)

| Metric | Legacy (`v1`) | Improved (`v2`) | Delta |
| --- | ---: | ---: | ---: |
| Accuracy (`96` items) | `76.04%` (`0.760417`) | `76.04%` (`0.760417`) | `0.00` |
| Macro F1 | `0.7395` | `0.7382` | `-0.0014` |
| Arabic / Franco / AR-EN / FR-EN Acc | `81.25 / 81.25 / 62.50 / 68.75%` | `81.25 / 81.25 / 62.50 / 68.75%` | `0.00` |
| Arabic–Franco Agreement (`16` pairs) | `93.75%` (`12/16` both ok) | `87.50%` (`12/16` both ok) | `-6.25 pts` |

*Finding:* Conservative uncertainty preservation occasionally leaves OOV Franco tokens (e.g., `haykoon yoom`, `zamayly henak`) untransliterated (`ambiguous`/`english` safety boundary), slightly changing AraBERT's processed strings (`sent_dev_092`, `sent_dev_094`) without degrading overall accuracy.

### C. Phase 05 Intent Benchmark (`136` items = `88` in-scope + `48` special, `sha256: 14466cac...`)

| Metric | Legacy (`v1`) | Improved (`v2`) | Delta |
| --- | ---: | ---: | ---: |
| In-Scope Intent Accuracy (`88` items) | `65.91%` (`0.659091`) | **`70.45%`** (`0.704545`) | **`+4.55 pts`** |
| In-Scope Macro F1 | `0.6151` | **`0.6510`** | **`+0.0359`** |
| In-Scope Top-3 Accuracy | `81.82%` | **`82.95%`** | **`+1.14 pts`** |
| **`franco_english` Intent Accuracy (`18` items)** | `22.22%` (`0.222222`) | **`38.89%`** (`0.388889`) | **`+16.67 pts`** |
| `franco` Intent Accuracy (`24` items) | `70.83%` | **`75.00%`** | **`+4.17 pts`** |
| Arabic–Franco Pair Agreement (`24` pairs) | `79.17%` (`17/24` both ok) | **`83.33%`** (`18/24` both ok) | **`+4.17 pts`** |
| Special Cases (`48` items) False Acceptance Rate | `72.92%` (`35/48` accepted) | **`0.00%`** (`48/48` flagged) | **`-72.92 pts`** |
| In-Scope False Rejection Rate (`88` items) | `13.64%` (`12/88`) | `15.91%` (`14/88`) | `+2.27 pts` |

Preserved English keywords and expanded proclitics directly rescued previously failing Franco-English commands (`int_dev_066`: `social_query -> email_query`; `int_dev_068`: `play_radio -> alarm_set`; `int_dev_070`: `play_radio -> iot_hue_lightup`; `int_dev_038`: `calendar_set -> transport_taxi`), while `ScopeEvaluator` eliminated false actionable acceptance across all 48 Phase 05 special cases (`negated_non_action`, `ambiguous`, `multi_intent`, `out_of_domain`, `non_actionable_chat`) with only `+2.27%` (`+2` items) additional caution on in-scope commands.

---

## 3. Fresh Disjoint Phase 06 Evaluation Benchmark (`64` examples)

Frozen before evaluation (`data/custom/phase06_eval_benchmark.json`, `sha256: a7b6b97fdfb29ed98a9f64e1daa71743fd3cb6ad613eb8f39381b734c97365fc`). **Disclosure:** All 64 examples are newly authored agent benchmark cases verified 100% disjoint from Phases 03/04A/05 and locked test sets; they measure system reliability on challenging edge cases and do not substitute for naturally sampled human user logs. No code edits were made after running this evaluation ([results/engine/phase06_fresh_eval_results.json](../results/engine/phase06_fresh_eval_results.json)).

| Metric | Legacy (`v1`, CUDA) | Improved (`v2`, CUDA) | Delta |
| --- | ---: | ---: | ---: |
| Sentence Language Accuracy (`64`) | `46.88%` | **`64.06%`** | **`+17.19 pts`** |
| Model Routing Accuracy (`64`) | `89.06%` | **`98.44%`** | **`+9.38 pts`** |
| **English Token Preservation (`135` tokens)** | `77.78%` (`105/135`) | **`98.52%`** (`133/135`) | **`+20.74 pts`** |
| Structured Token Preservation | `100.00%` | `100.00%` | `0.00` |
| **NFD & Mixed Character Offset Invariance Errors** | `28` errors | **`0` errors** | **`-100%`** |
| Sentiment Accuracy / Macro F1 (`63` labeled) | `80.95% / 0.5345` | **`82.54% / 0.5528`** | **`+1.59 pts / +0.0183`** |
| Intent In-Scope Accuracy / Macro F1 (`28`) | `60.71% / 0.4955` | **`67.86% / 0.5867`** | **`+7.14 pts / +0.0912`** |
| Intent Top-3 Accuracy (`28`) | `78.57%` | **`82.14%`** | **`+3.57 pts`** |
| `franco_english` Intent Accuracy (`10`) | `50.00%` | **`60.00%`** | **`+10.00 pts`** |
| In-Scope False Rejection Rate (`28`) | `32.14%` | **`25.00%`** | **`-7.14 pts`** |
| Special Cases (`35`) False Acceptance Rate | `20.00%` | `20.00%` | `0.00` |
| **CPU vs. CUDA `improved` Agreement (`64` items)** | — | **`100.00%` (`64/64` text, sent, intent)** | Exact parity |
