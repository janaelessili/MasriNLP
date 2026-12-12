# MasriNLP — Intent Model Comparison & Selection Report (Phase 05)

This report compares all trained classical ML baselines and fine-tuned **AraBERTv02-Twitter** (`arabert_intent_sqrt_inverse_freq`) strictly on the frozen **`2,033`-sample MASSIVE `ar-SA` validation set**, followed by secondary transfer evaluation on our frozen `136`-example Egyptian/Franco/CS dev benchmark. The `2,974`-sample MASSIVE `test.parquet` split remains locked and unaccessed.

---

## 1. Classical 3-Fold Group CV & Validation Comparison (`n = 2,033`)

All classical pipelines were tuned with 3-fold `StratifiedGroupKFold` grouped on `dedup_group_id` inside `train.csv` (`11,165` utterances, fitting TF-IDF strictly per training fold), evaluated on `validation.csv` (`2,033` utterances covering `59 / 60` classes; `audio_volume_other` has `0` official validation samples):

| Model | Selected Config | Val Accuracy | Balanced Acc | Macro F1 (59 Val) | Macro F1 (All 60) | Weighted F1 | Top-3 Acc | Train (s) | Single Latency (ms) | Size (MB) | Score Type |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Majority Baseline | `dummy_most_frequent` | `0.0644` | `0.0169` | `0.0021` | `0.0020` | `0.0078` | `0.1082` | `0.001` | `0.12` | `0.001` | `predict_proba` |
| Multinomial NB | `nb_word_char_a0.1` | `0.7723` | `0.6869` | `0.7026` | `0.6909` | `0.7649` | `0.9120` | `0.46` | `12.74` | `3.07` | `predict_proba` |
| Linear SVM | `svm_word_char_C0.5_none` | `0.7841` | `0.7367` | `0.7545` | `0.7419` | `0.7814` | `0.9011` | `1.15` | `2.31` | `6.22` | `decision_function` |
| **Logistic Regression** *(Selected Classical)* | `lr_word_char_C3.0_balanced` | `0.7865` | `0.7653` | **`0.7698`** | **`0.7570`** | `0.7888` | `0.9183` | `12.85` | **`2.30`** | `13.34` | `predict_proba` |
| **AraBERTv02-Twitter** *(Selected Overall)* | `arabert_sqrt_inverse_freq_ep5` | **`0.8219`** | **`0.7826`** | `0.7687` | `0.7559` | **`0.8184`** | **`0.9341`** | `642.87` | `5.63` *(CUDA)* | `518.40` | `softmax_probability` |

Source artifacts: [model_comparison.csv](../results/intent/model_comparison.csv), [classical_vs_arabert_intent.png](../reports/intent/classical_vs_arabert_intent.png), [classical_intent_comparison.png](../reports/intent/classical_intent_comparison.png).

### Per-Scenario Highlights (`validation.csv`, AraBERT)
Across the `18` MASSIVE domains ([validation_metrics.json](../models/intent/arabert_intent/validation_metrics.json)):
- **Strongest Domains (`>= 90%` Accuracy):** `weather` **`97.62%`** (`n=126`), `datetime` **`97.26%`** (`n=73`), `audio` **`94.29%`** (`n=35`), `cooking` **`93.02%`** (`n=43`), `alarm` **`92.19%`** (`n=64`), `news` **`90.24%`** (`n=82`).
- **Mid-Range Domains (`75%–89%`):** `lists` `88.39%` (`n=112`), `email` `87.26%` (`n=157`), `recommendation` `85.51%` (`n=69`), `qa` `83.18%` (`n=214`), `iot` `82.20%` (`n=118`), `calendar` `81.07%` (`n=280`), `play` `79.23%` (`n=260`), `social` `77.94%` (`n=68`), `takeaway` `75.00%` (`n=44`), `transport` `74.55%` (`n=110`).
- **Weakest Domains:** `music` `69.64%` (`n=56`) and catch-all `general` **`50.00%`** (`n=122`, where `general_quirky` is `0.4809` F1).

---

## 2. Final Auto-Selection Justification (Validation Evidence Only)

Examining strictly `validation.csv` evidence (`n = 2,033`):
- **Accuracy:** AraBERT achieves **`82.19%`** vs. Logistic Regression `78.65%` (**`+3.54 percentage points`**, eliminating `72` validation errors).
- **Weighted F1:** AraBERT achieves **`0.8184`** vs. `0.7888` (**`+0.0295`**).
- **Balanced Accuracy (Macro Recall):** AraBERT achieves **`78.26%`** vs. `76.53%` (**`+1.73 points`**).
- **Top-3 Accuracy:** AraBERT achieves **`93.41%`** vs. `91.83%` (**`+1.58 points`**).
- **Macro F1 Nuance:** Unweighted Macro F1 across `59` validation classes is effectively tied (`0.7687` AraBERT vs. `0.7698` Logistic Regression — `-0.0011` difference caused entirely by tiny 2-sample `music_dislikeness` scoring `0.0` F1 on validation).

Accordingly, [resolve_auto_intent_policy()](../src/intent/intent_classifier.py) selects **`models/intent/arabert_intent/`** as the default `backend="auto"` classifier while explicitly preserving **`models/intent/selected_classical/`** (`lr_word_char_C3.0_balanced`) for ultra-low-latency CPU inference (`2.30 ms`, `13.34 MB`).

---

## 3. Authored Egyptian Arabic, Franco & CS Dev Benchmark (`n = 136`, Non-Test Diagnostic)

Evaluated using frozen [phase05_intent_dev_benchmark.json](../data/custom/phase05_intent_dev_benchmark.json) (`SHA-256 14466cac...`; [franco_and_cs_dev_evaluation.json](../results/intent/franco_and_cs_dev_evaluation.json)):

### In-Scope Official Intent Performance (`n = 88` across `41` Intents)
| Input Mode | Support | Classical LR Top-1 Acc | AraBERT Top-1 Acc | AraBERT Top-3 Acc | AraBERT Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `arabic` (Egyptian colloquial) | `30` | `86.67%` | **`86.67%`** | **`96.67%`** | `6.79` |
| `franco` (Via ByT5) | `24` | `62.50%` | **`70.83%`** | **`91.67%`** | `299.48` |
| `arabic_english` | `16` | `62.50%` | **`68.75%`** | **`87.50%`** | `114.53` |
| `franco_english` | `18` | `22.22%` | `22.22%` | `38.89%` | `200.51` |
| **Overall In-Scope (`n = 88`)** | `88` | `62.50%` *(MF1 `0.5926`)* | **`65.91%`** *(MF1 `0.6151`)* | **`81.82%`** | `145.83` |

### Parallel Egyptian Arabic ↔ Franco Consistency (`24` Pairs)
- **Exact Prediction Agreement:** AraBERT `19 / 24` (**`79.17%`**) vs. Classical LR `17 / 24` (`70.83%`).
- **Outcome Breakdown (AraBERT):** **`17 / 24` (`70.83%`) both correct**, `5` Arabic-only correct, `0` Franco-only correct, `2` both wrong (vs. `15 / 24` both correct for Classical LR).

*Disclosure:* Authored dev metrics quantify cross-dialect and upstream pipeline behavior cleanly but do not prove generalization to unrestricted real-world Egyptian user logs.

---

## 4. Unknown-Intent Calibration & Closed-Set Audit

Threshold sweep over `results/intent/validation_predictions.csv` ([unknown_intent_calibration.json](../results/intent/unknown_intent_calibration.json)) selected uncalibrated softmax threshold `0.40` + top-2 margin `0.10`:
- **MASSIVE Validation Effect:** Retains **`92.23%` coverage** (`1,875 / 2,033`), lifts selective accuracy from **`82.19% -> 86.88%`**, and captures **`32.04%`** of validation misclassifications (`116 / 362`) while rejecting only `2.51%` of correct predictions.
- **Honest Out-of-Scope Rejection Limits (`n = 48` Special Dev Items):**
  - `ambiguous` (`n=12`): `50.0%` flagged uncertain/ambiguous (`6/12`), `50.0%` false-confident.
  - `out_of_domain` (`n=8`, banking/medical/code/tax): `25.0%` flagged (`2/8`), **`75.0%` false-confident**.
  - `negated_non_action` (`n=8`, negative complaints explicitly declining queries): `25.0%` flagged (`2/8`), **`75.0%` false-confident**.
  - `non_actionable_chat` (`n=8`): `25.0%` flagged, though `7/8` mapped cleanly to MASSIVE's `general_greet` / `general_quirky`.
  - `multi_intent` (`n=12`): `100%` (`12/12`) surfaced one valid sub-intent at Top-1 (`5/12` surfaced **both** in Top-3), with `91.67%` marked `confident` because softmax spikes on a dominant clause.

Chart: [egyptian_franco_dev_comparison.png](../reports/intent/egyptian_franco_dev_comparison.png).
