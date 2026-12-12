# MasriNLP — Final Independent Sentiment Analysis Evaluation (`n = 997`)

- **Dataset:** ASTD (Arabic Sentiment Tweets Dataset, GPL-2.0), frozen split [data/splits/sentiment/test.csv](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/data/splits/sentiment/test.csv)
- **Locked Test Size:** `997` tweets (`POSITIVE=79`, `NEGATIVE=168`, `MIXED=83` [raw `NEUTRAL`], `OBJECTIVE=667`)
- **Primary Artifacts:** [sentiment_test_metrics.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/sentiment_test_metrics.json), [sentiment_reliability_metrics.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/sentiment_reliability_metrics.json), [sentiment_test_predictions.csv](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/sentiment_test_predictions.csv)
- **Train/Validation Leakage:** **`0`** across all `14` exact, `group_id`, `raw_row_id`, basic/aggressive normalized, content, and 8-shingle keys.

> **Semantic & Domain Caveat:** In ASTD (Nabil et al., EMNLP 2015), raw `NEUTRAL` denotes subjective **mixed** tweets (`832` total). `MIXED` is preserved separately from `OBJECTIVE`. ASTD is heavily imbalanced (`66.9%` `OBJECTIVE`) and dominated by 2014–2015 political/news discourse, often containing noisy human annotations on neutral headlines/event announcements.

---

## 1. Frozen Model Comparison on Locked Test (`n = 997`)

| Model | Accuracy (95% Wilson CI) ↑ | Balanced Acc ↑ | Macro F1 ↑ | Weighted F1 ↑ | MIXED F1 ↑ | ECE (10 bins) ↓ | NLL ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `majority_baseline` | `66.90%` `[63.92, 69.75]` | `25.00%` | `20.04%` | `53.63%` | `0.00%` | `0.3310` | `9.1457` |
| `naive_bayes` | `59.28%` `[56.20, 62.29]` | `46.21%` | `43.55%` | `61.29%` | `23.47%` | `0.2082` | `1.4043` |
| `logistic_regression` *(Sel. Classical)* | `59.68%` `[56.60, 62.68]` | `45.74%` | `43.47%` | `61.59%` | `20.41%` | `0.1029` | `1.0140` |
| `linear_svm` | `68.30%` `[65.35, 71.12]` | `43.65%` | `45.42%` | `66.46%` | `20.90%` | N/A *(Margin)* | N/A |
| `exp_a_standard_ce` *(Unweighted)* | **`73.42%`** `[70.59, 76.07]` | `59.94%` | **`59.53%`** | **`73.33%`** | **`40.00%`** | `0.1321` | `0.8096` |
| **`exp_b_weighted_ce_selected`** | `72.12%` `[69.25, 74.81]` | **`60.49%`** | `58.51%` | `72.44%` | **`40.00%`** | **`0.0495`** | **`0.7361`** |

- **OOF Temperature Scaling Check (`T = 1.063`, fit strictly on Phase 08B validation):** Reduces ECE from `0.0495` to `0.0406` and NLL from `0.7361` to `0.7314` (`Brier = 0.3912`), without altering top-1 predictions.
- **Paired McNemar Significance Tests (`exp_b_weighted_ce_selected`):**
  - vs. `logistic_regression`: `n10 = 182`, `n01 = 58`, `chi2 = 63.0375`, **`p = 2.0281e-15`** (`log10(p) = -14.6929`, *corrected in Phase 10 from prior 8-decimal rounding `0.0`*).
  - vs. `linear_svm`: `n10 = 126`, `n01 = 88`, `chi2 = 6.3972`, **`p = 1.1430e-02`** (`0.011430`).
  - vs. `exp_a_standard_ce`: `n10 = 28`, `n01 = 41`, `chi2 = 2.0870`, `p = 1.4856e-01` (`0.148562`) *(no statistically significant difference in raw accuracy; `exp_b` trades `1.30` accuracy pts for `+0.55` balanced accuracy and substantially better probability calibration: ECE `0.0495` vs. `0.1321`)*.

---

## 2. Per-Class Metrics & Confusion Matrix (`exp_b_weighted_ce_selected`)

| Class | Support | Precision ↑ | Recall ↑ | F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| `POSITIVE` | `79` | `42.15%` | `64.56%` | `51.00%` |
| `NEGATIVE` | `168` | `62.89%` | `59.52%` | `61.16%` |
| `MIXED` | `83` | `43.06%` | `37.35%` | **`40.00%`** |
| `OBJECTIVE` | `667` | `83.26%` | `80.51%` | `81.86%` |

Test Confusion Matrix (`True \ Pred`):

| True \ Pred | `POSITIVE` | `NEGATIVE` | `MIXED` | `OBJECTIVE` |
| --- | ---: | ---: | ---: | ---: |
| **`POSITIVE` (`79`)** | **51** | 1 | 2 | 25 |
| **`NEGATIVE` (`168`)** | 5 | **100** | 13 | 50 |
| **`MIXED` (`83`)** | 8 | 11 | **31** | 33 |
| **`OBJECTIVE` (`667`)** | 57 | 47 | 26 | **537** |

---

## 3. Subgroup Breakdown (`exp_b_weighted_ce_selected`)

| Subgroup | `n` | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Contains Negation (`has_negation=True`) | `187` | `61.50%` | `55.90%` |
| Contains Contrast (`has_contrast=True`) | `39` | `53.85%` | `44.36%` |
| Retweets (`is_rt=True`) | `14` | `85.71%` | `23.08%` |
| Contains Emojis (`has_emoji=True`) | `9` | `77.78%` | `57.50%` |

---

## 4. Frozen Uncertainty Policy Evaluation (`min_max_prob=0.50`, `min_margin=0.12`)

Under the unmodified Phase 08B uncertainty policy evaluated on all `997` locked test samples:

| Metric | Raw Softmax (`exp_b`) | With Validation OOF `T=1.063` |
| --- | ---: | ---: |
| **Full Test Accuracy (`n=997`, no abstention gain)** | `72.12%` (`719/997`) | `72.12%` |
| **Coverage (Accepted Predictions)** | **`88.97%`** (`887/997`) | `88.26%` (`880/997`) |
| **Uncertain Rejection Rate** | `11.03%` (`110/997`) | `11.74%` (`117/997`) |
| **Accepted Prediction Accuracy** | **`76.10%`** (`675/887`, `+3.98 pts`) | `76.59%` (`674/880`, `+4.47 pts`) |
| **Accepted Incorrect Predictions** | `212` | `206` |
| **Rejected Correct Predictions (False Rejections)** | `44` *(vs `66` rejected errors)* | `45` *(vs `72` rejected errors)* |
| **Effective Accuracy Counting Uncertain as Error** | `67.70%` (`675/997`) | `67.60%` (`674/997`) |

Per-Class Rejection Breakdown (Raw Softmax):
- `POSITIVE` (`79`): `10` rejected (`12.66%`), `69` accepted (`48` correct = `69.57%`)
- `NEGATIVE` (`168`): `19` rejected (`11.31%`), `149` accepted (`91` correct = `61.07%`)
- **`MIXED` (`83`)**: **`23` rejected (`27.71%`)**, `60` accepted (`25` correct = `41.67%`)
- `OBJECTIVE` (`667`): `58` rejected (`8.70%`), `609` accepted (`511` correct = `83.91%`)

Risk–Coverage Sweep (`exp_b`, threshold pairs `min_max_prob / min_margin`):
- `0.40 / 0.05` -> `95.39%` coverage, `73.71%` accepted Acc (`15.66%` MIXED rejected)
- `0.50 / 0.12` *(Frozen Production Policy)* -> `88.97%` coverage, `76.10%` accepted Acc (`27.71%` MIXED rejected)
- `0.60 / 0.20` -> `78.44%` coverage, `79.03%` accepted Acc (`50.60%` MIXED rejected)
- `0.80 / 0.50` -> `52.36%` coverage, `85.82%` accepted Acc (`77.11%` MIXED rejected)
