# MasriNLP — Transformer Sentiment Evaluation & Model Comparison (Phase 04B)

This report presents held-out ASTD validation (`n = 997`) comparisons across all Phase 04A and Phase 04B models, along with the frozen 96-item authored Franco and code-switching development benchmark evaluation. The `997`-sample ASTD test split (`data/splits/sentiment/test.csv`) remains locked and unaccessed.

---

## 1. ASTD Validation Comparison (`n = 997`, Leakage-Free Group Split)

Metrics consolidated from [model_comparison.csv](../results/sentiment_transformer/model_comparison.csv) and [model_comparison.json](../results/sentiment_transformer/model_comparison.json):

| Model | Accuracy | Bal Acc | Macro P | Macro R | Macro F1 | Weighted F1 | `POS` F1 | `NEG` F1 | `MIXED` F1 | `OBJ` F1 | Latency (ms) | Size (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority Baseline | 0.6690 | 0.2500 | 0.1673 | 0.2500 | 0.2004 | 0.5363 | 0.0000 | 0.0000 | 0.0000 | 0.8017 | 0.069 | 0.001 |
| Multinomial NB | 0.5858 | 0.4561 | 0.4173 | 0.4561 | 0.4276 | 0.6134 | 0.3370 | 0.4456 | 0.1860 | 0.7417 | 2.036 | 2.934 |
| Logistic Regression (`lr_char_C1.0_cwbalanced`) | 0.5978 | 0.4696 | 0.4245 | 0.4696 | 0.4378 | 0.6229 | 0.3383 | 0.3978 | 0.2559 | 0.7590 | **0.596** | 1.670 |
| Linear SVM (`svm_char_C0.25_cwbalanced`) | 0.6720 | 0.4198 | 0.4604 | 0.4198 | 0.4351 | 0.6557 | 0.2879 | 0.4356 | 0.2065 | 0.8105 | 0.626 | 1.669 |
| AraBERT Exp A (`exp_a_standard_ce`, Ep 4) | **0.7412** | 0.5936 | **0.5974** | 0.5936 | 0.5941 | **0.7419** | **0.5170** | 0.6167 | 0.4000 | **0.8427** | 0.537 *(batch)* | 518.16 |
| **AraBERT Exp B (`exp_b_weighted_ce`, Ep 2 — Selected)** | 0.7372 | **0.6194** | 0.5949 | **0.6194** | **0.6059** | 0.7412 | 0.5089 | **0.6228** | **0.4581** | 0.8338 | 6.223 *(CUDA)* / 27.271 *(CPU)* | 518.16 |

### Per-Class Breakdown for Exported `exp_b_weighted_ce` (`validation_metrics.json`)

| Class | Precision | Recall | F1 Score | Support | Key Improvement Over Classical LR |
| --- | ---: | ---: | ---: | ---: | --- |
| `POSITIVE` | 0.4778 | 0.5443 | 0.5089 | 79 | F1 `+0.1706` (`0.3383 -> 0.5089`) |
| `NEGATIVE` | 0.6265 | 0.6190 | 0.6228 | 168 | F1 `+0.2250` (`0.3978 -> 0.6228`) |
| `MIXED` | 0.4271 | 0.4940 | **0.4581** | 83 | F1 **`+0.2022`** (`0.2559 -> 0.4581`); Recall `32.5% -> 49.4%` |
| `OBJECTIVE` | 0.8481 | 0.8201 | 0.8338 | 667 | F1 `+0.0748` (`0.7590 -> 0.8338`); Precision `+0.0108`, Recall `+12.6%` |

Both aspirational targets were exceeded (`Macro F1 = 0.6059 >= 0.55`; `MIXED F1 = 0.4581 > 0.35`). Validation comparison charts are saved in [classical_vs_transformer_validation.png](../reports/sentiment_transformer/classical_vs_transformer_validation.png) and [confusion_matrices_classical_vs_arabert.png](../reports/sentiment_transformer/confusion_matrices_classical_vs_arabert.png).

### Validation Linguistic Subset Checks (`n = 997`, `exp_b_weighted_ce`)

- Tweets containing negation markers (`has_negation=True`, `n=190`): **`63.16%`** (`120 / 190`).
- Tweets containing contrast markers (`has_contrast=True`, `n=48`): **`52.08%`** (`25 / 48`).
- Longer ASTD tweets (`char_len >= 110`, `n=279`): **`65.95%`** (`184 / 279`; `0` tweets truncated).

---

## 2. Authored Franco & Code-Switching Dev Benchmark (`n = 96`, Non-Test Diagnostic)

Evaluated using [evaluate_transformer_sentiment.py](../scripts/evaluate_transformer_sentiment.py) on the **unchanged frozen Phase 04A dev benchmark** ([phase04a_sentiment_dev_benchmark.json](../data/custom/phase04a_sentiment_dev_benchmark.json), SHA-256 `e70bde5910e1d7a238e7df311ae8ccf2481477e66288917ac7f3fa79888e04d1`; results in [franco_and_cs_dev_evaluation.json](../results/sentiment_transformer/franco_and_cs_dev_evaluation.json)). Note: These are authored development metrics, distinct from independent real-world test generalization.

### Overall & Input-Mode Comparison Against Classical Baselines

| System | Overall Acc | Overall Macro F1 | `arabic` (`32`) | `franco` (`32`) | `arabic_english` (`16`) | `franco_english` (`16`) | AR–FR Pair Agree (`16`) | Both Correct (`16`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear SVM (Phase 04A) | 0.4063 | 0.3385 | 0.4063 | 0.4063 | 0.3750 | 0.4375 | — | — |
| Logistic Regression (Phase 04A Selected) | 0.4792 | 0.4511 | 0.5000 | 0.4688 | 0.3750 | 0.5625 | **93.75%** (`15/16`) | `7 / 16` (`8` both wrong) |
| Multinomial NB (Phase 04A) | 0.5417 | 0.5412 | 0.6563 | 0.5625 | 0.5000 | 0.3125 | — | — |
| **AraBERTv02-Twitter (`exp_b_weighted_ce`)** | **0.7604** | **0.7395** | **0.8125** | **0.8125** | **0.6250** | **0.6875** | **93.75%** (`15/16`) | **`12 / 16`** (`3` both wrong) |

### AraBERTv02-Twitter Per-Class Metrics on Frozen Dev Benchmark (`n = 96`)

| Class | Precision | Recall | F1 Score | Support | Notable Improvement |
| --- | ---: | ---: | ---: | ---: | --- |
| `POSITIVE` | 0.8000 | **1.0000** | **0.8889** | 24 | Solved `negation_litotes` (`0/3 -> 3/3`), `slang` (`1/3 -> 3/3`), and all `arabic_english` positives |
| `NEGATIVE` | 0.8889 | 0.6667 | 0.7619 | 24 | Only failed on sarcasm (`0/2`) and soft/idiomatic outage complaints (`4` -> `OBJECTIVE`) |
| `MIXED` | **1.0000** | 0.3750 | **0.5455** | 24 | Zero false positives (`9/9` predicted `MIXED` correct); `ambivalence` jumped `0/2 -> 2/2` |
| `OBJECTIVE` | 0.6154 | **1.0000** | 0.7619 | 24 | `24/24` correct across schedules, questions, instructions, statements |

---

## 3. Simultaneous ByT5 + AraBERT Resource & Latency Measurements

Measured in [evaluate_transformer_sentiment.py](../scripts/evaluate_transformer_sentiment.py) on `RTX 3060 Laptop GPU` (`6,143.5 MiB` total, `4,649.0 MiB` free before load):
- **ByT5 (`float32` eval) alone:** `1,148.38 MiB` allocated.
- **ByT5 + AraBERT (`exp_b_weighted_ce`) simultaneously resident:** `1,665.00 MiB` allocated (`1,806.00 MiB` reserved); peak combined forward pass **`1,683.59 MiB`** allocated (**`1,810.00 MiB`** reserved), leaving **`2,467.00 MiB` free** (`both_fit_on_cuda: True`).
- **End-to-End Inference Latency (Warm Runtime across 96 Dev Items):**
  - `arabic` (skips ByT5 completely): **`6.01 ms`** mean (`6.22 ms` ASTD CUDA single-item; `27.27 ms` CPU single-item)
  - `arabic_english`: `110.22 ms` mean (`~5–6 ms` on `15/16` items; `sent_dev_036` triggered ByT5 on `"coffee"` in `1,680.1 ms`)
  - `franco` (via CUDA ByT5 + AraBERT): `393.36 ms` mean
  - `franco_english` (span-routed CUDA ByT5 + AraBERT): `199.53 ms` mean
  - `overall`: `184.75 ms` mean (`is_simulation=False`).
