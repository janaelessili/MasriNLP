# MasriNLP — Sentiment Model Comparison & Selection Report (Phase 04A)

This report compares four classical CPU machine learning pipelines trained strictly on `data/splits/sentiment/train.csv` (`7,979` samples), tuned with **5-fold `StratifiedGroupKFold`** within `train.csv` only (`73` configurations evaluated across all families), and evaluated on `data/splits/sentiment/validation.csv` (`997` samples). The `test.csv` split (`997` samples) remained completely locked throughout Phase 04A.

---

## 1. Cross-Validation Tuning Protocol (`train.csv` Only)

- **Metric Used for Selection:** **Macro F1** (treats minority subjective classes `POSITIVE`, `NEGATIVE`, and `MIXED` equally with the `66.9%` `OBJECTIVE` majority class; avoids the `OBJECTIVE` accuracy trap).
- **Group Leakage Guard during CV:** Folds were grouped by `group_id` so near-duplicate tweets never span train/fold boundaries.
- **Imbalance Strategies Compared:**
  - Multinomial Naive Bayes: `fit_prior ∈ {True, False}`, plus optional train-fold-only oversampling (`os ∈ {False, True}`).
  - Logistic Regression & Linear SVM: `class_weight ∈ {None, "balanced"}` and inverse regularization `C` sweeps.
- **Feature Representations:** Word TF-IDF (`ngram_range=(1, 2)`), Character-boundary TF-IDF (`char_wb`, `(3, 5)`), and `FeatureUnion` (`word` + `char_wb`).

Top CV configuration selected per model family (`results/sentiment/cv_experiments.json`):

| Family | Configs Tested | Best Config | CV Macro F1 (mean ± std) | CV Balanced Acc | CV `POSITIVE` Rec | CV `MIXED` Rec |
| --- | ---: | --- | :---: | :---: | :---: | :---: |
| Majority Baseline | 1 | `dummy_most_frequent` | `0.2004 ± 0.0001` | 0.2500 | 0.0000 | 0.0000 |
| Multinomial Naive Bayes | 18 | `mnb_word_char_a0.1_fpFalse_osFalse` | `0.4466 ± 0.0056` | 0.4822 | 0.4441 | 0.2669 |
| Logistic Regression | 24 | `lr_char_C1.0_cwbalanced` | **`0.4552 ± 0.0095`** | **0.4868** | **0.4520** | **0.2911** |
| Linear SVM | 30 | `svm_char_C0.25_cwbalanced` | `0.4546 ± 0.0156` | 0.4396 | 0.3150 | 0.1901 |

Key CV ablation observations:
1. Disabling class-imbalance compensation hurt every model (`lr_char_C1.0_cwNone` scored CV Macro F1 `0.3272` vs. `0.4552` with `class_weight="balanced"`; `mnb_word_a0.1_fpTrue` scored `0.3544` vs. `0.4216` with `fit_prior=False`).
2. Train-fold-only naive duplication oversampling slightly underperformed `class_weight="balanced"` / uniform prior in CV without helping generalization.
3. Adding `char_wb` `(3, 5)` n-grams improved all three classifier families over word n-grams alone, consistent with the `38.70%` validation unique-word OOV rate found in EDA.

---

## 2. ASTD Validation Set Results (`n = 997`)

Full validation results (`results/sentiment/model_comparison.json` and [model_comparison.csv](../results/sentiment/model_comparison.csv)):

| Model | Selected Config | Accuracy | Bal Acc | Macro P | Macro R | Macro F1 | Weighted F1 | Score Type | Single Latency | Size (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Majority Baseline | `dummy_most_frequent` | 0.6690 | 0.2500 | 0.1673 | 0.2500 | 0.2004 | 0.5363 | `predict_proba` | 0.069 ms | 0.0006 |
| Multinomial NB | `mnb_word_char_a0.1_fpFalse_osFalse` | 0.5858 | 0.4561 | 0.4173 | 0.4561 | 0.4276 | 0.6134 | `predict_proba` | 2.036 ms | 2.9343 |
| **Logistic Regression** | **`lr_char_C1.0_cwbalanced`** | 0.5978 | **0.4696** | 0.4245 | **0.4696** | **0.4378** | 0.6229 | `predict_proba` | **0.596 ms** | 1.6702 |
| Linear SVM | `svm_char_C0.25_cwbalanced` | **0.6720** | 0.4198 | **0.4604** | 0.4198 | 0.4351 | **0.6557** | `decision_function` | 0.626 ms | 1.6686 |

### Per-Class Validation F1 & Confusion Observations

| Model | `POSITIVE` F1 (`n=79`) | `NEGATIVE` F1 (`n=168`) | `MIXED` F1 (`n=83`) | `OBJECTIVE` F1 (`n=667`) |
| --- | ---: | ---: | ---: | ---: |
| Majority Baseline | 0.0000 | 0.0000 | 0.0000 | 0.8017 |
| Multinomial NB | 0.3370 | **0.4456** | 0.1860 | 0.7417 |
| **Logistic Regression** | **0.3383** | 0.3978 | **0.2559** | 0.7590 |
| Linear SVM | 0.2879 | 0.4356 | 0.2065 | **0.8105** |

Notice how Accuracy alone is misleading on ASTD: `Majority Baseline` achieves `66.90%` accuracy while scoring `0.000` F1 on all subjective classes (`Macro F1 = 0.2004`). `Logistic Regression` leads on **Macro F1 (`0.4378`)**, **Balanced Accuracy (`0.4696`)**, and **all minority-class F1 scores on `POSITIVE` (`0.3383`) and `MIXED` (`0.2559`)**, while providing genuine calibrated probability scores (`predict_proba`) and sub-millisecond inference (`0.596 ms` single-item mean). `Linear SVM` achieves slightly higher raw accuracy (`67.20%`) and `OBJECTIVE` precision/recall (`0.8105` F1) at the cost of lower minority recall (`POSITIVE` recall `24.1%`, `MIXED` recall `19.3%`) and raw `decision_function` margins rather than probabilities.

Persisted under `models/sentiment/{naive_bayes,logistic_regression,linear_svm,selected}/` with serialization round-trip verified across `100%` of validation predictions (`persistence_verified: true`).

---

## 3. Secondary Evaluation: Authored Franco & Code-Switching Dev Benchmark (`n = 96`)

All classical models were also evaluated post-selection (read-only diagnostic; model selection was **not** changed from ASTD validation) on the frozen 96-item authored benchmark [phase04a_sentiment_dev_benchmark.json](../data/custom/phase04a_sentiment_dev_benchmark.json) (SHA-256 `e70bde5910e1d7a238e7df311ae8ccf2481477e66288917ac7f3fa79888e04d1`), processed through the live `MasriNLPPipeline` + ByT5 CUDA transliterator:

| Model (on `processed_text`) | Dev Accuracy | Dev Macro F1 | Arabic (`n=32`) | Franco (`n=32`) | Arabic-English (`n=16`) | Franco-English (`n=16`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Selected: Logistic Regression (`lr_char_C1.0_cwbalanced`)** | 0.4792 | 0.4511 | 0.5000 | 0.4688 | 0.3750 | **0.5625** |
| Multinomial NB (`mnb_word_char_a0.1_fpFalse_osFalse`) | **0.5417** | **0.5412** | **0.6563** | **0.5625** | **0.5000** | 0.3125 |
| Linear SVM (`svm_char_C0.25_cwbalanced`) | 0.4063 | 0.3385 | 0.4063 | 0.4063 | 0.3750 | 0.4375 |

**Why did Multinomial Naive Bayes score higher on consumer/app dev examples while losing on ASTD CV/validation?**
- ASTD `Tweets.txt` is dominated by 2013 Egyptian political and news discourse; `lr_char_C1.0_cwbalanced` relies solely on `char_wb` `(3, 5)` features, which fit in-domain ASTD character patterns well (`0.4378` val Macro F1) but over-predict `OBJECTIVE` when transferred out-of-domain to restaurant/app reviews (`OBJECTIVE` recall `91.7%`, precision `38.6%`).
- Multinomial NB's `word_char` representation with `fit_prior=False` retained strong unigram polarity priors (e.g., `حلو`, `جميل`, `ممتاز`) that generalized better to consumer reviews (`65.6%` Arabic accuracy), except on Franco-English (`31.25%`) where unseen Latin/transliterated tokens shifted likelihood ratios.

Visualizations for all validation comparisons and confusion matrices are saved in [model_comparison_validation.png](../reports/sentiment/model_comparison_validation.png) and [confusion_matrices_validation.png](../reports/sentiment/confusion_matrices_validation.png).

---

## 4. Justification for Transformer Fine-Tuning (Phase 04B Recommendation)

Classical TF-IDF pipelines on ASTD **justify proceeding to fine-tuned Arabic Transformer modeling (e.g., MARBERTv2 / AraBERT) in a dedicated follow-up phase (Phase 04B)** for four quantitative reasons:

1. **Macro F1 Ceiling (~0.44) & `MIXED` Bottleneck (`0.256` F1):** Bag-of-n-grams cannot model clause-level contrast (e.g., *"the food is great **but** prices are expensive"*) or balanced ambivalence, leading all three classical models to confuse `MIXED` heavily with `NEGATIVE` (`32.5%` under Logistic Regression) and `OBJECTIVE` (`20.5%`).
2. **Negation Scope & Litotes Failure:** In the authored dev benchmark, `negation_litotes` scored **`0 / 3` (`0.0%`)** (e.g., `"مفيش ولا غلطة"` misclassified as `NEGATIVE` at `0.6049` due to `مفيش ولا`), and `negation` scored **`4 / 12` (`33.3%`)**. Contextual attention is required to compose negation over adjacent polarity words.
3. **Sarcasm / Pragmatics Failure (`0 / 2`):** Ironic positive expressions inside complaints (`"برافو بجد، أحلى خدمة عملاء إنهم يقفلوا السكة في وشك 👏😒"`) trigger surface positive character/word weights.
4. **High Lexical OOV Rate (`38.70%` unique validation words unseen in train):** Contextual subword embeddings bridge dialectal/morphological inflection and mild Franco transliteration noise (`المتعام`/`بطيقة`/`نديف`), while still preserving the classical `lr_char_C1.0_cwbalanced` (`0.60 ms`, `1.67 MB`) as a fast CPU baseline for backend comparison.
