# MasriNLP — Sentiment Reliability Investigation Report (Phase 08B)

> **Scope & Academic Integrity Statement:** No models were retrained, fine-tuned, or weight-modified during Phase 08B. Both locked test splits (`data/splits/sentiment/test.csv` and `data/splits/intent/test.parquet`) remained completely untouched. All validation analyses were performed strictly on the frozen ASTD validation split (`n = 997`) plus authored development-only probe sets (`n = 96` and `n = 30`).

---

## 1. Triggering Observation & Verified Reproduction

During manual UI testing of the Sentiment Analysis card and Unified NLP Workspace, the Egyptian product complaint:

```text
الموبايل حلو بس البطارية ضعيفة
```

yielded `OBJECTIVE` as the top predicted class from the Phase 04B selected Transformer (`exp_b_weighted_ce` stored in `models/sentiment/arabert_twitter/`):

| Model / Experiment | Split / Probe | Predicted Class | `POSITIVE` | `NEGATIVE` | `MIXED` | `OBJECTIVE` | Top-1 Margin | Source / Score Type |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `exp_b_weighted_arabert` *(Selected)* | Manual probe | `OBJECTIVE` | `0.215739` | `0.263451` | `0.249859` | **`0.270951`** | **`0.007500`** | `softmax_probability` |
| `exp_a_standard_arabert` *(Unweighted checkpoint)* | Manual probe | `MIXED` | `0.110727` | `0.376444` | **`0.383268`** | `0.129561` | `0.006824` | `softmax_probability` |
| `logistic_regression_selected` *(Classical)* | Manual probe | `OBJECTIVE` | `0.144327` | `0.187063` | `0.275971` | **`0.392639`** | `0.116668` | `predict_proba` |
| `linear_svm` *(Classical)* | Manual probe | `OBJECTIVE` | `-0.812437` | `-0.726165` | `-0.354356` | **`-0.018280`** | `0.336076` | `decision_function` |
| `naive_bayes` *(Classical)* | Manual probe | `MIXED` | `0.007895` | `0.023855` | **`0.948048`** | `0.020203` | `0.924193` | `predict_proba` |

Note that both neural models (`exp_b` and `exp_a`) show extreme near-tie dispersion on this contrastive sentence: `exp_b` has a Top-1 minus Top-2 margin of only `0.75` percentage points (`0.270951 - 0.263451`) and normalized Shannon entropy `0.9967`.

---

## 2. Empirical Model Comparison Across Frozen Validation (`n = 997`) and Dev Sets

Evaluated across all five locally preserved models using `results/refinement/sentiment_reliability_analysis.json`:

### 2.1 ASTD Validation Split (`n = 997`)

| Model | Accuracy | Balanced Acc | Macro F1 | Weighted F1 | `POSITIVE` F1 (`n=79`) | `NEGATIVE` F1 (`n=168`) | `MIXED` F1 (`n=83`) | `OBJECTIVE` F1 (`n=667`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp_b_weighted_arabert` *(Selected)* | `73.72%` | `61.94%` | **`0.6059`** | `0.7412` | `0.5089` | **`0.6228`** | **`0.4581`** | `0.8338` |
| `exp_a_standard_arabert` *(Checkpoint `best/`)* | **`74.12%`** | `59.36%` | `0.5941` | **`0.7419`** | **`0.5170`** | `0.6167` | `0.4000` | **`0.8427`** |
| `logistic_regression_selected` | `60.48%` | `46.53%` | `0.4375` | `0.6279` | `0.3333` | `0.4067` | `0.2439` | `0.7662` |
| `linear_svm` | `68.10%` | `42.17%` | `0.4379` | `0.6630` | `0.2836` | `0.4512` | `0.1974` | `0.8193` |
| `naive_bayes` | `58.38%` | `45.85%` | `0.4270` | `0.6128` | `0.3191` | `0.4539` | `0.1953` | `0.7395` |

On ASTD validation `MIXED` (`n = 83`), `exp_b_weighted_arabert` classifies `41/83` correctly (`49.40%` recall), while confusing `28/83` with `OBJECTIVE`, `12/83` with `NEGATIVE`, and `2/83` with `POSITIVE`. Selection of `exp_b_weighted_arabert` over `exp_a_standard_arabert` remains justified under the Phase 04B selection metric (higher Macro F1 `0.6059` vs `0.5941` and `MIXED` F1 `0.4581` vs `0.4000`), though neither reaches high precision/recall on contrastive consumer reviews.

### 2.2 Authored Dev Benchmark (`n = 96`) and Phase 08B Focused Dev Probes (`n = 30`)

`data/custom/phase08b_sentiment_dev_probes.json` adds 30 focused authored dev probes emphasizing product/service `MIXED` statements with `بس` / `لكن` contrast structures, plus `POSITIVE`, `NEGATIVE`, and `OBJECTIVE` controls:

| Model | Dev96 Acc (`n=96`) | Dev96 Macro F1 | Dev30 Acc (`n=30`) | Dev30 Macro F1 | Dev30 `MIXED` Recall (`n=15`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `exp_b_weighted_arabert` | `76.04%` | `0.7382` | `40.00%` | `0.3986` | `6.67%` (`1/15`, `8` predicted `OBJECTIVE`) |
| `exp_a_standard_arabert` | **`80.21%`** | **`0.7911`** | **`46.67%`** | **`0.4779`** | `13.33%` (`2/15`) |
| `logistic_regression_selected` | `50.00%` | `0.4715` | `23.33%` | `0.2403` | `6.67%` |
| `linear_svm` | `39.58%` | `0.3270` | `20.00%` | `0.1917` | `0.00%` |
| `naive_bayes` | `36.46%` | `0.2738` | `43.33%` | `0.3588` | `46.67%` *(at `0.00%` Positive recall)* |

**Root Cause of the Failure:** ASTD (`2015`) consists primarily of Egyptian Twitter/social commentary where `MIXED` often expresses political/social ambivalence rather than structured product-review clauses (`<Positive Aspect> بس <Negative Aspect>`). Simultaneously, `exp_b`'s minority class weighting was insufficient to teach contrastive discourse composition, and its `OBJECTIVE` prior dominates short noun-clause statements mentioning physical nouns (`الموبايل` / `البطارية`).

---

## 3. Calibration & Validation-Derived Uncertainty Policy

We evaluated 5-fold stratified out-of-fold (OOF) Temperature Scaling on ASTD validation (`n = 997`) logits alongside raw probability/margin uncertainty thresholds:

- **OOF Temperature Scaling (`5-fold stratified`):**
  - Fold temperatures: `[1.05, 1.065, 1.05, 1.07, 1.08]` (`mean = 1.063`, full-validation `T = 1.06`).
  - Raw Expected Calibration Error (`ECE`): `0.031019` → OOF Temp-Scaled `ECE`: **`0.022939`**.
  - Raw Negative Log-Likelihood (`NLL`): `0.702176` → OOF Temp-Scaled `NLL`: `0.701234`.
  - Temperature scaling slightly improves aggregate calibration without altering `argmax` rankings, so it cannot repair wrong `OBJECTIVE` vs `MIXED` argmax ordering by itself.

- **Margin Separation (`exp_b_weighted_arabert`, `n = 997`):**
  - Correct predictions (`n = 735`): `mean_margin = 0.6655`, `median_margin = 0.7731`.
  - Incorrect predictions (`n = 262`): `mean_margin = 0.3989`, `median_margin = 0.3500`.

- **Selected Uncertainty Threshold (`configs/sentiment_transformer.json` -> `inference.uncertainty_policy`):**
  - Rule: flag `prediction_status = "uncertain"` when `top1_score < 0.50` **or** `score_margin < 0.12` (for decision-score models like Linear SVM: `score_margin < 0.25`).
  - **On ASTD validation (`n = 997`) under raw softmax probabilities:** coverage = **`87.76%`** (`875 / 997` accepted, `122` flagged uncertain), accuracy among accepted predictions = **`76.80%`** (vs `73.72%` unfiltered via selective abstention), with `203` incorrect accepted predictions (`20.36%` of total). Rejection rates by class: `MIXED 26.51%`, `NEGATIVE 14.29%`, `POSITIVE 12.66%`, `OBJECTIVE 9.90%`.
  - **Under OOF Temp-Scaled probabilities:** coverage = **`86.26%`** (`860 / 997`), accepted accuracy = **`77.79%`**, `191` incorrect accepted (`19.16%` of total), `MIXED` rejection rate `31.33%`.
  - **On Focused Dev30 (`n = 30`):** accepts `19 / 30` (`63.33%` coverage), abstaining on **`60.00%` (`9 / 15`)** of difficult `MIXED` contrastive probes.
  - **Important Disclosure:** Increasing `accepted_accuracy` via thresholding is selective abstention, **not** an improvement in base classifier accuracy. `MIXED` sentiment detection itself requires future fine-tuning on balanced Egyptian review/contrast datasets.

---

## 4. Runtime Integration

- Implemented [`assess_sentiment_uncertainty`](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/src/sentiment/sentiment_classifier.py#L48-L82) and `SentimentResult.to_extended_dict()` without breaking the legacy 9-key `.to_dict()` API or altering `models/sentiment/arabert_twitter/`.
- Live backend verification confirmed that `"الموبايل حلو بس البطارية ضعيفة"` preserves its exact raw class scores (`OBJECTIVE 0.2710`, `margin=0.0075`), adds `prediction_status="uncertain"`, `score_entropy=0.9967`, and renders an amber `"Uncertain Polarity"` reliability advisory in [SentimentCard.tsx](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/frontend/src/components/SentimentCard.tsx).
