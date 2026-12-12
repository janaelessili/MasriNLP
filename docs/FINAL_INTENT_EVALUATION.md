# MasriNLP — Final Independent Intent Recognition Evaluation (`n = 2,974`)

- **Dataset:** `AmazonScience/massive` (`ar-SA`, CC BY 4.0), [data/splits/intent/test.parquet](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/data/splits/intent/test.parquet)
- **Official Test Size:** `2,974` utterances across `59` supported test classes (`cooking_query` has `0` test rows) and `18` scenarios (`fabc7afec26a29ec31c2deb016d47f9a4e38c33fa63c4b92b9f069e2b9f1054c`)
- **Primary Artifacts:** [intent_test_metrics.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/intent_test_metrics.json) & [intent_test_predictions.csv](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/intent_test_predictions.csv)

---

## 1. Contamination & Dialect Disclosure

1. **Saudi MSA Dialect Scope:** MASSIVE `ar-SA` contains Saudi-localized Modern Standard Arabic utterances rather than authentic Egyptian colloquial or Franco-Arabic text. Egyptian/Franco end-to-end generalization depends on upstream translation/transliteration and domain overlap, evaluated separately in [FINAL_ENGINE_EVALUATION.md](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/docs/FINAL_ENGINE_EVALUATION.md).
2. **Official Train/Val-vs-Test Normalized Overlap (`284 / 2,974` = `9.55%`):** While `0` sample `id` values overlap and all `test.parquet` hashes are unmodified, normalized-utterance auditing detected **`284`** official test rows whose `intent_norm_key` also appears in `train` (`172`, of which `141` share the same label and `13` carry conflicting gold labels) or official `validation` (`112`). In adherence to strict scientific reporting, **all models are evaluated BOTH on the full official `2,974`-row test set AND separately on the `2,690` strictly unseen clean test subset (`44` overlap classes also shown for transparency).**
3. **Class Support Disclosure:** All `60` official taxonomy classes exist across training/validation, but `cooking_query` has `support = 0` in official `test.parquet`. Both `59`-class supported macro metrics and `60`-class (zero-padded) macro metrics are explicitly distinguished below.

---

## 2. Frozen Model Comparison: Official (`n = 2,974`) vs. Clean Unseen (`n = 2,690`)

| Model | Cohort | Top-1 Acc (95% CI) ↑ | Top-3 Acc ↑ | Bal Acc (59) ↑ | Macro F1 (59 Supp.) ↑ | Macro F1 (All 60) | Weighted F1 ↑ | Latency (ms/item) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `majority_baseline` | All `2,974` | `7.03%` `[6.16, 8.00]` | `11.16%` | `1.69%` | `0.22%` | `0.22%` | `0.92%` | `0.010` |
| `naive_bayes` | All `2,974` | `77.14%` `[75.59, 78.61]` | `91.12%` | `68.25%` | `69.68%` | `68.52%` | `76.42%` | `0.092` |
| `logistic_regression` *(Sel. Classical)* | All `2,974` | `78.04%` `[76.52, 79.49]` | `91.43%` | `77.28%` | `75.03%` | `73.78%` | `78.38%` | `0.060` |
| `linear_svm` | All `2,974` | `79.15%` `[77.66, 80.57]` | `90.45%` | `74.93%` | `75.07%` | `73.82%` | `78.91%` | `0.058` |
| **`arabert_intent_selected`** | **All `2,974`** | **`82.55%`** `[81.14, 83.87]` | **`94.05%`** | **`79.73%`** | **`77.34%`** `[75.10, 78.90]` | **`76.05%`** | **`82.43%`** | `1.290` *(NLL `0.6941`)* |
| `logistic_regression` *(Sel. Classical)* | **Unseen `2,690`** | `77.03%` `[75.40, 78.58]` | `90.74%` | `75.33%` | `73.17%` | `71.95%` | `77.34%` | — |
| `linear_svm` | **Unseen `2,690`** | `78.22%` `[76.62, 79.73]` | `89.70%` | `72.86%` | `73.13%` | `71.91%` | `77.91%` | — |
| **`arabert_intent_selected`** | **Unseen `2,690`** | **`82.08%`** `[80.59, 83.49]` | **`93.64%`** | **`78.37%`** | **`75.97%`** | **`74.70%`** | **`81.96%`** | — |
| `arabert_intent_selected` | Overlap `284` | `86.97%` `[82.56, 90.40]` | `97.89%` | `88.20%` | `86.46%` | `63.40%` *(44/60)* | `86.56%` | — |

- **Paired McNemar Significance (`arabert_intent_selected`):**
  - vs. `logistic_regression` (all `2,974`): `n10 = 277`, `n01 = 143`, `chi2 = 42.1167`, **`p = 8.5987e-11`** (`log10(p) = -10.0656`).
  - vs. `logistic_regression` (**unseen `2,690`**): `n10 = 258`, `n01 = 122`, `chi2 = 47.9605`, **`p = 4.3489e-12`** (`log10(p) = -11.3616`, *corrected in Phase 10 from prior 10-decimal rounding `0.0`*).
  - vs. `linear_svm` (all `2,974`): `n10 = 261`, `n01 = 160`, `chi2 = 23.7530`, **`p = 1.0953e-06`**.

---

## 3. Scenario Performance & Extremes (`n = 2,974`)

| Scenario Group | Support | Top-1 Acc ↑ | Weighted F1 ↑ |
| --- | ---: | ---: | ---: |
| Top 5: `weather` / `alarm` / `email` / `social` / `cooking` | `156` / `96` / `271` / `106` / `72` | `96.15%` / `94.79%` / `92.25%` / `91.51%` / `88.89%` | `98.04%` / `96.76%` / `93.42%` / `95.56%` / `94.12%` |
| Mid: `news` / `datetime` / `recommendation` / `qa` / `iot` / `lists` / `audio` / `play` / `calendar` | `62`–`402` | `78.61%`–`88.71%` | `82.72%`–`94.02%` |
| Bottom 4: `takeaway` / `transport` / `music` / `general` | `57` / `124` / `81` / `189` | `64.91%` / `64.52%` / `62.96%` / **`55.03%`** | `71.23%` / `67.36%` / `69.29%` / `69.55%` |

- **Strongest Intents:** `qa_currency` (`98.73%` F1, `n=39`), `iot_wemo_off` (`97.30%` F1, `n=18`), `social_post` (`96.15%` F1, `n=81`), `email_query` (`95.28%` F1, `n=119`), `weather_query` (`95.24%` F1, `n=156`).
- **Weakest Supported Intents:** `music_dislikeness` (`0.00%` F1, `n=4`), `iot_hue_lighton` (`0.00%` F1, `n=3`), `music_settings` (`18.18%` F1, `n=6`), `general_greet` (`33.33%` F1, `n=1`), `transport_traffic` (`41.86%` F1, `n=15`), `transport_ticket` (`53.85%` F1, `n=35`), `general_quirky` (`57.24%` F1, `n=169`).
- **Top Confused Test Pairs:** `calendar_set -> calendar_query` (`21`), `transport_ticket -> transport_query` (`18`), `general_quirky -> qa_factoid` (`13`), `calendar_set -> alarm_set` (`11`), `general_quirky -> calendar_query` (`9`), `general_quirky -> news_query` (`9`).

---

## 4. Confidence Coverage & `ScopeEvaluator` Behavior on Valid In-Domain Queries (`n = 2,974`)

- **Frozen Model Confidence Gate (`top1 >= 0.40`, `margin >= 0.10`):**
  - **Coverage (Confident Predictions):** **`92.30%`** (`2,745 / 2,974`)
  - **Accepted Accuracy:** **`86.70%`** (`2,380 / 2,745`, vs. `82.55%` overall)
  - **Uncertain / Flagged Rate:** `7.70%` (`6.39%` `low_confidence`, `1.31%` `ambiguous`)
- **`ScopeEvaluator` Distribution on Valid In-Domain MASSIVE Test Queries (`n = 2,974`):**
  - `in_scope_candidate`: **`2,379`** (`80.00%`)
  - `ambiguous`: `435` (`14.63%`, mostly low-confidence/close top-2 margin queries)
  - `non_actionable_candidate`: `117` (`3.93%`)
  - `uncertain`: `42` (`1.41%`)
  - `possible_out_of_scope` *(false OOD rejection on valid in-domain query)*: **`1 / 2,974` (`0.03%`)** — ID `11098` (*"امسح قائمة الضرايب من قائمة ألف وتسعمية وتسعين"*, triggered `"الضرايب"` keyword heuristic despite correct `lists_remove` intent prediction).
