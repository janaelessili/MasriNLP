# MasriNLP — Transformer Sentiment Failure Analysis (Phase 04B)

This analysis examines remaining failure modes for fine-tuned **AraBERTv02-Twitter (`exp_b_weighted_ce`)** across **ASTD validation (`n = 997`, `262` errors in [validation_misclassifications.csv](../results/sentiment_transformer/validation_misclassifications.csv))** and the **frozen 96-item authored Franco & code-switching dev benchmark (`n = 96`, `23` errors in [franco_and_cs_dev_predictions.csv](../results/sentiment_transformer/franco_and_cs_dev_predictions.csv))**.

---

## 1. ASTD Validation Failure Modes (`262 / 997` Errors)

Validation accuracy improved from `59.78%` (`401` LR errors) to **`73.72%`** (`262` AraBERT errors; Macro F1 `0.4378 -> 0.6059`). Remaining errors follow four distinct patterns:

1. **Bidirectional `OBJECTIVE <-> SUBJECTIVE` Boundary & Original ASTD Label Noise (`190 / 262` errors):**
   - `OBJECTIVE -> NEGATIVE` (`49`), `OBJECTIVE -> POSITIVE` (`42`), `OBJECTIVE -> MIXED` (`29`) vs. `NEGATIVE -> OBJECTIVE` (`40`), `POSITIVE -> OBJECTIVE` (`30`).
   - Many ASTD `OBJ` tweets carry explicit celebratory, blessing, or negative emotional content, making AraBERT predictions semantically defensible even when scored as errors against original annotations—e.g., `raw_row_id=741` (*"بكرة أحلي بإذن الله:)"* -> `POSITIVE` at `0.8467`), `raw_row_id=884` (*"تفاءلوا بالخير تجدوه"* -> `POSITIVE` `0.5588`), `raw_row_id=902` (*"تكثيف الهجوم على مائة من شباب الثورة... شىء مريب يحدث"* -> `NEGATIVE` `0.8405`).
2. **Residual `MIXED` Ambiguity (`42 / 83` true `MIXED` missed):**
   - `28` `MIXED` rows predicted `OBJECTIVE`, `12` predicted `NEGATIVE`, `2` predicted `POSITIVE`.
   - Contrast accuracy on validation (`has_contrast=True`, `n=48`) reached `52.08%`, showing substantial improvement over LR while multi-clause balanced tweets without strong sentiment words still lean toward `OBJECTIVE` (e.g., `raw_row_id=487` judicial reform commentary predicted `OBJECTIVE` at `0.4454`).
3. **Implicit Sarcasm & Rhetoric in 2013 Political Discourse:**
   - Rhetorical questions and sarcasm without overt hate/praise lexemes remain brittle (`raw_row_id=407`: *"هو إحنا حا نعمل جلسات مجلس شعب ليه؟ ما الإخوان أهم بيخلصوا كل حاجة من مكاتبهم..."* predicted `OBJECTIVE` `0.5110`; `raw_row_id=272` sarcastic criticism predicted `MIXED` `0.7399`).
4. **Longer Multi-Clause Texts Without Truncation (`char_len >= 110`):**
   - `0` validation samples were truncated (`max = 42` tokens vs. `max_length = 128`). Nevertheless, longer tweets (`char_len >= 110`, `n=279`) scored `65.95%` accuracy (`184 / 279`) compared to `73.72%` overall because longer tweets stack multiple clauses, hashtags, and `MIXED` qualifications.

---

## 2. Authored Franco & Code-Switching Dev Benchmark Failures (`23 / 96` Errors)

| Phenomenon | Classical LR Acc | AraBERTv02-Twitter Acc | Correct / Total | Remaining Failure Mode |
| --- | ---: | ---: | :---: | --- |
| `negation_litotes` | 0.00% (`0/3`) | **100.00%** | 3 / 3 | Completely solved (`ماكانتش وحشة`, `مفيش ولا غلطة`, `makanesh sa3b`) |
| `ambivalence` | 0.00% (`0/2`) | **100.00%** | 2 / 2 | Both Arabic & Franco explicit ambivalence resolved |
| `slang`, `gratitude`, `celebration`, `disappointment` | — | **100.00%** | 7 / 7 | Colloquial Egyptian slang (`عظمة`, `فشخ`) cleanly understood |
| `factual_*` (`schedule`, `question`, `instruction`, `statement`) | 91.67% (`22/24`) | **100.00%** | 24 / 24 | Zero false-positive subjectivity on neutral updates |
| `intensifier` | 28.57% (`4/14`) | **92.86%** | 13 / 14 | Only `sent_dev_039` (`"الـ battery بتخلص بسرعة رهيبة..."`) barely missed (`0.4368 OBJ` vs `0.4323 NEG`) |
| `emoji` | 61.54% (`8/13`) | **84.62%** | 11 / 13 | Only failed on the 2 sarcasm cases (`👏😒`, `👏😡`) |
| `code_switching` | 46.88% (`15/32`) | **65.63%** | 21 / 32 | Lower on English-noun `MIXED` / tech complaints |
| `negation` | 33.33% (`4/12`) | **58.33%** | 7 / 12 | Remaining misses when negation co-occurs with sparse tech English nouns |
| `mixed_contrast` | 20.83% (`5/24`) | **37.50%** | 9 / 24 | Biggest remaining bottleneck (`9` -> `OBJ`, `4` -> `POS`, `2` -> `NEG`) |
| `sarcasm` | 0.00% (`0/2`) | **0.00%** | 0 / 2 | Unresolved (`sent_dev_073`: `0.8060 POSITIVE`; `sent_dev_074`: `0.6372 POSITIVE`) |

### Detailed Cross-Module Failure Causes Observed

1. **Sarcasm Overriding Negative Pragmatics (`sent_dev_073`, `sent_dev_074`):**
   - *"برافو بجد، أحلى خدمة عملاء إنهم يقفلوا السكة في وشك 👏😒"* -> `POSITIVE` (`0.8060`) because AraBERT weighs `"برافو بجد، أحلى"` strongly positive despite `"يقفلوا السكة في وشك"` and `😒`.
2. **`MIXED` Contrast Sentences Collapsed Toward `OBJECTIVE` or Dominant Clause (`15 / 24` missed):**
   - Especially pronounced in `arabic_english` (`0 / 4` `MIXED`) and `franco_english` (`1 / 4` `MIXED`) where technical English nouns (`camera`, `battery life`, `interface`, `loading time`, `controls`, `wifi`) sit inside contrastive `"X حلوة بس Y ضعيفة"` patterns lacking strong political/tweet `MIXED` cues seen during ASTD training.
   - Near-tie example: `sent_dev_085` (*"الصوت نقي وممتاز لكن المساحة صغيرة والزحمة بتضايق"*) predicted `POSITIVE (0.3310)` ahead of `MIXED (0.3285)` by `0.0025`.
   - Lone AR–FR pair disagreement (`pair_10`): *"الفندق نضيف ومريح لكن الموظفين معاملتهم وحشة"* -> Arabic `NEGATIVE (0.4741)` vs. Franco `MIXED (0.3484)`.
3. **Code-Switched Technical Complaints Lacking Explicit ASTD Negative Tokens (`sent_dev_037`, `039`, `054`, `055`):**
   - *"الـ server واقع طول اليوم ومش عارف أعمل login خالص"* (`0.6261 OBJ` vs `0.3120 NEG`) and `"el delivery et2akhar sa3teen wel support msh byrod fel chat"` (`0.7061 OBJ` vs `0.2317 NEG`). Idiomatic software/delivery bugs (`"واقع"`, `"تأخر"`, `"مش بيرد"`, `"error"`) are out-of-domain relative to ASTD's 2013 political corpus.
4. **Inherited Phase 03 Upstream Errors (`"coffee"` + Untransliterated `UNKNOWN` Franco Tokens):**
   - Identical to Phase 04A: `sent_dev_036` (`"coffee"`) falsely triggered ByT5 non-EOS retry (`1,680.1 ms`), and unlisted Franco words (`tagroba`, `shoftaha`, `fy`, `shanta`, `shaklaha`, `mofeda`, `gat`, `momtaz`) stayed in Latin script. Notice AraBERT still resolved several despite `UNKNOWN` Latin tokens (`sent_dev_012`, `051`, `052`, `066`, `072` all correct via surrounding Arabic context!).

---

## 3. Practical Mitigation Paths (Future Work)

1. Augment training with Egyptian product/app reviews, customer-support complaints, and annotated sarcasm sets in a future data expansion cycle before re-calibrating softmax confidence thresholds or temperature scaling.
2. Add minor lexicon/heuristic safeguards to Phase 03 `LanguageDetector` (`ay/gh/ee` guard on English words like `coffee`, common everyday Franco additions like `shanta`/`momtaz`/`mofeda`/`tagroba`) in a dedicated Phase 03/pipeline maintenance update.
