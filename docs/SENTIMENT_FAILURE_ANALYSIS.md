# MasriNLP — Sentiment Failure Analysis (Phase 04A)

This error analysis examines misclassifications on both **ASTD validation (`n = 997`, `401` Logistic Regression errors logged in `results/sentiment/validation_misclassifications.csv`)** and the **frozen 96-item authored Franco & code-switching dev benchmark (`n = 96`, `50` errors logged in [franco_and_cs_dev_predictions.csv](../results/sentiment/franco_and_cs_dev_predictions.csv))**.

---

## 1. Error Taxonomy on ASTD Validation (`lr_char_C1.0_cwbalanced`)

Validation accuracy was `59.78%` (`596 / 997` correct) and Macro F1 was `0.4378`, with `401` errors concentrated in four primary failure modes:

| Failure Category | Observed Validation Pattern | Representative Validation Examples (`validation_misclassifications.csv`) |
| --- | --- | --- |
| **1. `MIXED` -> `NEGATIVE` / `OBJECTIVE` Collapse** | `56 / 83` true `MIXED` rows misclassified (`27` predicted `NEGATIVE`, `17` `OBJECTIVE`, `12` `POSITIVE`). `MIXED` tweets have `32.21%` negation and `9.53%` contrast markers, resembling `NEGATIVE` n-grams without clause-level aggregation. | `raw_row_id=257` (*"وزير الغلابة باسم عودة معتقل... تقديم أفضل منتج"*: `MIXED -> NEGATIVE`); `raw_row_id=512` (`MIXED -> OBJECTIVE`); `raw_row_id=635` (`MIXED -> POSITIVE`). |
| **2. Annotation Noise & Subjective Prayers/News in `OBJECTIVE`** | `204 / 667` true `OBJECTIVE` tweets predicted non-objective (`63 POSITIVE`, `89 NEGATIVE`, `52 MIXED`). Many ASTD `OBJ` rows contain celebratory, religious, or tragic language that strongly matches subjective vocabulary. | `raw_row_id=604` (*"التغيير قادم كل عام وأنتم بخير"*: `OBJ -> POSITIVE`); `raw_row_id=356` (*"اللهم بلغنا رمضان"*: `OBJ -> POSITIVE`); `raw_row_id=477` (fatal tragedy news: `OBJ -> NEGATIVE`); `raw_row_id=317` (iPhone app spam: `OBJ -> POSITIVE`). |
| **3. Implicit & Rhetorical Negativity / Sarcasm** | Political critique expressed via rhetorical questions or short insults without explicit negative hashtags. | `raw_row_id=407` (*"هو إحنا حا نعمل جلسات مجلس شعب ليه؟..."*: `NEGATIVE -> MIXED`); `raw_row_id=653` (*"يا أيها المغيبون"*: `NEGATIVE -> OBJECTIVE`). |
| **4. Domain & High Unique-Word OOV** | `38.70%` of unique words in `validation.csv` never appeared in `train.csv`, leaving rare colloquialisms reliant solely on short char n-grams (`raw_row_id=447` martyrdom post misread via `بإذن الله` -> `POSITIVE`). | `raw_row_id=447` (`NEGATIVE -> POSITIVE`); `raw_row_id=536` (`NEGATIVE -> POSITIVE`). |

---

## 2. Error Taxonomy on Authored Franco & Code-Switched Dev Benchmark (`n = 96`)

Evaluating `SentimentClassifier` (`lr_char_C1.0_cwbalanced` + Phase 03 pipeline on CUDA) yielded **`47.92%` overall accuracy (`46 / 96`)**, **`0.4511` Macro F1**, and **`93.75%` (`15 / 16`) Arabic–Franco parallel agreement**.

### Breakdown by Phenomenon (`franco_and_cs_dev_evaluation.json`)

| Phenomenon | Correct / Total | Accuracy | Primary Failure Reason |
| --- | :---: | ---: | --- |
| `factual_schedule`, `factual_question`, `factual_instruction` | 17 / 17 | **100.00%** | Strong `OBJECTIVE` prior & factual question/time n-grams |
| `gratitude`, `celebration`, `disappointment` | 4 / 4 | **100.00%** | Explicit lexical cues (`شكرا`, `الحمد لله`, `خيبة أمل`) |
| `emoji` | 8 / 13 | 61.54% | Helps positive/mixed cues, overridden on sarcasm & slang |
| `code_switching` (overall) | 15 / 32 | 46.88% | Zero Latin tokens seen in ASTD train (`0 / 10,006` raw rows) |
| `negation` | 4 / 12 | 33.33% | N-grams fail to flip negated positives (`مفيش`, `مش كويسة`) |
| `slang` | 1 / 3 | 33.33% | Out-of-domain modern slang (`فشخ`, `تجيب الشل`) |
| `intensifier` | 4 / 14 | 28.57% | Consumer intensifiers without domain sentiment bias -> `OBJECTIVE` |
| `mixed_contrast` | 5 / 24 | 20.83% | Positive + negative halves cancel or collapse to `OBJECTIVE` |
| `negation_litotes` | 0 / 3 | **0.00%** | Negated complaints (`ماكانتش وحشة`, `مفيش ولا غلطة`) fail completely |
| `sarcasm` | 0 / 2 | **0.00%** | Literal positive tokens (`برافو`, `أحلى`, `تسلم ايدك`, `تحفة`) dominate |
| `ambivalence` | 0 / 2 | **0.00%** | Balanced uncertainty shifts to `OBJECTIVE`/`NEGATIVE` |

### Key Cross-Module & Downstream Interactions Observed

1. **Out-of-Domain Shift (2013 Political Twitter -> Modern Consumer/Tech Egyptian Arabic):**
   - `Sent_dev_001`: `"المطعم ده أكله حلو أوي والخدمة ممتازة"` (`POSITIVE`) scored `OBJECTIVE: 0.370` vs. `POSITIVE: 0.271`. Consumer-service phrases (`المطعم`, `أكله`, `الخدمة`) are sparse in 2013 political tweets, shifting `char_wb` bias toward `OBJECTIVE`.
2. **Code-Switching OOV Dilution (`arabic_english` `37.50%` accuracy vs. `arabic` `50.00%`):**
   - Because ASTD contains `0` Latin rows, preserved English nouns (`app`, `design`, `update`, `bugs`, `team`, `server`, `login`) add zero sentiment weight and slightly reduce classifier margin on subjective Arabic clauses.
3. **Phase 03 Language Detection & ByT5 Edge Cases Inside Sentiment Flow:**
   - **False Franco trigger on English loanword (`sent_dev_036`):** `"الـ coffee هنا طعمها ممتاز..."` flagged `"coffee"` as Franco, triggered ByT5 cold-load + non-EOS fallback (`ByT5 generation did not emit EOS for Franco segment: 'coffee'`, `1,771.6 ms`), and transliterated `"الـ coffee"` to `"ال كوفي"`.
   - **Unclassified (`UNKNOWN`) Franco tokens left untransliterated:** Tokens absent from Phase 03 Franco lexicons and lacking Arabizi digits—such as `tagroba`, `shoftaha`, `fy` (`sent_dev_012`), `shanta`, `shaklaha` (`sent_dev_022`), `mofeda` (`sent_dev_051`), `gat` (`sent_dev_060`/`066`), and `momtaz` (`sent_dev_052`/`059`)—remained in Latin script inside `processed_text`, creating OOV char n-grams.
   - **Minor ByT5 phonemic slips on colloquial Franco:** e.g., `mat3am -> المتعام`, `bate2a -> بطيقة`, `nedeef -> نديف`, `zedma/zehma -> الزهمة`, `checkout -> شكوت`, `slides -> السليدات`. Remarkably, **char_wb TF-IDF proved highly robust to single-character transliteration variants**, preserving **93.75% (`15 / 16`) exact prediction agreement** between parallel Arabic and Franco pairs (the lone disagreement `pair_07` actually corrected `NEGATIVE` on Franco where pure Arabic leaned `OBJECTIVE`).
4. **Litotes & Sarcasm Polarity Inversions:**
   - `sent_dev_071`: `"مفيش ولا غلطة في الطلب، كل حاجة وصلت سخنة ومظبوطة"` (`POSITIVE`) predicted `NEGATIVE` at `0.6049` probability due to negation + `"غلطة"`.
   - `sent_dev_073`: `"برافو بجد، أحلى خدمة عملاء إنهم يقفلوا السكة في وشك 👏😒"` (`NEGATIVE`) predicted `POSITIVE` (`0.3149`) due to `"برافو"` and `"أحلى"`.

---

## 3. Latency & Resource Profile

Observed on `SentimentClassifier` (CUDA ByT5 loaded lazily only when `LanguageDetector` flags Franco spans):

| Input Mode | Mean Latency (ms) | Notes |
| --- | ---: | --- |
| `arabic` (`n=32`) | **1.60 ms** | Skips ByT5 completely (`process()` not invoked) |
| `arabic_english` (`n=16`) | 111.96 ms | `~1.1–1.7 ms` across `15 / 16` inputs; `sent_dev_036` (`"coffee"`) triggered ByT5 cold-start/retry (`1,771.6 ms`) |
| `franco` (`n=32`) | 565.88 ms | Includes first-call ByT5 cold-load (`5,959.1 ms` on `sent_dev_002`); steady-state `243–614 ms` |
| `franco_english` (`n=16`) | 205.66 ms | Warm ByT5 transliterates Franco spans only, preserving English spans verbatim |
| Overall Mean (`n=96`) | 242.10 ms | Real local inference (`is_simulation=False`) |

---

## 4. Concrete Recommendations for Next Phases

1. **Phase 04B (Transformer Sentiment Fine-Tuning):** Fine-tune an Arabic social-media Transformer encoder (e.g., MARBERTv2 or AraBERT) on `train.csv` with class-weighted focal/cross-entropy loss to resolve `MIXED` contrast, negation scope, litotes, and sarcasm.
2. **Domain Diversification (Future Data Expansion):** Augment or adapt training with non-political Egyptian consumer/product/app reviews so everyday phrases do not drift toward `OBJECTIVE`.
3. **Phase 03 Lexicon Refinement (Incremental Fix):** Add missing high-frequency Franco nouns/verbs (`shanta`, `shaklaha`, `mofeda`, `momtaz`, `tagroba`, `shoftaha`, `fy`, `gat`, `shakar`, `fena`) and safeguard common English café/tech terms (`coffee`, `sound`, `hotel`, `original`, `HR`) in `src/language_detection/`.
