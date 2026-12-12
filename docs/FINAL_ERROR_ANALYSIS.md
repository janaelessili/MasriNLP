# MasriNLP — Final Comprehensive Error & Failure Analysis Across Locked Test Sets

Every failure mode documented below comes directly from Phase 09 inspection of locked prediction artifacts ([transliteration_test_predictions.csv](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/transliteration_test_predictions.csv), [sentiment_test_predictions.csv](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/sentiment_test_predictions.csv), [intent_test_predictions.csv](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/intent_test_predictions.csv)) and the Phase 09 supplementary challenge log.

---

## 1. Franco Transliteration Test Failures (`n = 1,800`)

### 1.1 Paragraph Truncation in Unchunked `ByT5-small`
- **Observed Symptom:** Single-pass `ByT5-small Expanded` (`max_new_tokens=320`) reached EOS on only **`39.22%`** (`706/1,800`) of locked test rows and dropped **`312,817`** reference characters (`length_ratio = 0.483`). Because `test.csv` has minimum `44` words (median `73.0`, max `118` words), one generation pass cannot hold full paragraphs within 320 decoder bytes.
- **Concrete Example (`efc_22267`, `79` words):** `pred_byt5_expanded` cut off cleanly mid-clause at `"الشاقة من مكتب"` after emitting ~200 characters, missing the second half of the sentence (`"معتمد و ده حوااااار..."`), whereas chunked `Enhanced Pipeline v2` processed all clauses (`len_ratio = 1.039`).

### 1.2 Conservative `UNKNOWN` Latin Retention vs. Reference Expectations
- **Observed Symptom:** On un-digitized Egyptian Franco words lacking Arabizi digits (`3/7/2/5/6/8/9`) or dictionary support, the detector's conservative protection policy leaves the Latin token intact rather than corrupting real English words. While English preservation is `98.52%`–`100%` in code-switched inputs, it inflates CER on pure-Franco forum paragraphs containing proper names or colloquial vocabulary not in the static Franco lexicon.
- **Concrete Examples:**
  - `efc_28564` (`CER_pipe = 92.55%`): `"1- Hossam Hassan ahlawy 2- Ibrahim Hassan ahlawy 3- Mohamed Abdel Galil..."` — proper football player names lacking Arabizi digits were retained in Latin, whereas `ByT5` hallucinated repeated names (`"احمد عبد العزيز اهلاوى"`).
  - `efc_27402` (`73` words): retained non-digitized Franco words (`almany!`, `laysa laha`, `henak teshoof`, `tekamel fi`, `atmana akon afadtak`) while accurately converting neighboring Franco clauses.
  - `efc_27698` (`70` words): `"nasr"` matched an English lexical check inside `"mabrook el nasr ya masr"`, keeping `"ال nasr"`.

### 1.3 Rare Degenerate Repetition Inside a Long Chunk
- **Concrete Example (`efc_14356`, `82` words, `CER_pipe = 80.06%`):** Inside one transliterated chunk (`"...3ando el tache beta3et el wazifa..."`), `ByT5` generated a repeating vowel loop: `"التاااااااااااااااااااااااااااااا..."`.

### 1.4 Reference-Orthography Normalization Penalties (`29.63% -> 30.50%`)
- **Observed Symptom:** SFT references (`efc_17289`, `efc_20138`, `efc_22267`) frequently write colloquial un-hamzated `"انا"` / `"اى"` / `"دالوقتى"` / `"فى"`, or tatweel (`efc_17468`: `"مســـــاك"`). Display normalization converts `"انا" -> "أنا"`, `"فى" -> "في"`, and removes tatweel, adding `0.87` CER points (`29.63% -> 30.50%`) against unnormalized ground truth.

---

## 2. Sentiment Test Failures (`ASTD n = 997`)

### 2.1 Confident Annotation-Noise Errors (`Gold != Pred` with High Softmax Confidence)
ASTD tweets collected in 2014–2015 include factual event notices or ambiguous headlines human-labeled as `POSITIVE`/`NEGATIVE`:
- `raw_row_id=8901`: `"#يوسف_الحسيني هدف الإخوان في 19نوفمبر الوصول لميدان التحرير والسيطرة عليه #السادة_المحترمون ..."` -> Gold `POSITIVE`, Pred **`OBJECTIVE`** (`score = 0.9707`).
- `raw_row_id=8705`: `"لمن كان يسأل عن عنوان #ديوان_شيبان الذي يقام فيه #درس_الاثنين #الفحيحيل قطعة 9 شارع المخفر #انشر #الكويت ..."` -> Gold `NEGATIVE`, Pred **`OBJECTIVE`** (`0.9689`).
- `raw_row_id=7969`: `"ندوة توقيع رواية \"نادي السيارات\" الليلة السبت السابعة مساءً بفرع مكتبة \"أ\" - داندي مول >> التفاصيل :"` -> Gold `NEGATIVE`, Pred **`OBJECTIVE`** (`0.9668`).

### 2.2 `MIXED` Sentiment Weakness (`F1 = 40.00%`, Support = `83`)
- Confusion matrix shows `MIXED` (`83` test rows) splits heavily into `OBJECTIVE` (`33`), `NEGATIVE` (`11`), and `POSITIVE` (`8`), with `31` true positives. Under frozen uncertainty rules, **`27.71%`** (`23/83`) of `MIXED` tweets trigger abstention (`uncertain`), compared to `8.70%` of `OBJECTIVE`.
- **Concrete Examples:**
  - `raw_row_id=440` (`MIXED`, Pred `OBJECTIVE`, `score=0.4978`, status **`uncertain`**): `"#اكشن_يا_دوري #النصر_الاهلي النصر سوّى شي ماينتسوّى فاز وتصدر رغم كل الصعوبات لكن موتوا ياجماهير حوّى..."`
  - `raw_row_id=916` (`MIXED`, Pred `NEGATIVE`, `score=0.5884`): `"حسبنا الله ونعم الوكيل \" #انتخبوا_العرص ..."` — strongly sarcastic political polarity labeled `MIXED` in source ASTD.
  - Challenge `ch_24` (long product feedback with `"بس لسه فيه bug"`): `AraBERT` still predicted `OBJECTIVE`, confirming weak contrastive technical-review `MIXED` transfer from political Twitter data.

### 2.3 Negation & Contrast Subgroups
- Performance drops sharply on negated (`n=187`, `61.50%` Acc / `55.90%` Macro F1) and contrastive (`n=39`, `53.85%` Acc / `44.36%` Macro F1) tweets compared to `OBJECTIVE` (`80.51%` recall). Notice `raw_row_id=9336` (`"مش كده برضه حيث كده خد دي لحد ما أشوفك على خيرصباح الفل"`, Gold `POSITIVE`, Pred `OBJECTIVE` `0.8912`).

---

## 3. Intent Recognition Test Failures (`MASSIVE ar-SA n = 2,974`)

### 3.1 Systematic Intra-Domain & Boundary Confusions
- **Top Confusion Pairs:** `calendar_set -> calendar_query` (`21`), `transport_ticket -> transport_query` (`18`), `general_quirky -> qa_factoid` (`13`), `calendar_set -> alarm_set` (`11`), `play_music -> music_likeness` (`8`), `calendar_remove -> calendar_query` (`7`).
- **Low-Support Rare Intents:** `music_dislikeness` (`0/4`), `iot_hue_lighton` (`0/3`), `music_settings` (`18.18%` F1, `n=6`), and zero test support for `cooking_query` (`0`).

### 3.2 Unseen Clean Errors Revealing Label Noise vs. True Lexical Ambiguity
- `id=7353`: `"علمني عن أحوال جو الرياض في الأسابيع الجاية"` -> Official gold `email_query`, AraBERT predicted **`weather_query`** (`0.9815`) — genuine MASSIVE gold annotation noise.
- `id=10525`: `"احذف قسط سيارتي من التقويم حقي"` -> Official gold `lists_remove`, AraBERT predicted **`calendar_remove`** (`0.9724`) due to explicit `"من التقويم"` ("from my calendar").
- `id=8188`: `"كم التاريخ"` -> Gold `calendar_query`, Pred `datetime_query` (`0.9693`) — fine-grained boundary overlap across sibling scenarios.
- **False OOD Rejection on Valid Query (`1 / 2,974 = 0.03%`):** `id=11098` (`"امسح قائمة الضرايب من قائمة ألف وتسعمية وتسعين"`) matched the frozen `"الضرايب"` regex while AraBERT correctly predicted `lists_remove` (`0.9556`).

---

## 4. Rule-Based Scope / OOD & Actionability Limits (`Phase 09 Challenge`)

On unseen paraphrased challenge items (`phase09_supplementary_challenge_v1`), regex-based `ScopeEvaluator` missed:
- Paraphrased banking/credit transfer (`ch_17`: `"حولي 5000 جنيه من حساب التوفير لبطاقة الائتمان بتاعتي"`) lacking frozen triggers (`احول`, `حسابي البنكي`).
- Medical symptom/antibiotic query (`ch_18`: `"عندي صداع شديد ودوخة أقدر آخد مضاد حيوي إيه؟"`), unrepresented in frozen OOD rules.
- Negated second-person alarm imperative (`ch_15`: `"مش عايزك تضبط أي منبه..."`) and pure-Arabic multi-action conjunction (`ch_19`: `"اطفي نور الصالة وضبط المنبه الساعة 6 وشغل الراديو"`).

These findings establish clearly why rule-based scope heuristics are an interim safety layer and why dedicated supervised Egyptian OOD + multi-intent detection should replace regex patterns in future work.
