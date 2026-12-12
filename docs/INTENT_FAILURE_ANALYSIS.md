# MasriNLP — Intent Failure Analysis & Adaptation Assessment (Phase 05)

This report analyzes systematic error patterns across **MASSIVE `ar-SA` validation (`362 / 2,033` AraBERT errors in [validation_misclassifications.csv](../results/intent/validation_misclassifications.csv))** and our **frozen 136-item Egyptian Arabic, Franco, and OOD dev benchmark ([franco_and_cs_dev_predictions.csv](../results/intent/franco_and_cs_dev_predictions.csv))**.

---

## 1. MASSIVE Validation Confusion Patterns (`n = 2,033`)

Confusion heatmap ([intent_confusion_matrix_top16.png](../reports/intent/intent_confusion_matrix_top16.png)) and [validation_metrics.json](../models/intent/arabert_intent/validation_metrics.json) highlight four primary validation error modes:
1. **Fine-Grained Intra-Scenario Sibling Confusion (`10 / 15` top pairs):**
   - `transport_ticket -> transport_query` (`9`), `calendar_query <-> calendar_set <-> calendar_remove` (`21` total across calendar triples), `takeaway_query -> takeaway_order` (`5`, e.g., `id=1023` `"بيت الشواية سفري"`), `play_radio -> play_music` (`5`), and `play_music -> play_podcasts` (`5`).
2. **Catch-All `general_quirky` Boundary Ambiguity (`50.0%` `general` accuracy):**
   - `general_quirky` frequently collides with `qa_factoid` (`8`), `news_query` (`6`), `qa_definition` (`5`), and `calendar_query` (`5`).
3. **Sparse Minority Classes & Zero-Val Support:**
   - `music_dislikeness` (`14` train, `2` val) achieved `0.0` F1 on validation (`id=1179` `"لا تشغلي ابدا اي دولة"`, `id=1698` `"أنا لم تعجبني الاغنية قفلها"` predicted `music_settings` closely against margin `0.0034`).
   - `audio_volume_other` has `18` train samples and **`0` official validation samples**.
4. **Upstream SLURP Translation & Annotation Noise:**
   - Literal Arabic translations such as `id=1122` *"العب سيدة كيني روجرز الآن"* (*Play "Lady" by Kenny Rogers* -> Arabic `"العب"` strongly cues `play_game`), English-only residuals (`"leviathan"`, `"shakira"`), and label anomalies (`id=511` `"من محمد عبدو"` annotated as `weather_query` while AraBERT predicted `music_query`) cap clean ceiling accuracy.

---

## 2. Egyptian Arabic, Franco & Code-Switching Bottlenecks (`n = 136` Dev Benchmark)

1. **Why `franco_english` Scored `22.22%` (`4 / 18`) vs. Pure `arabic` (`86.67%`) & `franco` (`70.83%`):**
   - Inspecting `franco_and_cs_dev_predictions.csv` reveals an **upstream Phase 03 code-switching over-transliteration failure**: whenever Franco determiner proclitics (`el`, `lel`) preceded common English assistant nouns (`el alarm`, `lel lights`, `el inbox`, `el traffic`, `el calendar`, `el lecture`, `coffee`), Phase 03 routed or glued English words into ByT5 phonetic approximations—producing corrupted non-Arabic spellings such as `"للألارم"`, `"السمارت ليجتس"`, `"لليجتش"`, `"انبوك"`, `"الترفيك ع البريدج"`, and `"اللكتر"` (`int_dev_066..079`). Neither AraBERT (`22.22%`) nor Logistic Regression (`22.22%`) recognized those phonetic corruptions.
   - Similarly, Phase 03 false-triggered ByT5 on `"coffee"` (`int_dev_053`, `int_dev_104`, `1,658–1,691 ms` latency non-EOS fallback).
2. **Colloquial Egyptian Verb Polysemy (`int_dev_021`, `027`, `046`):**
   - Egyptian `"علي الصوت"` was confused with `"على"` / lowered (`audio_volume_down` predicted ahead of `audio_volume_up`), and `"افتحلي نور"` leaned toward `iot_hue_lightup` instead of `iot_hue_lighton`.
   - Rare/unlisted Franco tokens left in `UNKNOWN` (`"bekamm"`, `"dollar"`, `"etlob"`, `"zabot"`) degraded downstream classification (`int_dev_046`, `int_dev_068`).
3. **Closed-Set Overconfidence on Negated Sentiment Statements & OOD Requests (`75%` False-Confident):**
   - Because MASSIVE contains only single-intent positive/imperative tool utterances, negative complaints explicitly refusing action still trigger topical domain neurons strongly—for example, `int_dev_089` (*"الجو وحش وممطر أوي النهاردة والبرد بيجيب اكتئاب بس أنا مش بسأل على توقعات الطقس"*) predicted `weather_query` at `0.9159` softmax probability!
   - Likewise, true OOD commands mentioning `"أحجز"`, `"email"`, or `"كلمة السر"` trigger closed-set siblings (`email_addcontact`, `calendar_set`, `social_post`) at `0.61–0.79` uncalibrated probability (`6 / 8` OOD items not caught by threshold `0.40`).
   - Multi-intent queries (`"صحيني الساعة سبعة وطفي النور بتاع الصالة"`) predict one valid intent confidently (`12 / 12` Top-1 match to one clause), leaving the second action in rank #2/#3 (`5 / 12` Top-3 full recall).

---

## 3. Dialect Adaptation Recommendation

While **Saudi `ar-SA` MASSIVE -> Egyptian Arabic transfer achieved `86.67%` Top-1 (`96.67%` Top-3) on clean colloquial Arabic and `70.83%` Top-1 (`91.67%` Top-3) on pure Franco**, `franco_english` (`22.22%`) and OOD/negation handling (`25%` rejection) show that **a dedicated future Egyptian Dialect + Code-Switched Adaptation & OOD Rejection Phase (or Phase 03 detector lexicon refinement)** is strongly recommended before claiming reliable Egyptian OOD safety. Specifically:
1. Protect core English smart-assistant nouns (`alarm`, `lights`, `inbox`, `calendar`, `traffic`, `coffee`, `forecast`, `events`, `dim`) inside `src/language_detection/` so Phase 03 renders `"الـ alarm"` / `"للـ lights"` cleanly instead of phonetic ByT5 corruptions.
2. Curate an authentic, human-reviewed Egyptian + code-switched adaptation set (with explicit `out_of_domain` and `multi_intent` negative classes in strictly disjoint train/eval groups) rather than synthesizing noisy labels or tuning on this frozen dev set.
