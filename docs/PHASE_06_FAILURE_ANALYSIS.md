# MasriNLP — Phase 06 Failure Analysis & Remaining Limitations

This analysis documents all observed failure modes across the untouched Phase 03/04A/05 benchmarks ([results/engine/before_after_existing_benchmarks.json](../results/engine/before_after_existing_benchmarks.json)) and the frozen disjoint 64-example Phase 06 evaluation set ([results/engine/phase06_fresh_eval_results.json](../results/engine/phase06_fresh_eval_results.json)).

---

## 1. Language Detection & Code-Switching Edge Cases

1. **Unseen English Nouns Paired with Egyptian Proclitics (`2 / 135` tokens lost on fresh eval, `1.48%` loss):**
   - `p06_fe_07` (`"7ot el milk wel bread fel shopping list"`): `milk`, `shopping`, `list` were preserved cleanly (`الـ milk ... في الـ shopping list`), whereas `bread` after `wel` fell outside the bounded English lexical set and was transliterated (`والبريد`).
   - `p06_fe_09` (`"check el results 3al dashboard bokra el sob7"`): `check` and `results` were preserved, whereas `3al dashboard` fused into `عالداشبورد`.
2. **Diacritic & Accent Characters vs. `FRANCO` Routing (`1 / 64` routing mismatch):**
   - On `p06_nfd_02` (`"Re\u0301sume\u0301 el project fel email please"`), `_nfc_with_offset_map()` kept **zero** (`0`) offset invariance errors (`28 -> 0`), and all ASCII English tokens (`project`, `email`, `please`) were preserved, but non-ASCII `Résumé` prevented `ByT5` invocation when expected under the Franco-mixed label (`p06_nfd_02` still scored top-3 `email_sendemail` #2).
3. **Mixed Sentence-Level Labeling vs. Structured Tokens (`64.06%` fresh sentence-level exact label):**
   - Inputs containing structured tokens (`500`, `https://...`, `@karim_dev`, `#MasriNLP`) or borrowed loanwords alongside a single dominant language frequently emit a mixed sentence summary tag even though **100%** of structured tokens and **98.52%** of English tokens are routed accurately (`model_routing_accuracy = 98.44%`).

---

## 2. ByT5 Transliteration & Cross-Script Intent Limitations

Because existing neural weights were kept strictly frozen (`Do not retrain`), three structural bottlenecks persist:

1. **Colloquial Egyptian Verb & Loanword OOVs in `ByT5`:**
   - Uncommon Franco verbs or digits occasionally map inaccurately (`7ot -> حت`, `etfa -> اتفى`, `def -> ديف`, `geneh -> geneh`), degrading downstream intent matching — for example, `p06_pair_03_fr` (`"el euro 3amel kam geneh masry el naharda?"` → `"ال euro عامل kam geneh مصري النهاردة ?"`) predicted `qa_factoid` instead of `qa_currency`.
   - Occasionally conservative ambiguity guards retain an OOV Franco word verbatim (`p06_pair_05_fr`: `wesel bared`), producing `OBJECTIVE` or shifting parallel pair consistency slightly (`Phase 04A`: `93.75% -> 87.50%` agreement, with unchanged `76.04%` overall accuracy).
2. **Arabic-Only Pretraining of `AraBERT` (`ar-SA` MASSIVE & ASTD) on Preserved English Tokens:**
   - Preserving genuine English keywords nearly doubled `franco_english` intent accuracy (`22.22% -> 38.89%` on Phase 05; `50.00% -> 60.00%` on the fresh set). However, when a sentence is mostly English (`p06_en_06`: `"What is the weather forecast for Cairo on Saturday morning?"` → `play_audiobook`; `p06_fe_08`: `"def el deadline lel presentation fel calendar"` → `play_podcasts`), the Arabic-trained WordPiece classifier lacks English task vocabulary.
3. **Saudi MSA (`MASSIVE ar-SA`) vs. Egyptian Colloquial Phrasing:**
   - `p06_ar_11` (`"شيكلي على الكالندر بتاعت الأسبوع الجاي"`) predicted `calendar_set` (#1) with gold `calendar_query` at rank #2.
   - `p06_pair_02_ar` (`"علي صوت الراديو شوية مش سامع حاجة"`) predicted `audio_volume_down` (#1) with `audio_volume_up` at rank #2.
   - Also note `music_dislikeness` still has **0** validation samples in MASSIVE `ar-SA`.

---

## 3. Intent Scope & Out-of-Domain Reliability Limits

Decoupling `ScopeEvaluator` (`in_scope_candidate`, `uncertain`, `ambiguous`, `possible_out_of_scope`, `possible_multi_intent`, `non_actionable_candidate`) outside MASSIVE IDs reduced false actionable acceptance on Phase 05's `48` special items from **`72.92% -> 0.00%`** (`48/48` flagged, top-3 candidates retained), with `+2.27%` in-scope rejection (`13.64% -> 15.91%`). On the fresh disjoint evaluation set, `in_scope_false_rejection_rate` improved (`32.14% -> 25.00%`), **however `7 / 35` (`20.00%`) special cases were still falsely accepted**:

- **Descriptive Topical Statements Without Contrast Markers:**
  - `p06_ar_09`: `"المواصلات في وسط البلد زحمة جدا ومقرفة النهاردة"` → `in_scope_candidate` (`transport_traffic`)
  - `p06_ar_10`: `"الجو لطيف النهاردة في المعادي والشمس طالعة"` → `in_scope_candidate` (`weather_query`)
  - `p06_fe_12`: `"el coffee shop da gamed bas el prices ghalya"` → `in_scope_candidate` (`iot_coffee`)
  - `p06_pair_05_ar`/`fr`: `"التوصيل اتأخر ساعتين والأكل وصل بارد"` → `in_scope_candidate` (`takeaway_query` / `takeaway_order`)
  - `p06_pair_06_ar`/`fr`: `"الشاشة ألوانها تحفة بس البطارية بتخلص بسرعة"` → `in_scope_candidate` (`iot_hue_lightchange` / `play_music`)
- **Scientific Finding:** Pattern guards reliably catch explicit contrastive negations (`"بس أنا مش بسأل..."`), social greetings, multi-action conjunctions, and clear OOD topics (banking/medical/coding/passwords), **but cannot solve open-set intent detection for ordinary descriptive opinions**. Additionally, `25.00%` of short valid requests missing explicit verbs or hitting AraBERT score margins are flagged conservatively (`uncertain`/`ambiguous`). True Egyptian open-set robustness requires labeled Egyptian intent + negative-class data rather than heavier rules.

---

## 4. Sentiment & Calibration Limitations

Across `63` sentiment-labeled examples in the fresh evaluation set (`82.54%` accuracy, `0.5528` Macro F1):

1. **Contrastive `MIXED` Opinions (`بس`):** Product reviews combining praise and criticism frequently collapse into `POSITIVE` or `OBJECTIVE` (`p06_ar_08`, `p06_pair_06_ar`, `p06_pair_06_fr` → `POSITIVE`; `p06_fe_12` → `OBJECTIVE`).
2. **Implicit / Descriptive Negative Complaints & Contrastive Clauses:** `p06_pair_05_ar`/`fr` (`"التوصيل اتأخر ساعتين والأكل وصل بارد"`) and `p06_sc_01`/`02` (`"الجو وحش... بس أنا مش بسأل..."`) predicted `OBJECTIVE`.
3. **English-Only Sentiment:** `p06_en_07` and `p06_en_08` predicted `OBJECTIVE` while properly emitting an unsupported-English warning.
4. **Sarcasm & Uncalibrated Scores:** Sarcastic irony remains poorly captured without pragmatic context, and `softmax_probability` values remain uncalibrated model scores rather than calibrated correctness probabilities.

---

## 5. Recommendation on Future Model Training

A dedicated future dialect-adaptation phase (**separate from Phase 06**) is empirically justified and recommended if higher accuracy is required before open-world deployment:
- Fine-tune/adapt the intent classifier on authentic human-annotated **Egyptian Arabic + Franco-English + non-actionable/OOD negative examples** (or an explicit bilingual backbone) rather than extending heuristic dictionaries further.
- Expand balanced `MIXED` and implicit-complaint Egyptian sentiment supervision (ASTD contains only `8.3%` `MIXED` tweets).
