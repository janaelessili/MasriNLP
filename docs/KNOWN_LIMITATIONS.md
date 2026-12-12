# MasriNLP — Known Limitations & Scope Boundaries

Every limitation below is empirically observed from MasriNLP's validation suites, Phase 09 locked independent test evaluations (`5,771` samples), and error audits rather than theoretical speculation.

---

## 1. Transliteration Limitations
1. **Paragraph Length vs. Single-Pass Short Training:** `ByT5-small Expanded` was trained strictly on short sentences (`<= 20` Franco words, `max_new_tokens=320`). Unchunked inference drops EOS rate to `39.22%` on `44–118` word test paragraphs (`56.14%` CER). Chunked `Enhanced Pipeline v2` (`<= 180` chars) fixes output length (`len_ratio = 1.039`, `30.50%` CER) at higher latency (`~1.26 s/paragraph`).
2. **Un-digitized Franco Words & Transliterated Proper Names:** Under conservative protection (`English preservation 98.52%–100%`), proper names (`Hossam Hassan`) or pure-Franco words lacking Arabizi digits or dictionary support (`kolaha`, `henak`, `katabna`) can remain in Latin rather than risk corrupting real English technical terms.
3. **Rare Neural Repetition Loops:** On occasional difficult foreign/mixed segments within long paragraphs (e.g., `efc_14356`), greedy byte decoding emitted repeating vowel characters (`التااااا...`).
4. **Unidirectional Only:** MasriNLP supports Franco-to-Arabic transliteration only; Arabic-to-Franco generation is intentionally unsupported.

---

## 2. Sentiment Analysis Limitations
1. **Low Sensitivity on `MIXED` Sentiment (`40.00%` Locked Test F1):** Weighted AraBERT achieves `72.12%` accuracy / `58.51%` Macro F1 on ASTD test (`n=997`), yet `MIXED` (`n=83`) remains frequently confused with `OBJECTIVE` (`33/83`). Under the frozen uncertainty rule, `27.71%` of `MIXED` examples trigger abstention.
2. **Domain Shift & Sarcasm:** ASTD consists primarily of 2014–2015 political/social Twitter discourse (`66.9%` `OBJECTIVE`) with noisy human labels on event announcements, reducing transfer on modern product reviews with subtle contrast (`"الموبايل حلو بس البطارية ضعيفة"`) and Arabic sarcasm.
3. **Raw Softmax Scores Are Not Guarantees:** Uncalibrated neural confidence scores are moderated via uncertainty thresholds (`p_max >= 0.50`, `margin >= 0.12`) rather than treated as calibrated ground-truth probabilities, though validation-fit temperature scaling (`T=1.063`) improves ECE to `0.0406`.

---

## 3. Intent Recognition & Scope Evaluation Limitations
1. **Saudi MSA Dialect Bias (`MASSIVE ar-SA`):** Training data uses Saudi-localized MSA utterances rather than authentic Egyptian dialect, degrading cross-script Franco-English intents when upstream transliteration leaves English proclitic contexts ambiguous (`zabat` -> `زبات`).
2. **Zero Test Support for `cooking_query` & Rare Classes:** Official `MASSIVE` `test.parquet` has `0` examples for `cooking_query` and small support (`< 10`) on classes like `music_dislikeness` (`0/4`) and `music_settings` (`18.18%` F1).
3. **Rule-Based OOD / Multi-Intent Scope Gaps:** While frozen `ScopeEvaluator` had only `0.03%` (`1/2,974`) false OOD rejections on valid MASSIVE queries, Phase 09 challenge probes proved that regex rules can miss unseen paraphrased OOD domains (credit-card transfer `ch_17`, medical advice `ch_18`), negated second-person imperatives (`ch_15`), and unmarked pure-Arabic multi-intent chains (`ch_19`).
4. **No External Action Execution:** MasriNLP detects intents strictly in advisory mode and never alters alarms, calendars, smart-home state, or accounts.

---

## 4. Infrastructure & Deployment Constraints
- **Single-Worker GPU Footprint:** All 3 Transformer models consume `~2.23 GiB` allocated VRAM (`~5.36 GiB` process RSS CUDA / `~6.10 GiB` CPU). The FastAPI backend intentionally runs with `--workers 1` and bounded `4+4` concurrency (`HTTP 503` overload protection) to prevent multi-process GPU OOM on 6 GiB laptops.
- **No Native Multi-User Auth / Rate Limiting:** Designed strictly for local single-user academic/research execution on `127.0.0.1` / `localhost`.
