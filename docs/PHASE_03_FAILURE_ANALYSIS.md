# MasriNLP — Phase 03 Benchmark & Failure Analysis

**Benchmark File:** [phase03_dev_benchmark.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/data/custom/phase03_dev_benchmark.json)  
**Frozen SHA-256:** `5267c2829e50f9e237bd6ced0c1cd29556f81eb3c797d6e973c3a275579e004d`  
**Provenance:** `manually_authored_dev_only` (`92` authored examples, `539` labeled tokens across `11` categories; locked test dataset not accessed).  
**Machine-Readable Results:** [phase03_pipeline_benchmark.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/phase03_pipeline_benchmark.json)

> **Methodological Disclosure (Benchmark Freezing & Structural Bug Fixes):**
> The 92-example benchmark was authored and hashed (`5267c282...`) **before** running evaluation. The first evaluation run surfaced 3 structural parser/normalizer bugs via specific examples (`rep_02`, `rep_03`, `rep_04`, `long_02`, `cs_fe_04`, `cs_fe_08`, `cs_afe_09`, `neg_02`). Those 3 structural fixes were applied to code **without adding any out-of-vocabulary benchmark words to lexicons**, and the benchmark was re-run on the exact unchanged SHA-256 file. Both pre-fix and post-fix metrics are reported below; neither represents independent held-out generalization accuracy.

---

## 1. Pre-Fix vs. Post-Fix Benchmark Summary (`92` Examples)

| Metric | Raw ByT5 (`original_text`) | Enhanced Pipeline (Pre-Fix) | Enhanced Pipeline (Post-Fix) |
| --- | --- | --- | --- |
| Sentence Language Accuracy (`92`) | N/A | `88 / 92` (`95.65%`) | **`89 / 92` (`96.74%`)** |
| Tokenization Alignment Mismatches | N/A | `3` (`rep_03`, `rep_04`, `long_02`) | **`0`** |
| Token-Level Language Accuracy | N/A | `509 / 524` (`97.14%`) | **`524 / 539` (`97.22%`)** |
| Token Macro F1 (over gold labels) | N/A | `0.9312` | **`0.9312`** |
| Model Routing Accuracy (`92`) | Always invoked (`100%`) | `88 / 92` (`95.65%`) | **`88 / 92` (`95.65%`)** |
| English Token Preservation (`125`) | `38 / 125` (`30.40%`) | `120 / 125` (`96.00%`) | **`120 / 125` (`96.00%`)** |
| Structured Token Preservation (`28`) | `26 / 28` (`92.86%`) | `28 / 28` (`100.00%`) | **`28 / 28` (`100.00%`)** |
| Reference CER (`84` ref samples) | `39.41%` (`0.3941`) | `3.48%` (`0.0348`) | **`2.82%` (`0.0282`)** |
| Reference WER (`84` ref samples) | `61.28%` (`0.6128`) | `9.03%` (`0.0903`) | **`6.89%` (`0.0689`)** |
| Reference Exact Match (`84` ref samples) | `11.90%` (`10 / 84`) | `66.67%` (`56 / 84`) | **`76.19%` (`64 / 84`)** |

---

## 2. Structural Bugs Exposed & Fixed (Disclosed Examples)

1. **Arabic Punctuation & `\ufeff` Included in `WORD` Regex (`rep_03`, `rep_04`, `long_02`):**
   - `detector.py` originally used `\u0600-\u06FF` and `\uFE70-\uFEFF` inside `WORD`, swallowing `؟` (`U+061F`) into `"project؟؟؟"` / `"خالص؟؟؟؟"` and `\ufeff` (BOM) into `"اروح\ufeff"`.
   - Fixed by restricting Arabic word character ranges (`\u0621-\u065F`, `\u066E-\u06D5`, `\u06FA-\u06FF`, `\uFE70-\uFEFC`) and placing `SKIP` (`[\u200b\u200c\ufeff\u200e\u200f]+`) before `WORD`.
2. **`للـ` Connector Tatweel Stripped (`cs_fe_04`, `cs_fe_08`, `cs_afe_09`, `neg_02`):**
   - `normalizer.py` only preserved `الـ` before Latin words, turning `"للـ server?"` into `"لل server?"`. Fixed by preserving `(?:[وفب]?ال|لل)ـ` connectors before Latin words.
3. **Repeated Punctuation Blocked by `protected_ranges` (`rep_02`, `rep_04`, `long_04`, `long_05`):**
   - `CodeSwitchingHandler` originally placed `PUNCTUATION` tokens in `output_protected_ranges`, preventing `normalize_display` from collapsing `!!!!` -> `!` or `؟؟؟` -> `؟`. Excluding `PUNCTUATION` (while keeping `URL`, `EMAIL`, `NUMBER`, `ENGLISH`, `EMOJI`, `MENTION`, `HASHTAG` protected) resolved all 4 punctuation-normalization mismatches.

---

## 3. Remaining Failure Taxonomy (Post-Fix Run)

### 3.1 English Heuristic & Out-of-Vocabulary Detection Errors (`5` English Preservation Failures, `15` Total Token Errors)

All `3` sentence-level errors and all `5` English preservation failures (`96.0%` preservation = `120 / 125`) stem from two deterministic lexical/heuristic limitations:

1. **Over-broad `franco_orthographic_digraph_cue` (`ay`, `gh`, `ee`) Without English Morphology/Context Guard (`4` failures):**
   - `"Friday"` (`english_04`) -> matched `ay` -> tagged `FRANCO` -> ByT5 output `"فريداي"` (also caused sentence `english_04` to be misclassified `mixed_franco_english` and needlessly invoke ByT5).
   - `"tonight"` (`english_08`) -> matched `gh` -> tagged `FRANCO` -> `"تنيج"` (also broke `english_08` pure-English skip).
   - `"delay"` (`cs_afe_10`) -> matched `ay` -> tagged `FRANCO` -> `"الدلاي"`.
   - `"coffee"` (`num_08`) -> matched `ee` -> tagged `FRANCO` -> `"كوفي"`.
   - *Root cause:* English words commonly contain `-ay`, `-ght`, and `-ee-`, so treating `ay`/`gh`/`ee` as Franco evidence in unlisted words causes false positives—especially inside English-dominant sentences.
2. **Unlisted English Plural / Proper Noun Pulled into `FRANCO` by Contextual Adjacency (`1` preservation failure + `1` non-failing miscategorization):**
   - `"results"` (`cs_afe_02`, plural not in `english_lexicon` even though singular `"result"` was) sat immediately after Franco `"el"` and was pulled into `FRANCO` (`"الرسولتس"`).
   - `"GitHub"` (`cs_fe_08`) was tagged `FRANCO` via neighbor `"3ala"`, though ByT5 happened to emit `"GitHub"` verbatim in Latin characters anyway.
3. **Unlisted Short Words Falling Back to `UNKNOWN` (`6` tokens):**
   - `"tamam"` (`cs_afe_05`), `"b"` (`num_01`), `"discount"` (`num_02`), `"tea"` (`num_08`), `"estana"` (`long_03`), `"le"` (`long_03`) were absent from lexicons and lacked decisive cues, resulting in `UNKNOWN` (`UNKNOWN` precision = `0.3333`). Notice `"tamam"` (`cs_afe_05`) and `"estana"` / `"le"` (`long_03`) were therefore preserved untransliterated in Latin script.
4. **Over-Strict Ambiguous Context Guard (`3` `men` tokens):**
   - `"men"` remained `AMBIGUOUS` in `cs_afe_02` and `long_03` (`2` occurrences) because both sentences also contained `ENGLISH` tokens (`report`, `system`, `deadline`), causing `english_anchors == 0` guard in Pass 2 to block resolution even though `"men"`'s immediate left and right neighbors were both `FRANCO`.

### 3.2 Normalization & ByT5 Output Mismatches (`20 / 84` Reference Mismatches)

Of the `20` cases where `normalized_text != reference_normalized_arabic`:
- **Pipeline / Detection Root Causes (`10` cases):**
  - `5` English preservation failures above (`english_04`, `english_08`, `cs_afe_02`, `cs_afe_10`, and `cs_afe_05` where `tamam` stayed `UNKNOWN`).
  - `1` single-letter Arabic preposition tatweel (`cs_afe_03`): `"لـ ahmed"` lost its tatweel (`"ل ahmed"`) because `_DECORATIVE_TATWEEL_RE` preserves `الـ` and `للـ` before Latin, not 1-letter `لـ`.
  - `4` legitimate Egyptian orthographic differences missed by the conservative display dictionary (`cs_fe_12` `"ساعدنى"` -> missed `"ساعدنى": "ساعدني"`; `cs_afe_07` `"تبعتلى"` -> missed `"تبعتلى": "تبعتلي"`; `struct_02` `"ابعتلى"` -> missed; `franco_09` `"صحبى"` -> short vowel `صاحبي` / `صحبي`; `franco_11` `"كشرى"` -> `"كشري"`).
- **Legitimate ByT5 Lexical / Phonetic Variations (`10` cases):**
  - `franco_10` / `cs_fe_05`: `"enaharda"` -> `"انهاردة"` (missing definite `ال` vs `"النهاردة"`).
  - `cs_fe_09`: `"byef7am"` -> `"بيفحم"` (authored input used `7` (`ح`) instead of `h` (`ه`) for `"بيفهم"` — ByT5 faithfully transliterated `7` to `ح`!).
  - `cs_fe_10`: `"hayet7al"` -> `"هيتحل"`, while reference expected `"والمشكلة هتتحل"` for `"wel issue hayet7al"` (reference wording mismatch vs preserved `"والـ issue هيتحل"`).
  - `cs_afe_03`: `"fa9el"` -> `"فاعل"` instead of `"فاصل"` (ByT5 confused rare Franco digit `9` (`ص`) with `ع`).
  - `struct_04` / `neg_05` / `rep_01` / `amb_03` / `neg_03`: Valid Egyptian spelling alternatives (`"شفت"` vs `"شوفت"`, `"لأ"` vs `"لا"`, `"انام"` vs `"أنام"`, `"وأنت"` vs `"وإنت"`, `"شغاله"` vs `"شغالة"`).

### 3.3 Raw ByT5 Catastrophic Failure Modes Observed (Demonstrating Why Enhancement Is Required)

- **English Repetition Loop (`english_04`):** Raw ByT5 on `"We have a project deadline on Friday."` collapsed into `"و هي أن أو أو أو أو أو ... ."`.
- **English/URL Destruction:** Raw ByT5 preserved only `30.40%` (`38/125`) of English tokens (`"please"` -> `"بلاس"`, `"database"` -> corrupt, `"sara.ahmed@mnu.edu.eg"` -> `"سارة.عحمد@mnu.edu.eg"`).
- **Elongation Amplification (`rep_01`, `rep_02`):** Raw ByT5 echoed elongations verbatim (`"anaaaa 3ayzaaa anaaam"` -> `"اناااا عايزاااا اناام"`, giving `194.57%` raw CER on `repeated_characters` vs `1.09%` enhanced CER).

---

## 4. Recommended Future Improvements (Deferred Beyond Phase 03)

1. Suppress `ay` / `gh` / `ee` Franco digraph guessing inside pure/majority-English contexts or require explicit Arabizi/Franco context before firing `franco_orthographic_digraph_cue`.
2. Add lightweight plural/inflection stripping (`-s`, `-es`, `-ed`, `-ing`) when checking `english_lexicon` so `"results"` matches `"result"`, and recognize capitalized proper nouns/brand acronyms cleanly.
3. Expand `configs/normalization.json` with high-frequency Egyptian `-نى` -> `-ني` (`ساعدنى`, `تبعتلى`, `ابعتلى`) and preserve single-letter `لـ` / `بـ` before Latin tokens (`لـ ahmed`).
4. Relax Pass-2 ambiguous resolution (`men`, `tab`, `we`) to inspect immediate `(left, right)` neighbor pairs even when the broader sentence is code-switched.
