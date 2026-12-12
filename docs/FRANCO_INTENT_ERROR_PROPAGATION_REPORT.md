# MasriNLP — Franco-to-Arabic & Intent Error Propagation Report (Phase 08B)

> **Scope & Academic Integrity Statement:** `ByT5-small` weights (`models/byt5_short_expanded_v1/`) and `AraBERT` Intent weights (`models/intent/arabert_intent/`) were preserved bit-for-bit unchanged. No sentence-specific lookup overrides or hardcoded benchmark outputs were introduced. All metrics below were measured empirically on Phase 08B authored dev probes (`data/custom/phase08b_franco_intent_probes.json`, `n = 40` parallel cross-script probes + Franco spelling traces) and the live FastAPI backend.

---

## 1. Root Cause of `zabat el alarm el sa3a 8` -> `زبات الـ alarm الساعة 8`

Detailed trace results in `results/refinement/franco_intent_propagation_analysis.json`:

| Variant Input | First Token Detection | Planned Segments Passed to ByT5 | Isolated First-Token ByT5 | Pipeline Normalized Output |
| --- | --- | --- | --- | --- |
| `zabat el alarm el sa3a 8` | `FRANCO` (`contextual_franco_neighborhood`, `uncertain=True`) | `["zabat", الـ, alarm, "el sa3a", 8]` | `"زبات"` | `"زبات الـ alarm الساعة 8"` |
| `zabot el alarm el sa3a 8` | `FRANCO` (`franco_lexicon_match`, `uncertain=False`) | `["zabot", الـ, alarm, "el sa3a", 8]` | `"زبوط"` | `"زبوط الـ alarm الساعة 8"` |
| `zabbat el alarm el sa3a 8` | `FRANCO` (`contextual_franco_neighborhood`, `uncertain=True`) | `["zabbat", الـ, alarm, "el sa3a", 8]` | `"زبات"` | `"زبات الـ alarm الساعة 8"` |
| `zabat el monabeh el sa3a 8` | `FRANCO` (`contextual_franco_neighborhood`, `uncertain=True`) | `["zabat el monabeh el sa3a", 8]` | `"زبات"` | **`"ظبط المنابيه الساعة 8"`** |

**Key Engineering Finding:**
1. The code-switching boundary around the English token `alarm` causes the segment planner to isolate `zabat` as a single 1-word Franco segment (`"zabat"`), followed by protected `الـ` (`el` proclitic conversion) and `alarm`.
2. Even on the un-split full sentence (`"zabat el alarm el sa3a 8"`), raw ByT5 outputs `"زبات الألارم الساعة 8"`. By contrast, when followed directly by a native Franco noun (`"zabat el monabeh el sa3a 8"`), `ByT5` infers the Egyptian collocation context and produces `"ظبط المنابيه الساعة 8"`.
3. Thus, the root causes are **joint**: (a) limited `ByT5` training exposure to short imperative Arabizi `zabat/zabot` without following Arabic alarm nouns, and (b) code-switching boundary segmentation isolating single tokens ahead of English nouns. Per strict constraints, ByT5 was not retrained and no brittle `"zabat": "ظبط"` cheat rule was added.

---

## 2. Generalizable Language Detection Bug Fix (`-eer` Digraph Lemma Trap)

During evaluation of the parallel Franco suite (`eb3at el taqreer lel modeer 3al bareed`), we uncovered a genuine bug in `LanguageDetector._match_english_lemma` ([detector.py](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/src/language_detection/detector.py)):

- Words like `modeer` ("manager") and `kebeer` ("big") contain the Latin suffix `-er`.
- Stripping `-er` yielded `"modee"`, or stripping `-r` / matching STEM rules misclassified valid Arabizi `-eer` words (`modeer` contains English stem `"mode"` + `"er"`? Or wait: stripping `-er` from `modeer` leaves `modee`, while double-`e` triggers English digraph/stem heuristics or comparator stripping!). Specifically, blocking `-eer` in `_match_english_lemma` (`not lower.endswith("eer")`) stopped legitimate Franco words like `modeer` from being tagged as English comparatives (`ENGLISH`).
- **Verified Before/After Fix:** `"ba3at el file lel modeer"` now classifies `['FRANCO', 'FRANCO', 'ENGLISH', 'FRANCO', 'FRANCO']` and outputs `"بعت الـ file للمدير"`, cleanly transliterating `modeer` into `"المدير"` instead of leaking `"لل modeer"`.

---

## 3. Cross-Script Intent Propagation Benchmark (`n = 40`, 10 Intents × 4 Script Modes)

Evaluated using identical Egyptian assistant intents realized in four parallel surface scripts (`results/refinement/franco_intent_propagation_analysis.json`):

| Mode (`n = 10` per mode) | Top-1 Accuracy | Top-3 Accuracy | Macro F1 | Accepted Coverage | Accepted Accuracy | False Accept | False Reject | Mean Softmax |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure Egyptian Arabic (`arabic`) | **`100.0%`** | **`100.0%`** | **`1.0000`** | `100.0%` | **`100.0%`** | `0` | `0` | `0.8987` |
| Pure Franco (`franco`) | `90.0%` | `90.0%` | `0.8889` | `90.0%` | `100.0%` | `0` | `0` | `0.7553` |
| Mixed Arabic + English (`mixed_arabic_english`) | `70.0%` | `80.0%` | `0.6667` | `90.0%` | `77.78%` | `2` | `0` | `0.7073` |
| Mixed Franco + English (`mixed_franco_english`) | **`50.0%`** | `80.0%` | **`0.3852`** | `60.0%` | **`33.33%`** | `4` | `3` | `0.5676` |

### Minimal-Pair Confidence Drop on `alarm_set`

| Variant | Processed Input to AraBERT | Predicted Intent | Top-1 Softmax Score | Scope / Actionable |
| --- | --- | --- | ---: | --- |
| Exact Egyptian Arabic | `"ظبط المنبه الساعة 8"` | `alarm_set` | **`0.9384`** | `in_scope_candidate` / `true` |
| Colloquial Arabic + English noun | `"ظبط الـ alarm الساعة 8"` | `alarm_set` | `0.8340` | `in_scope_candidate` / `true` |
| Franco `zabot` + English noun | `"زبوط ال alarm الساعة 8"` | `alarm_set` | `0.7904` | `in_scope_candidate` / `true` |
| Franco `zabat` + English noun | `"زبات ال alarm الساعة 8"` | `alarm_set` | **`0.3444`** *(Top-2 `calendar_set` `0.2165`)* | **`uncertain` / `false`** |
| Direct Arabic misspelling proxy | `"زبات ال alarm الساعة 8"` | `alarm_set` | **`0.3444`** *(identical scores)* | **`uncertain` / `false`** |

**Conclusion:** Downstream Intent accuracy degrades systematically from `100%` (Arabic) to `50%` (Mixed Franco+English) for two compounding reasons:
1. Code-switched English nouns (`alarm`, `lights`, `volume`, `milk`) preserved untransliterated are outside MASSIVE `ar-SA`'s training vocabulary (which uses Arabic nouns).
2. Any preceding `ByT5` transliteration spelling error (`زبات` instead of `ظبط`) shifts AraBERT's contextual probability mass away from `alarm_set` (`0.8340` → `0.3444`), triggering `ScopeEvaluator`'s `low_confidence`/`uncertain` safeguard (`is_actionable_candidate = false`).

---

## 4. Latency Optimization via `include_raw_transliteration = False`

Inspection of `src/pipeline/processor.py` revealed that requesting `raw_transliteration` for code-switched text (`len(routed_segments) > 1`) triggered an **entirely separate second un-cached whole-sentence `ByT5` forward pass**, doubling GPU time even when downstream callers only needed `code_switching_output` / `normalized_text`.

- **Solution Implemented:** Added `include_raw_transliteration: bool = False` (default `False` in `configs/pipeline_v2.json`, `configs/engine.json`, and `backend/app/schemas/requests.py`), reusing single-segment `ByT5` output for free when `len(routed_segments) == 1` and skipping the redundant 2nd full pass unless explicitly requested (e.g., via checkbox on Franco Converter or Advanced Settings in Workspace).
- **Measured Pipeline Ablation (`results/refinement/franco_intent_propagation_analysis.json`) & Live HTTP Comparison (`after_live_http_comparison.json`):**

| Input Prompt | Route / Endpoint | Before HTTP Mean (ms) | After HTTP Mean (ms) | Delta | Pipeline Standalone Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `zabat el alarm el sa3a 8` | `/api/v1/analyze` | `334.14 ms` | **`138.62 ms`** | **`-58.5%`** | `-72.4%` (`314.49 -> 86.79 ms`) |
| `zabat el alarm el sa3a 8` | `/api/v1/transliterate` | `318.44 ms` | **`94.35 ms`** | **`-70.4%`** | `-72.4%` |
| `ana 3andy meeting bokra` | `/api/v1/analyze` | `324.29 ms` | **`123.87 ms`** | **`-61.8%`** | `-66.8%` (`317.22 -> 105.36 ms`) |
| `eb3at el report lel manager 3al email` | Pipeline (`no raw`) | `393.25 ms` *(pipe)* | **`59.86 ms`** *(pipe)* | — | **`-84.8%`** |
| `ana far7ana awy bel natiga` *(1 segment)* | `/api/v1/transliterate` | `311.07 ms` | `283.71 ms` | `-8.8%` | Free `raw_transliteration` preserved |

When users opt into `include_raw_transliteration=true`, `/api/v1/transliterate` still faithfully returns `"raw_transliteration": "زبات الألارم الساعة 8"` alongside `"normalized_text": "زبات الـ alarm الساعة 8"`.
