# MasriNLP — Integrated Unified Engine & Computational Performance Evaluation

- **Artifacts:** [integrated_engine_evaluation.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/integrated_engine_evaluation.json), [computational_performance.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/computational_performance.json), and frozen challenge dataset [phase09_supplementary_challenge.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/data/custom/phase09_supplementary_challenge.json) (`SHA-256: 40faff3b800ea22011cf2f37c901818424ca1055153596295aa4e38be3d5db11`)

---

## 1. Strict Separation of Benchmarks

| Population | Samples | Disclosure | Role in Evaluation |
| --- | ---: | --- | --- |
| Locked Test Sets (`Translit + ASTD + MASSIVE`) | `5,771` | Previously untouched independent datasets | Primary scientific model benchmarks |
| Phase 06 Frozen Dev Set (`phase06_fresh_eval.json`) | `64` | Authored dev benchmark reused for live verification | Regression invariance & latency check |
| **Phase 09 Supplementary Challenge (`v1`)** | **`24`** | **Authored in Phase 09 BEFORE inference; disjoint from all test/dev sets** | End-to-end code-switching, structured tokens, oracle error propagation, guards, and OOD stress tests |

---

## 2. Phase 09 Supplementary Challenge Findings (`n = 24` Authored Probes)

1. **Input Validation Guards (`100%` Pass):** Empty string (`""`), whitespace-only (`"   \n\t "`), and oversized `2,005`-character strings were cleanly rejected with explicit `ValueError` validation guards.
2. **Structured & English Token Protection (`100.0%`):** All **`40 / 40`** target tokens across URLs (`https://masrinlp.eg/release`), mentions (`@support_team`), hashtags (`#MasriNLP`), numbers (`1500`, `5000`, `6`, `2`, `10`), emails (`sara.ali@company.org`), emojis (`😡`, `🚀`), and English words (`meeting`, `backend`, `team`, `invoice`, `checkout`, `payment`) survived intact (`0` UTF-8/NFD character-offset errors).
3. **Language Detection Schema Comparison (`58.33%` strict / `95.83%` aligned):** All Franco, English, and Franco-English cases matched their exact label, while `10/24` items containing Arabic script returned the intentional script-only label `"arabic_script"` rather than dialect-claiming `"arabic"`.
4. **Upstream Error Propagation (`9` Paired Oracle-Arabic vs. Pipeline-Franco/CS Inputs):**
   - **Sentiment:** **`9 / 9` (`100%`)** exact sentiment agreement between pipeline-transliterated Franco/mixed inputs and ideal Oracle Egyptian Arabic equivalents!
   - **Intent:** **`8 / 9` (`88.89%`)** exact intent agreement across `oracle -> pipeline` pairs (`ch_23` `el gaw fe eskenderia...` -> `weather_query`; `ch_07` `sa7eeny...` -> `alarm_set`; `ch_09` `deefly meeting...` -> `calendar_set`; `ch_11` `eb3at el invoice...` -> `email_sendemail`). Only the multi-intent prompt `ch_20` disagreed on top-1 (`iot_hue_lighton` vs. `alarm_remove`), where neither single label captures three simultaneous actions.
5. **Actionability & Scope Limits on Unseen Challenge Phrasing (`65.22%` actionability / `69.57%` scope-group):** Because `ScopeEvaluator` relies on frozen regex patterns rather than a learned OOD classifier, freshly authored paraphrases lacking earlier dev trigger stems—such as `ch_17_ood_banking` (`حساب التوفير لبطاقة الائتمان`), `ch_18_ood_medical` (`عندي صداع شديد... آخد مضاد حيوي إيه؟`), and negated 2nd-person imperative `ch_15` (`مش عايزك تضبط أي منبه`)—were marked `in_scope_candidate` (`is_actionable_candidate=True`). Similarly, Arabic-only sentiment errors occurred on negated complaints (`ch_03`: `NEGATIVE -> OBJECTIVE`), medical distress (`ch_18`), and long mixed technical feedback (`ch_24`: `MIXED -> OBJECTIVE`).

---

## 3. Live Phase 06 Frozen Dev Re-Check (`n = 64`, Disjoint Regression Check)

- Structured token preservation: **`100.0%`**
- English token preservation: **`98.52%`**
- Sentiment accuracy (`63` labeled): **`82.54%`** (`55.28%` Macro F1)
- In-scope actionable intent accuracy: `67.86%`
- Special non-actionable/OOD false-acceptance rate: `20.00%`

---

## 4. Computational Performance & Memory Benchmark (CUDA vs. CPU)

Hardware: `NVIDIA GeForce RTX 3060 Laptop GPU` (`6,143.5 MiB` total VRAM), Windows 10/11, Python `3.11.9`, `torch 2.5.1+cu121`.

| Measurement | CUDA (`RTX 3060`) | CPU (`i7-12650H`) | Notes |
| --- | ---: | ---: | --- |
| Engine Shell Init (lazy, no model weights) | `0.22 ms` | `0.39 ms` | Zero eager RAM/VRAM spike |
| Cold Arabic Request (loads both AraBERTs, skips ByT5) | `3,622.39 ms` | `1,538.21 ms` | One-time model load (`load_count=1`) |
| Cold Franco Request (lazily loads ByT5) | `883.94 ms` | `1,569.72 ms` | One-time `ByT5` load |
| **Warm Arabic (skips ByT5, `n=10`)** | **`11.42 ms`** *(med `11.33`, p95 `12.18`)* | **`53.80 ms`** *(med `54.07`, p95 `54.67`)* | **`4.71x`** CUDA speedup |
| **Warm Franco / CS Default (`include_raw=false`, `n=10`)** | **`177.66 ms`** *(med `146.85`, p95 `287.34`)* | **`754.91 ms`** *(med `872.38`, p95 `1017.64`)* | **`4.25x`** CUDA speedup |
| Warm Franco + Opt-in Raw Pass (`include_raw=true`, `n=10`) | `361.45 ms` | `1,360.75 ms` | Opt-in raw overhead: `+183.80 ms` GPU / `+605.84 ms` CPU |
| Combined 20 Warm Mixed Requests | `94.54 ms` *(med `41.04`)* | `404.36 ms` *(med `181.54`)* | Heterogeneous workload mix |
| **8 Concurrent Mixed Requests (`4` threads)** | **`803.55 ms` wall** (`100%` ok) | **`2,448.74 ms` wall** (`100%` ok) | `load_count = 1` per model, `0` fallbacks |
| **Peak Process RSS / Peak CUDA Allocated VRAM** | `5,356.71 MiB` RSS / **`2,232.92 MiB`** VRAM (`2,400 MiB` reserved) | `6,095.34 MiB` RSS / `0 MiB` VRAM | Fits comfortably within `6,143.5 MiB` GPU ceiling (`36.3%` allocated) |
