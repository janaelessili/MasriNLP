# MasriNLP — Model Cards

This document summarizes every trained neural model, classical classifier, and rule-based baseline integrated into MasriNLP, explicitly separating **Validation**, **Independent Test**, and **Authored Development** evidence.

---

## 1. Franco-to-Arabic Transliteration — `ByT5-small Expanded` *(Selected Primary Model)*

- **Base Model:** `google/byt5-small` (~299.6M parameters, byte-level encoder–decoder Transformer, Apache-2.0)
- **Local Artifact Path:** `models/byt5_short_expanded_v1/` (`model.safetensors`, FP32, `1,198.57 MB`)
- **Training Data:** `12,412` short-text Egyptian Franco–Arabic pairs filtered from `MBZUAI-Paris/Egyptian-SFT-Mixture` (`transliteration_efc`, excluding `2` manual audit rows).
- **Training & Decoding Settings:** `2` epochs (`6,206` optimizer updates), batch `4`, `lr=5e-5` cosine warmup, greedy decoding (`num_beams=1`, `max_new_tokens=320`, prefix `"transliterate Franco to Egyptian Arabic: "`).
- **Evaluation Results:**
  - *Short-Text Validation (`n=1,692`, <=20 words):* **`9.49%` CER**, `37.13%` WER, `9.81%` Exact Match, `99.94%` EOS.
  - *Locked Independent Test (`n=1,800` paragraphs, `44–118` words):* Unchunked single-pass `ByT5`: `56.14%` CER (`39.22%` EOS due to 320-byte truncation); **Chunked `Enhanced Pipeline v2` (`<=180` char Franco spans): `30.50%` CER** (`29.63%` pre-display-norm), outperforming Rule-Based (`36.46%`), Seq2Seq BiLSTM (`94.01%`), and `ByT5 Pilot` (`68.06%`).
- **Intended Use & Limitations:** Designed for short conversational Franco/Arabizi phrases and chunked code-switched text. Does not convert proper names or un-digitized English-looking words conservatively protected against corruption.

### Baseline Comparisons (Frozen in `models/` for Academic Benchmarking)
- **Rule-Based Baseline** (`models/rule_based/`): Multi-character/digit heuristic rules + Egyptian lexicon (`35.86%` short val CER / `36.46%` test CER).
- **Seq2Seq BiLSTM + Attention** (`models/seq2seq_lstm/best.pt`, Epoch `13`, `883,831` trainable params): Character-level LSTM encoder–decoder trained from scratch; suffers severe sequence repetition (`92.27%` val CER / `94.01%` test CER).
- **`ByT5-small` Short Pilot** (`models/byt5_short_pilot_v1/`): Initial `1,024`-sample / `3`-epoch pilot (`17.74%` full val CER / `68.06%` test CER).

---

## 2. 4-Class Sentiment Analysis — `AraBERTv02-Twitter Weighted CE` *(Selected Primary Model)*

- **Base Model:** `aubmindlab/bert-base-arabertv02-twitter` (`135.2M` parameters, rev `0decc2e761667f0aea7aa94546ada5a32a6e5bb8`, AraBERT Software License Agreement)
- **Local Artifact Path:** `models/sentiment/arabert_twitter/` (`model.safetensors`, `540.81 MB`)
- **Label Schema:** `POSITIVE`, `NEGATIVE`, `MIXED` *(ASTD `NEUTRAL` per EMNLP 2015)*, `OBJECTIVE`
- **Training Data & Setup:** ASTD cleaned `train.csv` (`7,979` tweets), weighted cross-entropy (`sqrt_inverse_freq`: `POS=1.328, NEG=0.914, MIXED=1.300, OBJ=0.458`), FP16, `max_length=128`, `lr=2e-5`, best checkpoint at **Epoch 2**.
- **Evaluation Results:**
  - *ASTD Validation (`n=997`):* `73.72%` Acc, `60.59%` Macro F1, `45.81%` `MIXED` F1.
  - *ASTD Locked Test (`n=997`):* **`72.12%` Acc** (`95% CI [69.25, 74.81]`), `60.49%` Bal Acc, **`58.51%` Macro F1**, `40.00%` `MIXED` F1, **`0.0495` ECE** (`0.0406` w/ val-fit `T=1.063`). Significant gain over Logistic Regression (`59.68%` Acc, `McNemar p = 2.0281e-15`).
  - *Frozen Uncertainty Filter (`p_max >= 0.50`, `margin >= 0.12`):* **`76.10%` accepted Acc** at `88.97%` coverage (`11.03%` uncertain).
- **Selected Classical Alternative (`models/sentiment/logistic_regression/`):** TF-IDF char n-grams (`C=1.0`, balanced weights) — `59.68%` test Acc, `43.47%` Macro F1 (`~1 ms` CPU inference).

---

## 3. 60-Class Intent Classification — `AraBERTv02-Twitter Intent` *(Selected Primary Model)*

- **Base Model:** `aubmindlab/bert-base-arabertv02-twitter` (separate fresh 60-class head initialized from base MLM)
- **Local Artifact Path:** `models/intent/arabert_intent/` (`model.safetensors`, `540.98 MB`)
- **Taxonomy:** `60` official MASSIVE intents across `18` domains (`cooking_query` has `4` train rows, `0` official test rows)
- **Training Data & Setup:** Clean `train.csv` (`11,165` MASSIVE `ar-SA` utterances, `349` val-overlaps purged), `sqrt_inverse_freq` weighting, FP16, `max_length=96`, best checkpoint **Epoch 5**.
- **Evaluation Results:**
  - *MASSIVE Validation (`n=2,033`):* `82.19%` Top-1, `93.41%` Top-3, `76.87%` Macro F1 (`59` supported).
  - *MASSIVE Locked Official Test (`n=2,974`):* **`82.55%` Top-1**, **`94.05%` Top-3**, **`77.34%` Macro F1 (`59`)** / `76.05%` (`60`).
  - *Clean Strictly Unseen Test Subset (`n=2,690`, excluding `284` norm overlaps):* **`82.08%` Top-1**, **`93.64%` Top-3**, **`75.97%` Macro F1 (`59`)** (`McNemar p = 4.3489e-12` vs. LogReg `77.03%`).
- **Advisory Safety Architecture:** Paired with non-executing `ScopeEvaluator` (`0.03%` false OOD rate on valid MASSIVE test utterances); MasriNLP never executes device or account actions.
- **Selected Classical Alternative (`models/intent/logistic_regression/`):** Word+char TF-IDF (`C=3.0`, balanced) — `78.04%` test Top-1 (`77.03%` unseen).
