# MasriNLP — Final Independent Franco Transliteration Evaluation (`n = 1,800`)

- **Dataset:** `MBZUAI-Paris/Egyptian-SFT-Mixture` (`transliteration_efc`), [data/splits/test.csv](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/data/splits/test.csv)
- **Locked Test Size:** `1,800` samples (`cda07dfcb153e801067688e71ac65aa650e4b06d7389d5fec466515c3a555dfa`)
- **Primary Artifact:** [transliteration_test_metrics.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/transliteration_test_metrics.json) & [transliteration_test_predictions.csv](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/results/final_evaluation/transliteration_test_predictions.csv)
- **Train/Validation Leakage:** **`0`** across all `30` exact, ID, `group_id`, normalized key, and 12-word shingle checks against both full (`14,434` / `1,816`) and short-text (`12,412` / `1,692`) splits.

---

## 1. Critical Test vs. Training Population Finding

Auditing `data/splits/test.csv` after freezing revealed a crucial structural contrast between the historical short-text training/validation splits and the locked original test split:

| Characteristic | Short-Text Train / Validation (`MasriNLP_05`) | Locked Original Test Split (`data/splits/test.csv`) |
| --- | --- | --- |
| Sample Count | `12,412` train / `1,692` val | `1,800` test (`867` `franco_to_arabic`, `933` `arabic_to_franco`) |
| Franco Word Length (`<= 20` words) | `100%` filtered short candidates (`median = 9`) | **`0` samples** (`0.0%`) |
| Franco Word Length Distribution | Short conversational utterances | **Min `44` words**, Median `73.0`, Mean `73.48`, P95 `86.0`, Max `118` (`1,753` >60w, `47` 21–60w) |
| Arabic Reference Character Length | Short utterances | **Median `331.0` chars**, Max `602` chars (`598,376` total ref chars) |
| Targets Containing Embedded Latin | Rarely present in short-text slice | **`262` / `1,800` (`14.56%`)** references contain Latin words/markers |

Because standalone `ByT5-small` (`models/byt5_short_expanded_v1/`) was trained exclusively on short utterances (`<= 20` Franco words) and frozen with `max_new_tokens=320`, evaluating raw single-pass `ByT5` on multi-sentence paragraphs forces `320`-byte output truncation (`60.78%` non-EOS premature cutoff!). Conversely, `Enhanced Pipeline v2` chunks Franco spans automatically (`max_franco_chunk_chars=180`), evaluating the frozen model in a deployment-faithful manner while preserving non-Franco tokens. Both raw single-pass `ByT5` and chunked `Enhanced Pipeline v2` are reported below without exclusion.

---

## 2. Locked Independent Test Results (`n = 1,800`)

Evaluated under `NFC` + collapsed-whitespace text normalization (`exact_match` Wilson `95%` CI, CER/WER `1,000`-resample bootstrap `95%` CIs):

| System / Baseline | CER ↓ (95% Bootstrap CI) | WER ↓ (95% CI) | Exact Match ↑ | EOS Rate ↑ | Pred / Ref Len Ratio | Mean Latency (ms/item) |
| --- | --- | --- | --- | --- | --- | --- |
| **Rule-Based Baseline** (`models/rule_based/`) | `36.46%` `[36.25, 36.68]` | `99.39%` `[98.75, 100.03]` | `0.00%` | N/A | `1.193` | `0.59` |
| **Seq2Seq BiLSTM + Attention** (`best.pt`, Ep 13) | `94.01%` `[89.41, 98.53]` | `125.44%` `[120.20, 130.51]` | `0.00%` | `69.50%` (`1251/1800`) | `1.634` | `19.14` |
| **ByT5-small Short Pilot** (`max_new_tokens=320`) | `68.06%` `[67.63, 68.49]` | `82.55%` `[82.17, 82.94]` | `0.00%` | `85.61%` (`1541/1800`) | `0.382` | `222.66` *(batch)* / `1213.67` *(n=50 single)* |
| **ByT5-small Expanded (Selected, Single-Pass)** | `56.14%` `[55.68, 56.57]` | `70.07%` `[69.58, 70.57]` | `0.00%` | `39.22%` (`706/1800`) | `0.483` | `227.32` *(batch)* / `1641.17` *(n=50 single)* |
| **Enhanced Pipeline v2 (`code_switched_raw_norm`)** | **`29.63%`** `[29.14, 30.17]` | **`52.19%`** `[51.60, 52.82]` | `0.00%` | Chunked | `1.041` | `1258.09` *(single)* |
| **Enhanced Pipeline v2 (`normalized_text` Display)** | **`30.50%`** `[30.01, 31.02]` | `55.99%` `[55.42, 56.61]` | `0.00%` | Chunked | `1.039` | `1258.09` *(single, med `1137.64`)* |

> **Historical Reference Comparison (Validation vs. Test):** On short-text validation (`n=1,692`), single-pass `ByT5-small Expanded` achieved `9.49%` CER / `37.13%` WER / `9.81%` Exact Match / `99.94%` EOS. The degradation to `56.14%` single-pass CER on `data/splits/test.csv` is almost entirely driven by byte-budget deletion (`312,817` deletions out of `335,915` char edits vs. `19,377` substitutions and `3,721` insertions). Chunked `Enhanced Pipeline v2` restores output length (`ratio = 1.039`) and drops deletions by `94.9%` (`312,817 -> 16,099`), cutting CER by **`25.64` percentage points** vs. single-pass `ByT5 Expanded`.

---

## 3. Character & Word Edit Decomposition

| System | Ref Chars | Pred Chars | Insertions | Deletions | Substitutions | Matches | Word Edits (Total / Ref Words) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rule_based` | `598,376` | `714,121` | `128,010` | `12,265` | `77,897` | `508,214` | `114,040 / 114,739` (`1.153` len ratio) |
| `seq2seq_lstm` | `598,376` | `977,596` | `424,137` | `44,917` | `93,456` | `460,003` | `143,928 / 114,739` (`1.641` len ratio) |
| `byt5_short_pilot` | `598,376` | `228,377` | `3,381` | `373,380` | `30,500` | `194,496` | `94,718 / 114,739` (`0.387` len ratio) |
| `byt5_short_expanded` | `598,376` | `289,280` | `3,721` | `312,817` | `19,377` | `266,182` | `80,400 / 114,739` (`0.492` len ratio) |
| `enhanced_pipe_v2_cs` | `598,376` | `623,163` | `39,930` | `15,143` | `122,224` | `461,009` | `59,883 / 114,739` (`1.009` len ratio) |
| `enhanced_pipe_v2_norm` | `598,376` | `621,696` | `39,419` | `16,099` | `126,985` | `455,292` | `64,237 / 114,739` (`1.009` len ratio) |

> Notice why `enhanced_pipeline_v2_code_switched_raw_norm` achieves lower CER (`29.63%`) and WER (`52.19%`) against original targets than `normalized_text` (`30.50%` / `55.99%`): Egyptian SFT reference targets frequently omit initial hamza (`انا`, `انت`, `اكبر`) and write final alef maksura (`فى`, `على`, `دى`, `اى`), whereas display normalization standardizes `أنا` / `في` / `دي`.

---

## 4. Paired Bootstrap Significance Deltas (`1,000` Resamples)

| Comparison | CER Delta (`95%` CI) | WER Delta (`95%` CI) |
| --- | --- | --- |
| `byt5_expanded - rule_based` | `+19.68 pts` `[+19.23, +20.15]` *(length truncation hurt single-pass raw ByT5)* | **`-29.32 pts`** `[-30.03, -28.64]` |
| `byt5_expanded - seq2seq_lstm` | **`-37.87 pts`** `[-42.36, -33.22]` | **`-55.37 pts`** `[-60.37, -50.15]` |
| `byt5_expanded - byt5_pilot` | **`-11.92 pts`** `[-12.41, -11.46]` | **`-12.48 pts`** `[-12.97, -12.01]` |
| `enhanced_pipeline_v2 - byt5_expanded` | **`-25.64 pts`** `[-26.24, -25.04]` | **`-14.09 pts`** `[-14.64, -13.52]` |

---

## 5. Stratified Breakdowns (`n = 1,800`)

| Stratum | `n` | Rule-Based CER | LSTM CER | ByT5 Exp CER (EOS) | Pipeline v2 Norm CER / WER | Pipeline v2 CS CER / WER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `21–60` words | `47` | `38.21%` | `151.86%` | `55.13%` (`59.57%`) | `38.13%` / `68.07%` | `37.13%` / `65.32%` |
| `61–80` words | `1,459` | `36.25%` | `92.77%` | `55.29%` (`39.27%`) | `30.39%` / `55.14%` | `29.49%` / `51.20%` |
| `> 80` words | `294` | `37.19%` | `92.02%` | `60.06%` (`35.71%`) | `30.01%` / `58.24%` | `29.28%` / `54.97%` |
| Pure Arabic Ref (no Latin) | `1,538` | `36.20%` | `91.77%` | `55.95%` (`38.30%`) | `30.30%` / `56.08%` | `29.36%` / `52.19%` |
| Ref Contains Latin / CS | `262` | `38.00%` | `107.10%` | `57.24%` (`44.66%`) | `31.69%` / `55.44%` | `31.21%` / `52.22%` |
| Orig `franco_to_arabic` | `867` | `36.39%` | `90.62%` | `56.09%` (`38.29%`) | `30.33%` / `55.64%` | `29.48%` / `51.79%` |
| Orig `arabic_to_franco` | `933` | `36.53%` | `97.15%` | `56.19%` (`40.09%`) | `30.66%` / `56.31%` | `29.77%` / `52.56%` |

- **Reference-Policy & Preservation Finding:** `Pipeline v2` intentionally retains `UNKNOWN` / English-like Latin words lacking Arabizi digits or dictionary support (preventing corruption of English software/loanword terms in deployment), resulting in substitutions where `test.csv` targets expect transliteration of non-digitized Franco spellings (`henak`, `teshoof`, `katabna`) or proper names (`Hossam`, `Mohamed`).
