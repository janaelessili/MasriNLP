# MasriNLP — Intent Dataset & EDA Report (Phase 05)

## 1. Provenance, Licensing & Dialect Scope

- **Official Source:** `AmazonScience/massive` ([Hugging Face](https://huggingface.co/datasets/AmazonScience/massive) / [GitHub](https://github.com/alexa/massive)), configuration `ar-SA`.
- **Pinned Revisions:**
  - Main repository (`LICENSE`, `README.md`, `massive.py`): `ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740`
  - Auto-converted official Parquet branch (`refs/convert/parquet`): `ed58ac423a2f4121720918bf5301577edce4ffd3`
- **License & Attribution:** **CC BY 4.0** (*Copyright Amazon.com Inc. or its affiliates*). Required citations:
  - FitzGerald et al. (2022), *MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages* (`arXiv:2204.08582`).
  - Bastianelli et al. (EMNLP 2020), *SLURP: A Spoken Language Understanding Resource Package* (`DOI: 10.18653/v1/2020.emnlp-main.588`).
- **Raw Artifact Preservation:** Downloaded directly as Parquet into [data/raw/intent/massive_ar_sa/](../data/raw/intent/massive_ar_sa/) without remote script execution and recorded in [PROVENANCE.json](../data/raw/intent/massive_ar_sa/PROVENANCE.json):
  - `train.parquet`: `11,514` rows (`860,204` bytes, SHA-256 `39f70ecf...`)
  - `validation.parquet`: `2,033` rows (`171,371` bytes, SHA-256 `c115c264...`)
  - `test.parquet`: `2,974` rows (`235,458` bytes, SHA-256 `fabc7afe...`; inspected via footer metadata only, utterance rows never read)
- **Total Verified Count Check:** `11,514 + 2,033 + 2,974 = 16,521` utterances across `60` official intents and `18` official scenarios (clarifying the prompt's `19,521` typo).
- **Dialect & Domain Limitation:** `ar-SA` contains Saudi-localized Modern Standard and Gulf Arabic voice-assistant utterances translated from English SLURP, **not** dedicated Egyptian Arabic or Franco-Arabic. Cross-dialect transfer degrades on colloquial Egyptian phrasing and code-switched Franco queries, motivating explicit Phase 05 evaluation on a separate Egyptian/Franco benchmark and a recommendation for future Egyptian adaptation data if needed.

---

## 2. Dataset Engineering, Leakage Elimination & Split Verification

Executed via [prepare_massive_intent.py](../scripts/prepare_massive_intent.py) using [preprocessing.py](../src/intent/preprocessing.py):
- **Integrity Verification:** Confirmed `0` missing values and `0` empty strings across all `11,514` raw train and `2,033` validation utterances, and verified exact 1-to-1 `intent -> scenario` consistency across all `60` classes.
- **Internal Duplicates & Ambiguous Short Utterances:** Detected `524` exact-normalized duplicates (`551` on `intent_norm_key`) inside raw `train` and `26` (`31` on `intent_norm_key`) inside `validation`, alongside `54` conflicting normalized texts (`217` rows in raw `train`) such as single-noun commands (`"اجتماع"`, `"أغنية"`, `"music"`, `"this song"`).
- **Train–Validation Leakage Audit & Remediation:** Found `349` raw training utterances (`135` distinct normalized texts) overlapping the official validation set. All `349` overlapping training rows were removed from `train.csv` and documented in [removed_train_leakage_rows.csv](../data/processed/intent/removed_train_leakage_rows.csv), while preserving the official `2,033`-sample validation split untouched.
- **Frozen Leakage-Free Splits ([split_manifest.json](../data/splits/intent/split_manifest.json)):**
  - Clean `train.csv`: **`11,165` rows**, SHA-256 `a80dc28173c408bd787c1d15479499bd4622861c9009549353661a929b8e516e`, covers all **`60 / 60`** official intents with `dedup_group_id` for 3-fold `StratifiedGroupKFold` CV.
  - Official `validation.csv`: **`2,033` rows**, SHA-256 `df9d244c82761d401fa33e6468f373c8f7ccac6380c158988917f28b0bfc8829`, covers **`59 / 60`** intents (`audio_volume_other` has `18` training instances and **`0` official validation instances**).
  - Locked `test.parquet`: **`2,974` rows**, byte-identical SHA-256 `fabc7afec26a29ec31c2deb016d47f9a4e38c33fa63c4b92b9f069e2b9f1054c` (`test_split_accessed_for_content: false`).
  - **Cross-Split Overlap:** Exact normalized = **`0`**, intent normalized = **`0`**, sample ID = **`0`**.

---

## 3. Exploratory Data Analysis & Tokenization (`train` & `validation` Only)

Computed via [eda_massive_intent.py](../scripts/eda_massive_intent.py) into [intent_eda_summary.json](../reports/intent/intent_eda_summary.json):
- **Extreme Class Imbalance (`200.5 : 1`):** Clean train counts range from `calendar_set` (`802`), `play_music` (`612`), and `weather_query` (`559`) down to `cooking_query` (`4`), `music_dislikeness` (`14`), `audio_volume_other` (`18`), `iot_hue_lighton` (`21`), and `general_greet` (`23`), with median class support `128.5`.
- **Scenario Distribution (`18` domains):** Largest scenarios in clean train are `calendar` (`1,660`), `play` (`1,342`), `qa` (`1,147`), `email` (`948`), and `iot` (`741`); smallest are `cooking` (`210`), `takeaway` (`253`), `audio` (`268`), and `music` (`318`).
- **Linguistic & Script Characteristics:** Mean utterance length is `5.35` words (`p95 = 10`, `max = 24`, mean `27.43` chars). Roughly **`11.63%`** of clean train (`10.87%` val) contains Latin characters (brands, English media titles, or residual untranslated SLURP phrases such as `"brighter than lights"`), and `10.84%` contains negation/cancellation tokens (`"لا"`, `"بدون"`, `"إلغاء"`, `"احذف"`).
- **AraBERTv02-Twitter Tokenizer Coverage:**
  - Raw train had `158` `[UNK]` tokens (`0.1622%`, `126` rows) and raw validation had `31` `[UNK]` tokens (`0.1788%`, `27` rows).
  - After conservative `normalize_for_intent_arabert()` (preserving negation, question words, numbers, and casing while stripping diacritics/tatweel and normalizing URLs/emojis), `[UNK]` tokens dropped to **`0` (`0.0%`)** across both splits (`97,484` train tokens, `17,341` val tokens).
  - Subword length distribution (`min=3`, `p50=8`, `mean=8.73`, `max=38` train / `30` val) yields **`0.0%` truncation** at `max_length=64`, `96`, or `128`. Selected `max_length=96` to accommodate longer code-switched Egyptian utterances while avoiding padding overhead.
- **Expected Confusable Intent Clusters:** High semantic overlap occurs among intra-domain triplets such as `{calendar_set, calendar_query, calendar_remove}`, `{iot_hue_lighton, iot_hue_lightoff, iot_hue_lightup, iot_hue_lightdim}`, `{play_music, play_radio, play_podcasts, music_query, music_likeness}`, and `{transport_ticket, transport_query}` vs. broad catch-all `general_quirky`.
- **Visualizations:** [intent_distribution_top_bottom.png](../reports/intent/intent_distribution_top_bottom.png), [scenario_distribution_train_val.png](../reports/intent/scenario_distribution_train_val.png), [text_and_token_length_distribution.png](../reports/intent/text_and_token_length_distribution.png), and [class_imbalance_and_duplicates.png](../reports/intent/class_imbalance_and_duplicates.png).
