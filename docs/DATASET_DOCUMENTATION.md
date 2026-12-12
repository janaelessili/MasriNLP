# MasriNLP — Dataset Documentation & Provenance Registry

All raw datasets and split artifacts are stored outside GitHub (`data/*` ignored via `.gitignore`) to respect copyright, social media data-use obligations, and repository hygiene. Each dataset uses strict leakage audits and deterministic random seed `42`.

---

## 1. Franco–Egyptian Arabic Transliteration Corpus

- **Source:** `MBZUAI-Paris/Egyptian-SFT-Mixture` (subset `transliteration_efc`)
- **Raw Snapshot:** `36,148` pairs -> `18,098` exact duplicates removed -> `18,050` unique pairs
- **Group-Aware Full Split (`data/splits/`):**
  - `train.csv`: `14,434`
  - `validation.csv`: `1,816`
  - `test.csv`: **`1,800`** (`SHA-256: cda07dfcb153e801067688e71ac65aa650e4b06d7389d5fec466515c3a555dfa`)
- **Short-Text Engineered Subset (`MasriNLP_05` -> `results/byt5_short_expanded_v1/`):**
  - `train`: `12,412` (`<= 20` Franco words, median `9` words; `2` audit errors excluded from `12,414`)
  - `validation`: `1,692` (`<= 20` Franco words)
  - Note: `data/processed/short_text_v1/` is optional locally because exact manifests are preserved in `results/byt5_short_expanded_v1/`.
- **Phase 09 Audit Findings:**
  - `0` leakage overlaps across all `30` ID, `group_id`, exact, normalized, and 12-word shingle checks.
  - All `1,800` test rows (`867` `franco_to_arabic` + `933` originally generated `arabic_to_franco`) are **100% verified as Franco input -> Arabic target orientation** (`0` Arabic chars in `franco` column; `1,800/1,800` Arabic targets).
  - Structural gap: `test.csv` contains `0` short `<= 20`-word rows (`min=44`, median `73` words), explaining why single-pass `ByT5` truncates and chunked `Enhanced Pipeline v2` is required.

---

## 2. Arabic Sentiment Tweets Dataset (`ASTD`)

- **Source:** [mahmoudnabil/ASTD](https://github.com/mahmoudnabil/ASTD) (`EMNLP 2015`, commit `0eac69a559bbc38a2cf06266411fa8bf47eed042`), [PROVENANCE.json](../data/raw/sentiment/astd/PROVENANCE.json)
- **Label Mapping:** `POS -> POSITIVE` (`793`), `NEG -> NEGATIVE` (`1,678`), `NEUTRAL -> MIXED` (`829`), `OBJ -> OBJECTIVE` (`6,673`) across `9,973` cleaned tweets (`33` conflicting/duplicate rows removed from `10,006`).
- **Leakage-Safe Splits (`data/splits/sentiment/`, Seed `42`):**
  - `train.csv`: `7,979` (`POS=635`, `NEG=1,342`, `MIXED=663`, `OBJ=5,339`)
  - `validation.csv`: `997` (`79 / 168 / 83 / 667`)
  - `test.csv`: **`997`** (`79 / 168 / 83 / 667`, `SHA-256: bdc075227d2d1667b0d805b11b3a5fe622c3a0c43c99db378f56f355d1c4b01b`)
- **Audit & Limitations:** `0` leakage across `14` exact/normalized/shingle keys. Heavy `OBJECTIVE` (`66.9%`) imbalance and 2014–2015 Egyptian political Twitter domain cause annotation noise and weak technical-review `MIXED` generalization. Kept local only; never redistributed.

---

## 3. Multilingual Intent Dataset (`AmazonScience/massive`, `ar-SA`)

- **Source:** [AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive), config `ar-SA` (CC BY 4.0, main SHA `ff6bd8e...`, Parquet SHA `ed58ac4...`)
- **Raw Total:** `16,521` utterances (`11,514` train / `2,033` val / `2,974` test) across `60` intents and `18` scenarios.
- **Prepared Splits (`data/splits/intent/`):**
  - `train.csv`: `11,165` (`349` exact/normalized overlaps with official `validation` removed)
  - `validation.csv`: `2,033` (`59` intents; `audio_volume_other` absent)
  - `test.parquet`: **`2,974`** (`59` intents; `cooking_query` absent, `SHA-256: fabc7af...`)
- **Phase 09 Overlap & Dialect Disclosure:** `284 / 2,974` official test rows share `intent_norm_key` with `train` (`172`) or `validation` (`112`). Phase 09 reports all `2,974` AND isolates the **`2,690` strictly unseen clean test rows**. Corpus reflects Saudi MSA assistant style rather than native Egyptian dialect.

---

## 4. Authored Development & Challenge Benchmarks (`data/custom/`)

Strictly distinguished from independent external test datasets (never combined into test accuracy):
- `phase03_dev_benchmark.json`: `92` authored examples (`539` tokens) for Phase 03/06 language/CS routing checks.
- `phase04a_sentiment_dev_benchmark.json`: `96` Arabic/Franco paired sentiment dev examples.
- `phase05_intent_dev_benchmark.json`: `136` Arabic/Franco/OOD intent dev items (`SHA-256` manifest frozen).
- `phase06_eval_benchmark.json`: `64` fresh Phase 06 regression examples (`100%` CPU/CUDA parity).
- `phase09_supplementary_challenge.json`: `24` frozen pre-inference Phase 09 end-to-end stress/propagation probes.
