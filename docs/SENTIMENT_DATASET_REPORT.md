# MasriNLP — Sentiment Dataset Engineering & EDA Report (Phase 04A)

This report documents the acquisition, provenance verification, label preservation, leakage-safe splitting, normalization design, and Exploratory Data Analysis (EDA) for the Phase 04A Egyptian Arabic sentiment dataset under [data/raw/sentiment/astd/](../data/raw/sentiment/astd/) and [data/splits/sentiment/](../data/splits/sentiment/).

---

## 1. Dataset Provenance & Licensing

- **Dataset:** ASTD — *Arabic Sentiment Tweets Dataset*
- **Paper Reference:** Mahmoud Nabil, Mohamed Aly, and Amir F. Atiya (2015). *ASTD: Arabic Sentiment Tweets Dataset*. Proceedings of EMNLP 2015, [https://aclanthology.org/D15-1299/](https://aclanthology.org/D15-1299/) (DOI: `10.18653/v1/D15-1299`).
- **Official Repository:** [https://github.com/mahmoudnabil/ASTD](https://github.com/mahmoudnabil/ASTD)
- **Pinned Revision:** Branch `master`, commit SHA `0eac69a559bbc38a2cf06266411fa8bf47eed042` (`2015-08-07T11:35:14Z`).
- **License & Data-Use Compliance:** Repository source code carries **GNU General Public License v2.0 (GPL-2.0)**. Because `Tweets.txt` contains cleaned social media text originating from Twitter/X, raw data files are kept strictly local under gitignored [data/raw/sentiment/astd/](../data/raw/sentiment/astd/) and gitignored processed/split directories for academic research only (not redistributed). Full SHA-256 inventory is stored in [PROVENANCE.json](../data/raw/sentiment/astd/PROVENANCE.json).

| Raw Artifact | Size (bytes) | SHA-256 (prefix) | Role |
| --- | ---: | --- | --- |
| `Tweets.txt` | 1,561,622 | `616de26a4e420d98` | Full 10,006-line tab-delimited tweet corpus |
| `README.md` | 2,003 | `469a8656bfb7887f` | Upstream repository documentation |
| `LICENSE` | 18,027 | `a45d0bb572ed792e` | Upstream GPL-2.0 text |
| `4class-balanced-{train,validation,test}.txt` | 9,399 / 3,098 / 3,109 | verified | Official balanced 4-class index splits |
| `4class-unbalanced-{train,validation,test}.txt` | 29,361 / 9,786 / 9,776 | verified | Official unbalanced 4-class index splits |

---

## 2. Canonical Label Schema & `NEUTRAL -> MIXED` Verification

Upstream ASTD defines four raw labels in `Tweets.txt`: `POS`, `NEG`, `NEUTRAL`, and `OBJ`. Inspection of upstream `README.md`, `python/AraTweet.py`, and representative raw examples confirms that ASTD's `NEUTRAL` (832 raw tweets) represents the EMNLP 2015 **Subjective Mixed** class rather than neutral/factual text. Accordingly, [src/sentiment/preprocessing.py](../src/sentiment/preprocessing.py) enforces a strict one-to-one mapping:

| Raw ASTD Label | Canonical Label | Raw Count (`Tweets.txt`) | Cleaned Count | Retained Share |
| --- | --- | ---: | ---: | ---: |
| `POS` | `POSITIVE` | 799 | 793 | 7.95% |
| `NEG` | `NEGATIVE` | 1,684 | 1,678 | 16.83% |
| `NEUTRAL` | `MIXED` | 832 | 829 | 8.31% |
| `OBJ` | `OBJECTIVE` | 6,691 | 6,673 | 66.91% |
| **Total** | — | **10,006** | **9,973** | **100.00%** |

`MIXED` is never collapsed into `OBJECTIVE` or neutral polarity during dataset engineering, training, or inference.

---

## 3. Audit of Raw `Tweets.txt` & Official Splits vs. Rebuilt Leakage-Safe Splits

An automated integrity check executed by [scripts/prepare_astd_sentiment.py](../scripts/prepare_astd_sentiment.py) found:
- `10,006` UTF-8 (no BOM) lines, `0` malformed lines, `0` empty texts.
- Exact duplicate texts: `4` rows; basic-normalized duplicates: `6` rows; aggressive-normalized duplicates: `10` rows (including `1` conflicting pair: `"شكرًا جزيلا"` labeled `POS` vs. `"شكرا جزيلا"` labeled `NEG`); content-key multi-row groups: `62` groups (including `12` groups with conflicting labels across near-identical news/headline strings).
- Upstream `4class-unbalanced` splits (`6,008 / 1,999 / 1,999`) exhibit **normalized and content-key leakage** across splits (`2` basic-norm overlaps train vs. test and `2` validation vs. test; `12` content-key overlaps train vs. validation, `22` train vs. test, `8` validation vs. test). Upstream `4class-balanced` (`1,924 / 636 / 636`) also retains `2` train–validation, `3` train–test, and `1` validation–test content-key overlaps.

To guarantee zero leakage while utilizing the full cleaned unbalanced distribution:
1. Removed **`33`** rows (`23` conflicting content-key rows, `8` aggressive-norm duplicates, `2` conflicting aggressive-norm duplicate rows), leaving **`9,973`** cleaned tweets (full log in `data/processed/sentiment/astd_removed_rows.csv`).
2. Linked near-duplicates via exact keys, basic/aggressive normalized keys, stripped `content_key`, and shared **8-word shingles** using union-find into **`9,493`** connected groups (`260` multi-item groups, max group size `25`).
3. Split groups with `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)` into an **80 / 10 / 10** ratio:

| Split | Rows | Groups | `POSITIVE` | `NEGATIVE` | `MIXED` | `OBJECTIVE` | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `train.csv` | 7,979 | 7,593 | 635 | 1,342 | 663 | 5,339 | Training & 5-fold group CV |
| `validation.csv` | 997 | 950 | 79 | 168 | 83 | 667 | Model comparison & error analysis |
| `test.csv` | 997 | 950 | 79 | 168 | 83 | 667 | **LOCKED (unaccessed in Phase 04A)** |

Zero overlaps (`0`) were verified across all three splits on `raw_row_id`, `group_id`, `exact_key`, `basic_norm_key`, `aggressive_norm_key`, `content_key`, `sentiment_text`, and 8-word shingles (`split_manifest.json`).

---

## 4. Sentiment Normalization Design

Unlike aggressive search canonicalization, sentiment classification preserves opinion cues via `normalize_for_sentiment()` in [src/sentiment/preprocessing.py](../src/sentiment/preprocessing.py):
- NFKC Unicode normalization and zero-width invisible character removal.
- Decorative tatweel removal while protecting proclitic connectors (e.g., `الـ app`), and diacritic stripping.
- Collapsing `3+` repeated Arabic characters down to `2` characters (normalizing extreme stretching while keeping conversational emphasis).
- Expanding underscored hashtags (e.g., `#مصر_الحلوة -> مصر الحلوة`) so lexical cues inside hashtags stay visible.
- Spacing emojis, ASCII emoticons (`^_^`, `:)`, `:(`), and emotion-bearing punctuation (`!`, `?`, `؟`) while masking URLs first so URLs remain unsplit.
- Lowercasing Latin text only (preserving English tokens inside code-switched strings).

---

## 5. Exploratory Data Analysis (Train & Validation Only)

All vocabulary coverage and token analyses were restricted strictly to `train.csv` and `validation.csv` (`test_split_accessed_for_vocab: false` in [eda_summary.json](../reports/sentiment/eda_summary.json)).

### Class Imbalance & Linguistic Profile

- **Imbalance Ratio:** `8.408 : 1` (`OBJECTIVE` `5,339` vs. `POSITIVE` `635` in `train.csv`), yielding inverse balanced class weights of `POSITIVE=3.1413`, `MIXED=3.0087`, `NEGATIVE=1.4864`, `OBJECTIVE=0.3736`.
- **Length & Discourse Cues (`astd_cleaned.csv`):**
  - `POSITIVE` (`n=793`): mean `13.61` words (median `14.0`), `15.01%` negation, `3.66%` contrast markers, highest emoji rate (`3.03%`).
  - `NEGATIVE` (`n=1,678`): mean `16.04` words (median `17.0`), `28.01%` negation, `6.62%` contrast markers, `0.30%` emojis.
  - `MIXED` (`n=829`): **longest tweets** (mean `17.76` words, median `19.0`), **highest negation rate (`32.21%`)**, and **highest contrast marker rate (`9.53%`)**, nearly triple `POSITIVE`/`OBJECTIVE`.
  - `OBJECTIVE` (`n=6,673`): shortest tweets (mean `13.36` words, median `13.0`), lowest contrast rate (`3.28%`), `52.78%` hashtags.
- **Script Composition (Raw):** `10,005` Arabic-script rows and **`0` Latin-script rows**, underscoring why Franco-Arabic inputs must pass through Phase 03 transliteration before classification and why out-of-domain English nouns dilute n-gram features.

### Vocabulary OOV Motivation for Character N-Grams

Across `train.csv -> validation.csv`:
- Unique train word types: `33,096` (`21,942` singletons out of `120,021` total tokens).
- Validation word token coverage: **`79.92%`** (`20.08%` OOV tokens); validation unique word-type coverage: **`61.30%`** (`38.70%` unseen word types!).
- Validation character coverage: **`99.99%`**.

This high unique-word OOV rate directly motivates character-boundary n-grams (`char_wb`) and combined word+character feature unions.

### Generated EDA Charts

All five charts under [reports/sentiment/](../reports/sentiment/) were generated from [scripts/eda_astd_sentiment.py](../scripts/eda_astd_sentiment.py):
- `class_distribution_original_vs_cleaned.png`
- `split_class_distribution.png`
- `text_length_distributions.png`
- `duplicate_removal_stats.png`
- `most_frequent_words_by_class.png`
