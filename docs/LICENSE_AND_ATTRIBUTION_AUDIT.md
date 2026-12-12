# MasriNLP — License, Attribution & Distribution Audit

This audit records every upstream dataset, pretrained model, and software library license inside MasriNLP and establishes binding compliance rules prior to publishing source code to `github.com/janaelessili/MasriNLP`.

---

## 1. Upstream Dataset Licenses & Data-Use Obligations

| Dataset | License / Terms | Required Attribution | Git / Weight Distribution Rule |
| --- | --- | --- | --- |
| **`MBZUAI-Paris/Egyptian-SFT-Mixture`** (`transliteration_efc`) | **CC BY 4.0** *(per Nile-Chat paper; derivative benchmark subsets reference ODC-BY / CC BY 4.0)* | MBZUAI-IFM Paris (*Nile-Chat: Egyptian Language Models for Arabic and Latin Scripts*) | Raw & split CSVs excluded from Git (`data/*` ignored). |
| **`ASTD`** (`mahmoudnabil/ASTD`, EMNLP 2015) | Repository scripts/metadata: **GPL-2.0**; Underlying `Tweets.txt`: **Social-media / Twitter content restrictions** | Nabil, Aly, & Atiya (EMNLP 2015), DOI `10.18653/v1/D15-1299` | Repository license does NOT grant free redistribution of underlying tweet text; `data/raw/sentiment/astd/`, `processed/`, and `splits/` **MUST remain strictly local & excluded from GitHub**. |
| **`AmazonScience/massive`** (`ar-SA`) | **CC BY 4.0** (*Copyright Amazon.com Inc. or its affiliates*) | FitzGerald et al. (2022, arXiv:2204.08582) & Bastianelli et al. (SLURP, EMNLP 2020) | Raw & split Parquet/CSV excluded from Git for repo hygiene; reproducible via pinned `scripts/acquire_massive_intent.py`. |
| **Authored Dev & Challenge JSONs** (`data/custom/`) | Original project evaluation probes | MasriNLP Project | Retained locally (`data/custom/*` ignored); aggregate metrics & failure logs published cleanly in `results/` & `docs/`. |

---

## 2. Pretrained & Fine-Tuned Model Licenses

| Model Artifact | Upstream Base License | Share-Alike / Distribution Requirement | Required Citations / Notices |
| --- | --- | --- | --- |
| **`ByT5-small Expanded` & `Pilot`** (`google/byt5-small`) | **Apache License 2.0** | Permissive redistribution allowed provided copyright notices, Apache-2.0 text, and modification notice accompany fine-tuned weights. | Xue et al. (TACL 2022), *ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models*. |
| **`AraBERTv02-Twitter` Sentiment & Intent** (`aubmindlab/bert-base-arabertv02-twitter`) | **AraBERT Software License Agreement** (*Copyright 2020 American University of Beirut*) — **Share-Alike + Notice Preservation** | **CRITICAL:** Per `models/pretrained/arabertv02_twitter/LICENSE.arabert`, any modified or built-upon derivative weights *(including our ASTD sentiment and MASSIVE intent checkpoints)* **MUST be distributed under the exact same AraBERT Software License Agreement** with full acknowledgments (**Farasa Segmenter**, **BERT**, **PyArabic**) and AUB copyright intact. Must NOT be relicensed as MIT. | Antoun et al. (LREC 2020), *AraBERT: Transformer-based Model for Arabic Language Understanding*. |
| **Classical ML & Rule-Based Baselines** | Project scripts (`scikit-learn` BSD-3-Clause, `RapidFuzz` MIT) | Trained `.joblib` pipelines excluded from Git via `.gitignore` and hosted in release bundle alongside ASTD attribution notice. | Nabil et al. (2015) / FitzGerald et al. (2022). |

---

## 3. Software Dependencies Compliance

- **Python Stack:** MIT / BSD / Apache-2.0 compatible across `FastAPI` (MIT), `Uvicorn` (BSD-3), `Pydantic` (MIT), `PyTorch` (BSD-3), `Transformers` (Apache-2.0), `scikit-learn` (BSD-3), `Pandas` (BSD-3), `RapidFuzz` (MIT), `Matplotlib` (PSF), `pytest` (MIT). No GPL-copyleft runtime Python library is bundled.
- **Frontend Stack:** `React` (MIT), `Vite` (MIT), `Tailwind CSS` (MIT), `React Router` (MIT), `Lucide` (ISC), `Recharts` (MIT).

---

## 4. Source Ownership, Third-Party Boundaries & Root License Status

1. **No Blanket Root License Auto-Applied:** MasriNLP has intentionally **not** auto-applied a root `Apache-2.0` or `MIT` `LICENSE` file over the entire repository. Original application source code, pipeline orchestration, engine logic, backend API, React frontend, evaluation harnesses, and documentation (`src/`, `backend/`, `frontend/`, `scripts/`, `docs/`) are authored under the **MasriNLP academic project (`github.com/janaelessili/MasriNLP`, All Rights Reserved pending explicit author licensing)**.
2. **Strict Separation of Third-Party Components:**
   - Upstream models (`google/byt5-small` `Apache-2.0`; `aubmindlab/bert-base-arabertv02-twitter` `AraBERT Software License Agreement`) and datasets (`ASTD` `GPL-2.0` code + Twitter text; `MASSIVE` `CC BY 4.0`; `Egyptian-SFT-Mixture` `CC BY 4.0` / `ODC-BY`) retain their respective original licenses and required academic citations.
   - Any future distribution of fine-tuned **AraBERT Sentiment & Intent checkpoints** MUST preserve `LICENSE.arabert` verbatim alongside the AUB copyright and **Farasa Segmenter**, **BERT**, and **PyArabic** acknowledgments.
3. **Strict Data Exclusion:** Raw `ASTD` tweet corpora (`Tweets.txt`, `astd_cleaned.csv`, `data/splits/sentiment/*.csv`) and raw split files remain excluded via `.gitignore` and are never published to GitHub.
