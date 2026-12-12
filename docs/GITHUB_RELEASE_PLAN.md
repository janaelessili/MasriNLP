# MasriNLP — GitHub Release Plan (`janaelessili`, Private Repository)

> **Phase 10B Scope Notice:** Authorized release target is a **PRIVATE** GitHub repository (`https://github.com/janaelessili/MasriNLP`) containing original source code, configurations, evaluation JSONs/charts, notebooks, and documentation only. Model weights (`4.854 GiB`), training checkpoints (`24.80 GiB`), and datasets remain strictly local and are **NOT** uploaded to GitHub, Hugging Face Hub, Git LFS, or any external service.

---

## 1. Proposed Target Repository

- **GitHub Owner / Repo:** `https://github.com/janaelessili/MasriNLP` (**Private** visibility; zero blanket root `LICENSE` auto-applied until explicit author decision separating `janaelessili` code from third-party licenses in [LICENSE_AND_ATTRIBUTION_AUDIT.md](LICENSE_AND_ATTRIBUTION_AUDIT.md)).
- **Complete Tracked Machine Inventory:** [github_file_inventory.json](../results/release/github_file_inventory.json).

---

## 2. Summary of Files Proposed for GitHub vs. Excluded

### Included via Source Control (`352`+ Files, `~10.1 MB`, Zero Files >= `1 MB`)
| Directory | Contents Included | Tracked Files | Approximate Size |
| --- | --- | ---: | ---: |
| `(root)` | `.gitignore`, `README.md`, `requirements.txt`, `requirements-lock.txt` *(plus Phase 10 tests/docs below)* | `4` | `0.02 MB` |
| `src/` | All modular NLP packages (`transliteration`, `language_detection`, `code_switching`, `normalization`, `pipeline`, `sentiment`, `intent`, `engine`) | `31` | `0.29 MB` |
| `backend/` | FastAPI server, Pydantic schemas, routes, middleware, `backend/requirements.txt`, `.env.example` | `26` | `0.07 MB` |
| `frontend/` | React 18 + TS + Vite SPA sources, Tailwind/PostCSS/ESLint configs, `package.json`, `package-lock.json`, Vitest tests | `44` | `0.52 MB` |
| `configs/` | JSON configs (`v1`/`v2` profiles, engine, inference, classifier policies) | `13` | `0.04 MB` |
| `scripts/` | Launchers, environment activation, acquisition, training, Phase 03–10 evaluation & QA tools | `49` | `0.63 MB` |
| `tests/` | Automated unit, integration, backend, reliability, and Phase 10 release-readiness suites | `8+` | `0.09 MB` |
| `notebooks/` | Preserved Colab `01–10A` + Kaggle `10B` training notebooks (`0` credentials exposed) | `11` | `2.14 MB` |
| `docs/` | Architecture, Model Cards, Dataset Docs, Install/Repro/Demo guides, Phase 03–10 reports & `openapi_v1.json` | `66+` | `0.45+ MB` |
| `results/` | JSON metrics, audit manifests, latency benchmarks *(prediction CSVs ignored)* | `59` | `1.93 MB` |
| `reports/` | EDA charts, confusion matrices, training curves, UI screenshots | `35` | `3.90 MB` |
| `models/`, `checkpoints/`, `data/` | Structural `.gitkeep` placeholders only | `6` | `0.00 MB` |

### Excluded Cleanly via `.gitignore` (`~38.32 GB`)
- **`checkpoints/` (`24.80 GB`):** Full FP32/FP16 training optimizer/scheduler state checkpoints (`latest.pt`).
- **`models/` (`4.85 GB`) + `*.safetensors`, `*.pt`, `*.joblib`, `*.zip` (`1.11 GB` root zip):** Fine-tuned neural/classical weights and local backup archives.
- **`data/raw/`, `data/processed/`, `data/splits/`, `data/custom/`, `*.csv`, `*.parquet` (`50.87 MB` + `15.89 MB` prediction CSVs):** Prevents redistributing raw tweets (`ASTD`) and keeps Git history compact.
- **`.venv/` (`5.13 GB`), `.cache/` (`2.81 GB`), `.tmp/` (`233.7 MB`), `frontend/node_modules/` (`161.0 MB`), `frontend/dist/`, `logs/`, `__pycache__/`, `.env`, `/masrinlp-*.ipynb`:** Machine-local runtime, caches, build artifacts, secrets, and root notebook duplicate.

---

## 3. Model Weights & Dataset Distribution Status

- Direct Git commits cannot host large neural weights (`ByT5` `model.safetensors` is `1.143 GB`, exceeding GitHub's `100 MB` limit), and raw datasets such as `ASTD` carry social-media content restrictions.
- Therefore, all `models/*`, `checkpoints/*`, and `data/*` artifacts remain **strictly local** (excluded via `.gitignore`) and are **not uploaded to external hosting** in Phase 10B.
- Any team member or grader reconstructing inference on another machine must acquire and place the verified weights listed in [MODEL_ARTIFACT_MANIFEST.md](MODEL_ARTIFACT_MANIFEST.md) under `models/` and verify their SHA-256 checksums before running the inference backend or live full-stack tests.

---

## 4. Exact Private Release Commands Executed (`Phase 10B`)

```powershell
# 1. Verify tracked inventory, secrets scan, and exclusions
. ".\scripts\activate_env.ps1"
python -m scripts.audit_phase10_release --reuse-checksums

# 2. Initialize Git repository safely on main branch
git init -b main
git add .

# 3. Inspect exact staged file list & object stats before commit
git status --short

# 4. Commit and push cleanly to verified PRIVATE repository (no --force)
git commit -m "feat: initial MasriNLP release — Egyptian Arabic NLP platform"
git remote add origin https://github.com/janaelessili/MasriNLP.git
git push -u origin main
```

Optional local cleanup (not executed automatically; all local archives preserved): removing backup zip archives later only if local disk space is needed.
