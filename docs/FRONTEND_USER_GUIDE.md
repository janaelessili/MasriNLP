# MasriNLP — Frontend User Guide

Welcome to the local **MasriNLP** interactive web platform for Egyptian Arabic, Franco-Arabic (Arabizi), and English code-switched text understanding.

---

## 1. Quick Start Workflow

1. Launch the full stack via PowerShell from `F:\MNU\Lvl 400\NLP\MasriNLP`:
   ```powershell
   .\scripts\start_masrinlp.ps1
   ```
2. Open **`http://localhost:5173`** in your browser.
3. Check the top header badge:
   - **`Backend Online`**: FastAPI (`http://127.0.0.1:8000`) is healthy and ready.
   - Note that models start in **`Unloaded (Lazy)`** state to conserve GPU VRAM; the very first Franco or Transformer request may take a few seconds while weights load into CUDA/RAM. Subsequent requests stay warm in memory.
4. Use the header **EN / العربية** button to toggle bilingual UI and RTL/LTR layout, and the **Sun / Moon** icon to switch Light/Dark theme.

---

## 2. Page-by-Page Guide

### Overview (`/`)
- Summarizes system capabilities, verified dataset/model counts (`4` sentiment classes, `60` intents across `18` domains), and real-time model lifecycle states (`unloaded_lazy` vs. `loaded`).
- Click any curated example card (pure Franco, code-switched, Egyptian Arabic, or edge-case inputs) to launch directly into **NLP Workspace** with that prompt preloaded.

### NLP Workspace (`/workspace`)
- Full unified single-pass interface wired to `POST /api/v1/analyze`.
- Choose active tasks (`language_detection`, `transliteration`, `normalization`, `sentiment`, `intent`), execution device (`auto`, `cuda`, `cpu`), backend choice (`auto`, `transformer`, `classical`), and pipeline profile (`improved` Phase 06 v2 vs. `legacy` Phase 03 v1).
- Inspect:
  1. **Processed Text Pipeline:** Raw ByT5 output (if Franco detected), code-switching reconstruction, and conservative normalized display text.
  2. **Language Analysis:** Color-coded Unicode token spans preserving emojis, URLs, emails, and flagged ambiguous tokens (`AMBIGUOUS`, `is_uncertain`).
  3. **Sentiment Card:** 4-class prediction (`POSITIVE`, `NEGATIVE`, `MIXED`, `OBJECTIVE`), raw class scores, score type caveat (`softmax_probability` / `predict_proba` vs. `decision_function`), and warnings.
  4. **Intent & Scope Card:** Top predicted intent with Arabic & English names, domain scenario, Top-3 candidates, decoupled actionability status (`in_scope_candidate`, `non_actionable_candidate`, `possible_out_of_scope`, `ambiguous`), and an explicit notice that external actions are never executed.
  5. **Technical Details & JSON Export:** Request ID, latency breakdown per stage, fallback events, models/devices used, and one-click local JSON download (`masrinlp-<id>.json`).

### Franco Converter (`/franco`)
- Side-by-side unidirectional **Franco -> Egyptian Arabic** workspace (`POST /api/v1/transliterate`).
- Shows English & structured protected tokens alongside raw vs. protected output. Arabic-to-Franco is intentionally unsupported because no bidirectional model was trained.

### Text Processing (`/text-processing`)
- Switch between two lightweight deterministic modes (**0 neural model loads**):
  1. **Language Detection:** Sentence label + per-token script spans and evidence (`arabic_script` is explicitly noted as script identity, not dialect proof).
  2. **Conservative Display Normalization:** Word-level diff highlights (`<mark>`) showing conservative orthographic fixes (e.g., `انا -> أنا`, `عايزه -> عايزة`) while preserving dialect, negation, contrast markers, and proclitics.

### Sentiment Analysis (`/sentiment`)
- **Single Classifier Mode:** Run AraBERT Transformer or Logistic Regression (`lr_char_C1.0_cwbalanced`).
- **Compare Mode (`AraBERT vs. Classical`):** Runs both backends sequentially on the same input and highlights model agreement or disagreement transparently alongside side-by-side latency and score types.

### Intent Recognition (`/intent`)
- Classifies user requests across **60 MASSIVE `ar-SA` intents / 18 domains** paired with MasriNLP's decoupled `ScopeEvaluator`.
- Expand the bottom **Supported MASSIVE Taxonomy Catalog** (fetched live from `GET /api/v1/intents`) to search intents by slug, English label, or Arabic label, or filter by scenario domain.

### Model Laboratory (`/laboratory`)
- Interactive Recharts visualizations and tables presenting verified validation comparisons (ByT5 progression, ASTD 4-class Sentiment baselines vs. AraBERT experiments + 4x4 validation confusion matrix, MASSIVE 60-class Intent comparison, and Phase 06 reliability improvements).
- Clearly marks all historical validation metrics as validation/development measurements; locked test datasets remain excluded.

### System Settings (`/settings`)
- Persists your preferred UI language, theme, default compute device (`auto`/`cuda`/`cpu`), sentiment/intent backends, and pipeline profile in browser `localStorage` (`masrinlp_ui_prefs_v1`).
- Displays live backend connection state, loaded model counts, CUDA VRAM usage, process RSS memory, and privacy guarantees (zero user prompt storage on client or server).
