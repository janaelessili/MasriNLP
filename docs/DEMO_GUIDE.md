# MasriNLP — Live Presentation & Demonstration Guide

Follow this 10-minute walkthrough for thesis/academic defense or interactive platform review.

---

## 1. Pre-Demo One-Command Launch

Open PowerShell in the MasriNLP workspace root (or quote the full path when running from outside if it contains spaces):
```powershell
powershell -ExecutionPolicy Bypass -File ".\scripts\start_masrinlp.ps1"
# Example from external directory:
# powershell -ExecutionPolicy Bypass -File "F:\MNU\Lvl 400\NLP\MasriNLP\scripts\start_masrinlp.ps1"
```
Wait for confirmation (`Frontend App: http://localhost:5173`, `Backend API: http://127.0.0.1:8000`) and open **`http://localhost:5173`** in Edge/Chrome.

---

## 2. Application Walkthrough Across All 8 Views

1. **Overview Dashboard (`/`):**
   - Show the lazy-startup badge (`unloaded_lazy` -> `loaded` on CUDA upon first request) and verified RTX 3060 GPU telemetry.
   - Toggle **EN (LTR)** / **العربية (RTL)** and **Light / Dark** themes in the top header.
2. **Unified NLP Workspace (`/workspace`) — Suggested Curated Demo Prompts:**
   - **Clean Positive Franco:** `ana far7ana awy bel natiga` -> normalized to `أنا فرحانة أوي بالنتيجة`, `POSITIVE`, `general_quirky` (non-actionable).
   - **Code-Switched Actionable Franco:** `eb3at el invoice 3ala sara.ali@company.org delwa2ty` -> `ابعت الـ invoice على sara.ali@company.org دلوقتي`, preserves English + email, detects `Send Email` (`in_scope_candidate`).
   - **Sentiment Uncertainty Behavior:** `الموبايل حلو بس البطارية ضعيفة` -> surfaces prominent **Uncertain Polarity** warning rather than hiding narrow logit margin behind false certainty.
   - **Out-of-Scope Safety Hierarchy:** `عايز أحول 2000 جنيه من حسابي البنكي` -> elevates **Possible Out-of-Scope (`ood_banking_or_tax`)** above raw closed-set candidates while allowing click-to-inspect raw top-3 scores.
   - **Multiline / Malformed Noise:** `anaaaaa mshhhh fahemmmm 7agaaaa khalesssss!!!! 😡` -> preserves `😡`, detects `NEGATIVE`, collapses extreme stretching safely.
3. **Franco Converter (`/franco`):** Side-by-side conversion showing optional raw diagnostic output vs. protected normalized Arabic.
4. **Text Processing (`/text-processing`):** Demonstrate independent **Language Detection** spans (distinguishing `arabic_script`, `FRANCO`, `ENGLISH`, ambiguous `"may"`) vs. **Conservative Display Normalization** diff highlights.
5. **Sentiment Analysis (`/sentiment`):** Switch between Transformer (`AraBERT`) and **Compare Mode** (AraBERT vs. `Logistic Regression` side by side).
6. **Intent Recognition (`/intent`):** Test actionability separation + open the searchable/filterable **60-Intent / 18-Scenario MASSIVE Catalog**.
7. **Model Laboratory (`/laboratory`):** Walk judges cleanly through **Phase 09 Independent Test Evaluation (`n = 5,771`)**, test confusion matrices, risk–coverage sweep, MASSIVE clean-unseen vs. overlap isolation (`2,690` vs. `284`), and historical Validation/Dev baselines.
8. **System Settings (`/settings`):** Switch preferred device (`auto` / `cpu` / `cuda`), backend preference (`transformer` / `classical`), and confirm preferences persist cleanly across browser refresh.

---

## 3. CLI & Swagger API Demos

- Interactive terminal demos (`python scripts\demo_engine.py`, `demo_masrinlp.py`, `demo_sentiment.py`, `demo_intent.py`).
- Interactive API docs at **`http://127.0.0.1:8000/docs`** (FastAPI OpenAPI v1).

---

## 4. Clean Shutdown After Demo

```powershell
powershell -ExecutionPolicy Bypass -File ".\scripts\stop_masrinlp.ps1"
```
