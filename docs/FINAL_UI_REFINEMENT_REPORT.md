# MasriNLP — Final UI/UX Refinement Report (Phase 08B)

> **Scope & Verification Method:** Refinements were verified across source code, Vite production bundling (`npm run build`), Vitest component/unit tests (`16/16`), ESLint/TypeScript (`0` errors), live HTTP E2E assertions (`70/70`), and **headless Microsoft Edge CDP browser inspection** (`scripts/verify_browser_cdp.mjs`) spanning all 8 routes × 5 responsive viewports (`1440px`, `1280px`, `768px`, `390px`, `360px`), light/dark themes, English/Arabic RTL switching, simulated offline interception + recovery, and visual screenshot inspection (`13` PNG captures in `reports/frontend/screenshots/`).

---

## 1. Visual Design & Responsive Shell Refinements

- **Header, Sidebar & Overflow Stability:**
  - Localized `CUDA GPU` (`معالج CUDA الرسومي`), `CPU (Pref)` (`المعالج المركزي (تفضيل)`), hero CUDA/CPU cards (`بطاقة NVIDIA CUDA متاحة`), and coverage summary (`4 فئات للمشاعر • 60 نية`) cleanly in Arabic RTL (`frontend/src/i18n/translations.ts`).
  - Added explicit `intent_transformer` friendly-label mapping inside `getFriendlyModelName()` (`AraBERT — Intent Recognition` / `AraBERT — تصنيف النوايا`), eliminating the raw `"intent_transformer"` badge previously visible on `OverviewPage`.
  - Switched main shell horizontal clipping from problematic flex behavior to `min-w-0` + `[overflow-x:clip]` (`AppLayout.tsx`, `LaboratoryPage.tsx`), resolving a `3px` horizontal overflow caught during the first `1280px` CDP laptop check (`scrollWidth 1283 > innerWidth 1280` -> now `<= innerWidth` across **all `40 / 40` route-viewport combinations**).
- **Arabic Typography & Composer Input:**
  - Enlarged final Egyptian Arabic output typography (`text-xl sm:text-2xl` with `leading-relaxed`) and boosted secondary label contrast across cards.
  - Set `spellCheck={false}` on [TextComposer.tsx](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/frontend/src/components/TextComposer.tsx) so browsers do not underline valid Franco-Arabic tokens as English typos.
  - Cleared previous inference results at the start of every new submission inside `useInferenceRequest` (`setData(null)`), preventing stale previous responses from remaining visible alongside loading/failed states.

---

## 2. Unified NLP Workspace 7-Tier Redesign

[WorkspacePage.tsx](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/frontend/src/pages/WorkspacePage.tsx) now follows the clarified top-down analysis hierarchy:
1. Compact multiline RTL/LTR `TextComposer` with live `0 / 2000` counter and `Ctrl+Enter` support.
2. Interactive Task Selection pills (`Language Detection`, `Franco Transliteration`, `Normalization`, `Sentiment`, `Intent`).
3. Collapsible **Advanced Settings** drawer (`Device`, `Pipeline Profile`, `Sentiment Backend`, `Intent Backend`, and `Include Raw Unprotected ByT5 Pass` toggle defaulting `false`).
4. Prominent **Analyze Text** CTA.
5. **Prominent Processed Egyptian Arabic Output Banner** directly above analytical summaries.
6. Compact **3-Card Summary Row** (`Language Summary`, `Sentiment Analysis`, `Intent Recognition`), ensuring Sentiment and Intent outcomes are visible without scrolling past token tables.
7. Expandable **Detailed Analysis Sections** (`Stages & Code-Switching Diff`, `Language & Token Classification` with evidence badges, `Full Technical Telemetry & JSON`). Skipped and failed tasks render explicit inline notices.

---

## 3. Card & Standalone Tool Fixes Verified Against User Findings

| Issue Reported in Manual Audit | Root Cause Found | Fix Implemented | Verified Result (Vitest + Live Browser) |
| --- | --- | --- | --- |
| `"Ambiguous/Uncertain tokens retained"` shown on `natiga` even though it became `النتيجة` | `TokenHighlighter.tsx` grouped all `is_uncertain` spans together | Partitioned into 3 distinct groups: **Contextually inferred Franco** *(subsequently transliterated)*, **Ambiguous tokens preserved unchanged**, and **Unknown/OOV tokens retained** | `"ana far7ana awy bel natiga"` displays `"natiga -> FRANCO"` under Contextually inferred without misleading `"retained"` text |
| Redundant badge `OBJECTIVE (OBJECTIVE)` in English Sentiment card | `SentimentCard.tsx` always appended `(${sentiment})` in both locales | Renders English clean label (`Objective`) without duplicate parentheses while keeping bilingual `محايد / موضوعي (OBJECTIVE)` in Arabic | Verified across `SentimentCard`, Workspace, and `SentimentPage` |
| Ambiguous near-tie `MIXED` input showed bare `Objective` badge (`27.10%` vs `26.35%`) | Model lacked abstention indicator | Added `"Uncertain Polarity"` amber advisory displaying `top1`, `margin`, `entropy` + `score_type` disclosure | `"الموبايل حلو بس البطارية ضعيفة"` surfaces `"Uncertain Polarity"` with `margin=0.75%` in Workspace & Compare Mode |
| Out-of-Scope banking prompt displayed `Send Email` as hero title | `IntentCard.tsx` always rendered raw `intent.intent_english` first | Elevates system scope decision (**`Possible Out-of-Scope`**, **`Non-Actionable Statement`**, **`Ambiguous Request`**, **`Uncertain / Low Confidence`**) with `actionable=false`, localized evidence explanation (`ood_banking_or_tax`), and hides raw `Send Email` inside collapsible **`Inspect Raw Closed-Set Classifier Output`** drawer | `"عايز أحول 2000 جنيه من حسابي البنكي"` renders AR RTL `احتمال خارج نطاق النوايا` + banking notice (`Send Email` collapsed) |
| Model Lab mixing `n=1,692` and `n=1,816` validation populations + static dark tooltip colors | Chart tooltips hardcoded light hex colors and grouped all baselines together | Separated `Validation Split (n=1,692)` bar/line charts from historical `n=1,816` / excluded LoRA cards, added `5` domain tabs + per-class P/R/F1/Calibration summary, and wired Recharts colors to live theme state | Dark & Light charts crisp, tooltips readable, `0` horizontal overflow on desktop/laptop/mobile |
| Text Processing mode bleed & `Overview` raw key | Shared single request hook & missing `intent_transformer` label match | Split `detectReq` and `normReq` into independent hooks + added `k === "intent_transformer"` in `getFriendlyModelName()` | Independent Detection vs Conservative Normalization tabs + clean `AraBERT — Intent Recognition` |

---

## 4. Headless Chromium CDP Browser QA Summary (`browser_qa_report.json`)

Executed against live Vite (`http://localhost:5173`) and live CUDA FastAPI (`http://127.0.0.1:8000`) via native Edge headless CDP (`msedge.exe` + Node 24 WebSocket):
- **Responsive Overflow Audit (`8 routes × 5 viewports`):** `40 / 40` checks passed (`scrollWidth <= innerWidth`, `0` horizontal overflow on `1440x900`, `1280x800`, `768x1024`, `390x844`, `360x800`).
- **Interactive Flows Verified Live:**
  - `Overview` EN Light & AR Dark RTL toggles (`dir="rtl"`, `lang="ar"`, `dark=true`, friendly names verified).
  - `Workspace` empty & oversized (`2,005` char) client guards, positive Franco (`ana far7ana awy bel natiga`), near-tie MIXED warning (`الموبايل حلو بس البطارية ضعيفة`), and AR Dark RTL Out-of-Scope banking guard (`عايز أحول 2000 جنيه من حسابي البنكي`).
  - `Franco Converter` live transliteration, `Text Processing` decoupled detect vs conservative normalize, `Sentiment` live Transformer-vs-Classical Compare Mode, `Intent` 60-class / 18-domain catalog filter, `Model Laboratory` dark mode charts, and `Settings` `localStorage` persistence + `Reset Defaults`.
  - **Simulated Offline Recovery (`CDP Fetch.enable`):** Blocked `:8000` fetches, confirmed `"FastAPI Backend Is Offline"` recovery banner rendered cleanly, re-enabled network, clicked `"Retry Connection"`, and confirmed automatic return to `"Backend Online"`.
- **Console / Runtime Cleanliness:** `console_errors = 0`, `uncaught_exceptions = 0`, `13 / 13` PNG screenshots captured in `reports/frontend/screenshots/` and visually inspected.
