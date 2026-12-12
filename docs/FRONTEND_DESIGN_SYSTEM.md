# MasriNLP — Frontend Design System

**Brand:** `MasriNLP — Understanding Egyptian Arabic, Beyond Words.`

---

## 1. Visual Identity & Color Tokens (`frontend/tailwind.config.js`)

The interface adopts a clean academic AI research aesthetic with high-contrast light and dark modes, minimal surface elevation, and clear semantic distinctions for language scripts, model uncertainty, and error telemetry.

| Token | Tailwind Key | Hex Value | Usage |
| --- | --- | --- | --- |
| Deep Navy (Dark BG / Brand) | `navy-900` / `navy-950` | `#101923` / `#0B1219` | Primary dark background, monospace JSON panel background, brand anchor |
| Dark Surface | `navy-800` / `navy-700` | `#192632` / `#223344` | Elevated dark cards, sidebar, sticky header, hover highlights |
| Light Background | `lightSurface.bg` | `#F5F7F9` | Global workspace canvas in light mode |
| Light Surface | `lightSurface.card` | `#FFFFFF` | Cards, panels, sidebar in light mode |
| Primary Brand Emerald | `emeraldBrand.DEFAULT` | `#16835F` | Primary CTAs (`Analyze Text`), active navigation, positive accents |
| Brand Mint Accent | `emeraldBrand.light` | `#34D399` | Dark-mode active links, mint SVG logo accent, inline highlights |
| Dark Emerald Hover | `emeraldBrand.dark` | `#0E6246` | Primary button hover/pressed state |

---

## 2. Custom Vector Branding (`BrandLogo.tsx` & `favicon.svg`)

- Original geometric inline SVG logo featuring a Deep Navy rounded emblem (`#101923`), dual intersecting Arabic/Latin wave strokes in Mint (`#34D399`), and an Emerald node (`#16835F`), paired with the `MasriNLP` wordmark.
- Adapts automatically to collapsed desktop sidebar mode (`collapsed=true`) and RTL layouts.

---

## 3. Typography & Bilingual RTL/LTR Support

- **Primary Sans Stack:** `"system-ui", "-apple-system", "Segoe UI", "Tahoma", "Noto Sans Arabic", "Arial", sans-serif` for crisp Arabic diacritic/legibility and Latin clarity without heavy external webfont downloads.
- **Monospace Stack:** `"Cascadia Code", "Consolas", "ui-monospace", "SFMono-Regular", "monospace"` for JSON telemetry, model identifiers, character counts, and structured tokens.
- **Directionality (`AppContext.tsx` & `utils/unicode.ts`):**
  - Root layout sets `document.documentElement.dir = "rtl" | "ltr"` and `document.documentElement.lang = "ar" | "en"` globally.
  - Text composers and output blocks use per-block heuristic direction (`detectTextDirection`) so Arabic text remains RTL even inside an English UI session, while technical JSON blocks force `dir="ltr"`.
  - Tailwind RTL-safe logical spacing (`ms-*`, `ps-*`, `pe-*`, `border-e`, `rtl:rotate-180`) avoids broken icon or border flips across EN/AR switches.

---

## 4. Semantic Badge Conventions

- **Language Spans (`TokenHighlighter.tsx`):**
  - `ARABIC`: Emerald highlight (`emerald`)
  - `FRANCO`: Amber highlight (`amber`)
  - `ENGLISH`: Indigo/Blue highlight (`indigo`)
  - `URL`, `EMAIL`, `NUMBER`, `MENTION`, `HASHTAG`, `EMOJI`: Slate/Cyan neutral badges (`Protected`)
  - `AMBIGUOUS` / `UNKNOWN`: Dashed rose/amber alert border indicating `is_uncertain=true` and `possible_categories`.
- **Scope Statuses (`IntentCard.tsx`):**
  - `in_scope_candidate`: Emerald outline (`Actionable Scope Candidate`)
  - `ambiguous` / `uncertain`: Amber badge (`Uncertain / Ambiguous`)
  - `non_actionable_candidate`: Slate neutral badge (`Non-Actionable Statement`)
  - `possible_out_of_scope` / `possible_multi_intent`: Rose/Amber warning badge
- **System States (`AppLayout.tsx`, `OverviewPage.tsx`, `SettingsPage.tsx`):**
  - `loaded`: Emerald indicator
  - `unloaded_lazy`: Slate/Blue neutral indicator (`Unloaded (Lazy)`)
  - `missing` / `failed`: Rose alert indicator

---

## 5. Responsive Breakpoints & Accessibility

- **Desktop (`>= lg` / `1024px+`):** Persistent collapsible sidebar (`w-64` expanded / `w-[74px]` collapsed), multi-column results grids.
- **Tablet & Mobile (`< 1024px`):** Off-canvas navigation drawer (`fixed inset-0 z-50 lg:hidden`) with backdrop dismiss and ARIA labels (`aria-label`, `aria-expanded`, `role="status"`, `role="alert"`).
- Keyboard shortcut `Ctrl + Enter` / `Cmd + Enter` submits text directly from any `TextComposer` without mouse travel.
