# MasriNLP — Language Processing Pipeline Architecture (Phase 03)

This document specifies the modular Egyptian Arabic, Franco-Arabic (Arabizi), and English language processing pipeline built on top of the locally trained `byt5_short_expanded_v1` model (`models/byt5_short_expanded_v1/`).

---

## 1. End-to-End Pipeline Flow

```text
Input Text (str)
   │
   ▼
[1. Validation & NFC] ── MasriNLPPipeline._validate_input()
   │
   ▼
[2. Token & Script Detection] ── LanguageDetector (src/language_detection/)
   │    • Pass 1: Structural patterns (EMAIL, URL, MENTION, HASHTAG, EMOJI, NUMBER, PUNCT)
   │              + Unicode Arabic/Latin/Mixed + Arabizi digits + lexicons + morphology
   │    • Pass 2: Contextual neighborhood pass (resolves unanimous context, retains
   │              uncertainty on ambiguous tokens like 'may', 'men', 'fee', 'we')
   ▼
[3. Span Planning & Routing] ── CodeSwitchingHandler (src/code_switching/)
   │    • Peels Franco proclitics ('el', 'wel', 'fel', 'bel', 'lel') before ENGLISH -> 'الـ ', ...
   │    • Splits hyphenated proclitic+English tokens ('el-system' -> 'الـ system')
   │    • Groups contiguous FRANCO tokens into spans (chunking >180 chars cleanly)
   │    • Keeps ENGLISH, ARABIC_SCRIPT, URL, EMAIL, MENTION, HASHTAG, NUMBER, EMOJI,
   │      and unresolved AMBIGUOUS/UNKNOWN spans protected in original token order
   ▼
[4. Franco Normalization & ByT5 Inference]
   │    • Runs ONLY when Franco transliteration spans exist (model_used = 'byt5_short_expanded_v1')
   │    • Pure English / pure Arabic / ambiguous-only / proclitic-only inputs skip ByT5 (model_used = None)
   │    • EgyptianArabicNormalizer.normalize_franco_input() collapses elongations conservatively
   │    • Singleton ByT5Transliterator instance reused across requests (CPU or CUDA)
   ▼
[5. Reassembly & Conservative Display Normalization] ── EgyptianArabicNormalizer (src/normalization/)
   │    • Normalizes Arabic spelling ('انا' -> 'أنا', 'عايزه' -> 'عايزة', 'تساعدنى' -> 'تساعدني',
   │      'دلوقتى' -> 'دلوقتي') and repeated punctuation ('؟؟؟' -> '؟')
   │    • Preserves protected span character intervals verbatim (English casing, URLs, emails, numbers)
   │    • Preserves dialect, negation, and 'الـ <Latin>' / 'للـ <Latin>' connectors
   ▼
Structured PipelineResult JSON (is_simulation = false)
```

---

## 2. Module Specifications & Configuration Files

### 2.1 Language & Script Detection (`src/language_detection/`)
- **Implementation:** [detector.py](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/src/language_detection/detector.py) (`LanguageDetector`, `TokenCategory`, `TokenSpan`, `SentenceDetectionResult`)
- **Config:** [language_detection.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/configs/language_detection.json)
- **Token Categories:** `ARABIC_SCRIPT`, `FRANCO`, `ENGLISH`, `MIXED_TOKEN`, `NUMBER`, `PUNCTUATION`, `URL`, `EMAIL`, `MENTION`, `HASHTAG`, `EMOJI`, `AMBIGUOUS`, `UNKNOWN`.
- **Key Design Principles:**
  - **No fake confidence scores:** Ambiguous tokens (`may`, `we`, `men`, `fee`, `had`, `bet`, `tab`, `ya`, etc.) emit `is_uncertain=True` and explicit `possible_categories` + `evidence` strings instead of synthetic probability numbers.
  - **Script vs. dialect separation:** Arabic Unicode script sets `detected_language="arabic_script"` and distinguishes `arabic_script_only_dialect_unverified` (no Egyptian lexical markers) from `arabic_script_with_egyptian_lexical_markers`, explicitly warning that script alone does not prove Egyptian dialect.
  - **Unicode boundary precision:** Arabic word tokenization covers Arabic letter/diacritic blocks while excluding Arabic punctuation (`؟`, `،`, `؛`) and zero-width invisible characters (`\u200b`, `\u200c`, `\ufeff`, `\u200e`, `\u200f`).

### 2.2 Code-Switching Handler (`src/code_switching/`)
- **Implementation:** [handler.py](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/src/code_switching/handler.py) (`CodeSwitchingHandler`, `CodeSwitchingResult`, `RoutedSegment`)
- **Config:** [code_switching.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/configs/code_switching.json)
- **Why Span-Based Processing Over Placeholder Injection:**
  - Empirical probing of `ByT5Transliterator` showed that while synthetic tokens (`__ENG_0__`, `<PH0>`, `[ENG_0]`, `__URL_0__`) survived decoding in 4 test probes, `el __ENG_0__ msh sha8al` produced `ال__ENG_0__` (lacking connector tatweel/spacing), and pure English/Arabic sentences would still incur wasted inference latency.
  - Span-based routing guarantees 100% deterministic token preservation, skips ByT5 completely on non-Franco inputs, and converts neighboring proclitics (`el app` -> `الـ app`, `lel server` -> `للـ server`, `fel login` -> `في الـ login`) cleanly.

### 2.3 Normalization (`src/normalization/`)
- **Implementation:** [normalizer.py](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/src/normalization/normalizer.py) (`EgyptianArabicNormalizer`, `NormalizationResult`)
- **Config:** [normalization.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/configs/normalization.json)
- **Three Isolated Modes:**
  1. `normalize_display(text, protected_ranges=...)` — Conservative user-facing display normalization. Uses an explicit curated lexicon rather than blind global `ه -> ة` or `ى -> ي` rules so words like `كتابه`, `بيته`, `عليه`, `ده`, `كده`, `على`, `إلى`, `مستشفى`, `سلمى`, `معنى`, and negation (`مش`, `مفيش`, `معنديش`) stay intact.
  2. `normalize_search(text)` — Separate aggressive mode for search, deduplication, and comparison (folds Alef variants, `ى -> ي`, `ة -> ه`, strips diacritics and tatweel, collapses 3+ Arabic letter repeats while keeping doubled roots like `ممكن` and `الله`).
  3. `normalize_franco_input(text)` — Conservative Franco pre-processing reducing trailing vowel elongations (`anaaaa -> ana`, `3ayzaaa -> 3ayza`) and 3+ letter runs (`keteeeer -> keteer`, `arooo7 -> aroo7`) while preserving digits (`33`, `3ayza`, `7aga`) and valid Franco variants (`msh`, `mesh`).

### 2.4 Pipeline & Response Schema (`src/pipeline/`)
- **Implementation:** [processor.py](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/src/pipeline/processor.py) (`MasriNLPPipeline`, `PipelineResult`)
- **Config:** [pipeline.json](file:///F:/MNU/Lvl%20400/NLP/MasriNLP/configs/pipeline.json)
- Returned dictionary keys from `PipelineResult.to_dict()`:
  `original_text`, `detected_language`, `detected_scripts`, `dialect_assessment`, `language_spans`, `raw_transliteration`, `code_switching_output`, `normalized_text`, `protected_tokens`, `warnings`, `processing_time_ms`, `model_used`, `is_simulation`.

---

## 3. Local Interactive CLI Usage

Activate the F-drive environment or invoke the project virtual environment directly:

```powershell
# Interactive REPL (auto-selects CUDA if available, otherwise CPU)
F:\MNU\Lvl 400\NLP\MasriNLP\.venv\Scripts\python.exe scripts\demo_masrinlp.py

# Single non-interactive query on CUDA or CPU
F:\MNU\Lvl 400\NLP\MasriNLP\.venv\Scripts\python.exe scripts\demo_masrinlp.py --device cuda --text "el app msh sha8al"

# JSON output mode
F:\MNU\Lvl 400\NLP\MasriNLP\.venv\Scripts\python.exe scripts\demo_masrinlp.py --device cpu --json --text "ana 3andy meeting bokra"
```
