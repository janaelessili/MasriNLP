"""Lightweight, deterministic language and script detection for Egyptian Arabic, Franco, and English."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "language_detection.json"


class TokenCategory(str, Enum):
    """Supported token-level language, script, and structural categories."""

    ARABIC_SCRIPT = "ARABIC_SCRIPT"
    FRANCO = "FRANCO"
    ENGLISH = "ENGLISH"
    MIXED_TOKEN = "MIXED_TOKEN"
    NUMBER = "NUMBER"
    PUNCTUATION = "PUNCTUATION"
    URL = "URL"
    EMAIL = "EMAIL"
    MENTION = "MENTION"
    HASHTAG = "HASHTAG"
    EMOJI = "EMOJI"
    AMBIGUOUS = "AMBIGUOUS"
    UNKNOWN = "UNKNOWN"


# Unicode Arabic letter/diacritic ranges (excluding Arabic punctuation U+060C/061B/061F and BOM U+FEFF)
_ARABIC_CHAR_RE = re.compile(
    r"[\u0621-\u065F\u066E-\u06D5\u06FA-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFC]"
)
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_ARABIZI_DIGIT_WORD_RE = re.compile(
    r"^(?=.*[A-Za-z])(?=.*[2356789])[A-Za-z0-9'-]+$"
)
_DIGIT_WORD_RE = re.compile(r"^(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9'-]+$")
_ENGLISH_SUFFIX_RE = re.compile(
    r"^[a-z]{3,}(?:tion|sion|ment|ness|ity|ing|able|ible|ous|ful|less|ive|ize|ise|ology|graphy)s?$"
)
_ELONGATED_LATIN_RE = re.compile(r"([a-z])\1{2,}")

_EMOJI_PATTERN = (
    r"(?:[\U0001F1E6-\U0001F1FF]{2}"
    r"|[0-9\#*]\uFE0F?\u20E3"
    r"|(?:[\U0001F300-\U0001FAFF\u2600-\u27BF\u231A-\u231B\u23E9-\u23F3\u23F8-\u23FA]"
    r"[\uFE0E\uFE0F\U0001F3FB-\U0001F3FF]?"
    r"(?:\u200D[\U0001F300-\U0001FAFF\u2600-\u27BF\u200D\uFE0E\uFE0F\U0001F3FB-\U0001F3FF]+)*))"
)

_TOKEN_MASTER_RE = re.compile(
    rf"""
    (?P<SKIP>[\u200b\u200c\ufeff\u200e\u200f]+)
    |(?P<EMAIL>[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{{2,}})
    |(?P<URL>(?:https?://|www\.)[^\s<>\"'()\[\]{{}}]+)
    |(?P<MENTION>(?<![A-Za-z0-9_])@[A-Za-z0-9_]+)
    |(?P<HASHTAG>(?<![A-Za-z0-9_\u0621-\u065F\u066E-\u06D5])\#[A-Za-z0-9_\u0621-\u065F\u066E-\u06D5\u06FA-\u06FF]+)
    |(?P<EMOJI>{_EMOJI_PATTERN})
    |(?P<NUMBER>(?<![A-Za-z0-9\u0621-\u065F\u066E-\u06D5])[+\-$€£]?(?:\d+(?:[.,:/\-]\d+)*|[\u0660-\u0669]+(?:[.,:/\-][\u0660-\u0669]+)*)(?:%|٪|[$€£])?(?![A-Za-z0-9\u0621-\u065F\u066E-\u06D5]))
    |(?P<WORD>[A-Za-z0-9\u0621-\u065F\u066E-\u06D5\u06FA-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFC]+(?:['\-][A-Za-z0-9\u0621-\u065F\u066E-\u06D5\u06FA-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFC]+)*)
    |(?P<PUNCT>[.,!?;:؟،؛…\"'()\[\]{{}}<>/\\|\-_+=*&^%~`\#@$€£«»]+)
    |(?P<OTHER>\S+)
    """,
    re.VERBOSE,
)


def _strip_trailing_url_punct(url_text: str) -> str:
    """Trim sentence-ending punctuation accidentally captured at the end of a URL."""
    trimmed = url_text
    while trimmed and trimmed[-1] in ".,!?;:؟،؛\"'":
        trimmed = trimmed[:-1]
    return trimmed


def _collapse_elongation_for_lookup(word: str) -> List[str]:
    """Generate candidate un-elongated stems for lexicon lookup."""
    lower = word.lower()
    candidates: List[str] = []
    if _ELONGATED_LATIN_RE.search(lower):
        # Candidate 1: collapse 3+ runs to 1 char (e.g. anaaaa -> ana, 3ayzaaa -> 3ayza)
        candidates.append(_ELONGATED_LATIN_RE.sub(r"\1", lower))
        # Candidate 2: collapse 3+ runs to 2 chars (e.g. arooo7 -> aroo7, keteeeer -> keteer)
        candidates.append(_ELONGATED_LATIN_RE.sub(r"\1\1", lower))
    return [c for c in dict.fromkeys(candidates) if c != lower]


def _nfc_with_offset_map(text: str) -> Tuple[str, List[int], List[int]]:
    """Normalize text to NFC while tracking exact `[orig_start, orig_end)` offsets per normalized char."""
    if not text:
        return "", [], []

    nfc_direct = unicodedata.normalize("NFC", text)
    if nfc_direct == text and len(nfc_direct) == len(text):
        n = len(text)
        return text, list(range(n)), list(range(1, n + 1))

    norm_chars: List[str] = []
    norm_to_orig_start: List[int] = []
    norm_to_orig_end: List[int] = []

    i = 0
    length = len(text)
    while i < length:
        c_start = i
        i += 1
        while i < length and (
            unicodedata.combining(text[i]) != 0 or unicodedata.category(text[i]) in ("Mn", "Mc", "Me")
        ):
            i += 1
        c_end = i
        norm_cluster = unicodedata.normalize("NFC", text[c_start:c_end])
        if not norm_cluster:
            continue
        for ch in norm_cluster:
            norm_chars.append(ch)
            norm_to_orig_start.append(c_start)
            norm_to_orig_end.append(c_end)

    return "".join(norm_chars), norm_to_orig_start, norm_to_orig_end


@dataclass(frozen=True)
class TokenSpan:
    """Structured token classification span with character offsets and evidence."""

    text: str
    start: int
    end: int
    category: TokenCategory
    evidence: Tuple[str, ...]
    is_uncertain: bool = False
    possible_categories: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize token span to a JSON-compatible dictionary."""
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "category": self.category.value,
            "is_uncertain": self.is_uncertain,
            "possible_categories": list(self.possible_categories),
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class SentenceDetectionResult:
    """Sentence-level detection summary built from token spans."""

    text: str
    detected_language: str
    detected_scripts: Tuple[str, ...]
    dialect_assessment: str
    token_spans: Tuple[TokenSpan, ...]
    warnings: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize sentence detection result to a JSON-compatible dictionary."""
        return {
            "text": self.text,
            "detected_language": self.detected_language,
            "detected_scripts": list(self.detected_scripts),
            "dialect_assessment": self.dialect_assessment,
            "token_spans": [t.to_dict() for t in self.token_spans],
            "warnings": list(self.warnings),
        }


class LanguageDetector:
    """Deterministic script and language detector for Egyptian Arabic, Franco, and English."""

    def __init__(self, config_path: Path | str = DEFAULT_CONFIG_PATH) -> None:
        self.config_path = Path(config_path)
        raw_cfg = json.loads(self.config_path.read_text(encoding="utf-8"))

        self.franco_lexicon: frozenset[str] = frozenset(
            w.lower() for w in raw_cfg.get("franco_lexicon", [])
        )
        self.english_lexicon: frozenset[str] = frozenset(
            w.lower() for w in raw_cfg.get("english_lexicon", [])
        )
        self.ambiguous_lexicon: Dict[str, Dict[str, Any]] = {
            k.lower(): v for k, v in raw_cfg.get("ambiguous_lexicon", {}).items()
        }
        self.english_alphanumeric_whitelist: frozenset[str] = frozenset(
            w.lower() for w in raw_cfg.get("english_alphanumeric_whitelist", [])
        )
        self.franco_proclitics: frozenset[str] = frozenset(
            w.lower() for w in raw_cfg.get("franco_proclitics", [])
        )
        self.egyptian_arabic_markers: frozenset[str] = frozenset(
            raw_cfg.get("egyptian_arabic_lexical_markers", [])
        )
        self.version: str = str(raw_cfg.get("version", "1.0"))
        self.strict_digraph_context: bool = bool(raw_cfg.get("strict_digraph_context", False))
        self.english_morphology_rules: bool = bool(raw_cfg.get("english_morphology_rules", False))
        self.strict_proper_noun_protection: bool = bool(raw_cfg.get("strict_proper_noun_protection", False))
        self.preserve_original_offsets: bool = bool(raw_cfg.get("preserve_original_offsets", False))
        self.relax_neighbor_franco_disambiguation: bool = bool(
            raw_cfg.get("relax_neighbor_franco_disambiguation", False)
        )

    def _match_english_lemma(self, lower: str) -> Optional[str]:
        """Match regular English plural/tense/agentive inflections against `english_lexicon`."""
        if not self.english_morphology_rules or lower in self.franco_lexicon or lower in self.ambiguous_lexicon:
            return None
        candidates: List[str] = []
        if lower.endswith("ies") and len(lower) > 4:
            candidates.append(lower[:-3] + "y")
        if lower.endswith("es") and len(lower) > 4:
            candidates.append(lower[:-2])
        if lower.endswith("s") and not lower.endswith("ss") and len(lower) > 3:
            candidates.append(lower[:-1])
        if lower.endswith("ied") and len(lower) > 4:
            candidates.append(lower[:-3] + "y")
        if lower.endswith("ed") and len(lower) > 4:
            candidates.append(lower[:-1])
            candidates.append(lower[:-2])
        if lower.endswith("ing") and len(lower) > 5:
            stem = lower[:-3]
            candidates.append(stem)
            candidates.append(stem + "e")
            if len(stem) >= 4 and stem[-1] == stem[-2]:
                candidates.append(stem[:-1])
        if lower.endswith("ers") and len(lower) > 5:
            candidates.extend((lower[:-1], lower[:-2], lower[:-3]))
        elif lower.endswith("er") and len(lower) > 4:
            # Guard against Arabizi '-eer' nouns (modeer, kebeer, taqreer -> bogus 'mode'/'kebe')
            if not lower.endswith("eer"):
                candidates.extend((lower[:-1], lower[:-2]))

        for cand in candidates:
            if len(cand) >= 3 and cand in self.english_lexicon and cand not in self.ambiguous_lexicon:
                return cand
        return None

    def _raw_tokenize(self, text: str) -> List[Tuple[str, int, int, str]]:
        """Tokenize text into `(token_text, start, end, raw_kind)` tuples."""
        tokens: List[Tuple[str, int, int, str]] = []
        pos = 0
        length = len(text)
        while pos < length:
            m = _TOKEN_MASTER_RE.search(text, pos)
            if not m:
                break
            kind = m.lastgroup or "OTHER"
            tok = m.group()
            start, end = m.span()
            if kind == "SKIP":
                pos = end
                continue
            if kind == "URL":
                trimmed = _strip_trailing_url_punct(tok)
                if len(trimmed) < len(tok):
                    tok = trimmed
                    end = start + len(trimmed)
            tokens.append((tok, start, end, kind))
            pos = end
        return tokens

    def _classify_word(self, token: str) -> TokenSpan:
        """Pass-1 lexical & Unicode classification for a word/alphanumeric token."""
        raise NotImplementedError  # Unused; handled with offsets below

    def _classify_word_with_span(self, token: str, start: int, end: int) -> TokenSpan:
        has_arabic = bool(_ARABIC_CHAR_RE.search(token))
        has_latin = bool(_LATIN_CHAR_RE.search(token))

        if has_arabic and not has_latin:
            # Pure Arabic script (digits mixed with Arabic are rare, flag if present)
            if re.search(r"[0-9]", token):
                return TokenSpan(
                    text=token,
                    start=start,
                    end=end,
                    category=TokenCategory.MIXED_TOKEN,
                    evidence=("arabic_script_with_ascii_digits",),
                    is_uncertain=True,
                    possible_categories=("ARABIC_SCRIPT", "NUMBER"),
                )
            return TokenSpan(
                text=token,
                start=start,
                end=end,
                category=TokenCategory.ARABIC_SCRIPT,
                evidence=("unicode_arabic_script", "script_only_not_dialect_proof"),
            )

        if has_arabic and has_latin:
            return TokenSpan(
                text=token,
                start=start,
                end=end,
                category=TokenCategory.MIXED_TOKEN,
                evidence=("mixed_arabic_and_latin_script_in_token",),
                is_uncertain=True,
                possible_categories=("ARABIC_SCRIPT", "FRANCO", "ENGLISH"),
            )

        lower = token.lower()

        if lower in self.english_alphanumeric_whitelist:
            return TokenSpan(
                text=token,
                start=start,
                end=end,
                category=TokenCategory.ENGLISH,
                evidence=("english_alphanumeric_whitelist",),
            )

        if _ARABIZI_DIGIT_WORD_RE.match(token):
            ev = ["arabizi_digit_convention"]
            if lower in self.franco_lexicon or any(
                c in self.franco_lexicon for c in _collapse_elongation_for_lookup(lower)
            ):
                ev.append("franco_lexicon_match")
            return TokenSpan(
                text=token,
                start=start,
                end=end,
                category=TokenCategory.FRANCO,
                evidence=tuple(ev),
            )

        # Check explicit ambiguous words BEFORE committing to English/Franco
        if lower in self.ambiguous_lexicon:
            entry = self.ambiguous_lexicon[lower]
            return TokenSpan(
                text=token,
                start=start,
                end=end,
                category=TokenCategory.AMBIGUOUS,
                evidence=("ambiguous_lexicon_match", str(entry.get("reason", ""))),
                is_uncertain=True,
                possible_categories=tuple(entry.get("candidates", ["ENGLISH", "FRANCO"])),
            )

        in_franco = lower in self.franco_lexicon
        in_english = lower in self.english_lexicon
        if in_franco and not in_english:
            return TokenSpan(
                text=token,
                start=start,
                end=end,
                category=TokenCategory.FRANCO,
                evidence=("franco_lexicon_match",),
            )
        if in_english and not in_franco:
            return TokenSpan(
                text=token,
                start=start,
                end=end,
                category=TokenCategory.ENGLISH,
                evidence=("english_lexicon_match",),
            )
        if in_franco and in_english:
            return TokenSpan(
                text=token,
                start=start,
                end=end,
                category=TokenCategory.AMBIGUOUS,
                evidence=("present_in_both_lexicons",),
                is_uncertain=True,
                possible_categories=("ENGLISH", "FRANCO"),
            )

        # Check hyphenated tokens (e.g., el-gam3a vs el-project vs real-time)
        if "-" in lower:
            parts = [p for p in lower.split("-") if p]
            if len(parts) == 2 and parts[0] in self.franco_proclitics:
                stem_span = self._classify_word_with_span(parts[1], start, end)
                if stem_span.category == TokenCategory.FRANCO:
                    return TokenSpan(
                        text=token,
                        start=start,
                        end=end,
                        category=TokenCategory.FRANCO,
                        evidence=("franco_proclitic_with_franco_stem",),
                    )
                if stem_span.category == TokenCategory.ENGLISH:
                    return TokenSpan(
                        text=token,
                        start=start,
                        end=end,
                        category=TokenCategory.MIXED_TOKEN,
                        evidence=("franco_proclitic_with_english_stem",),
                        possible_categories=("FRANCO", "ENGLISH"),
                    )
            if all(p in self.english_lexicon for p in parts):
                return TokenSpan(
                    text=token,
                    start=start,
                    end=end,
                    category=TokenCategory.ENGLISH,
                    evidence=("hyphenated_english_components",),
                )

        # Check elongated Latin lookup (e.g. anaaaa -> ana, helloooo -> hello)
        for cand in _collapse_elongation_for_lookup(lower):
            if cand in self.franco_lexicon and cand not in self.english_lexicon:
                return TokenSpan(
                    text=token,
                    start=start,
                    end=end,
                    category=TokenCategory.FRANCO,
                    evidence=("elongated_franco_lexicon_match", f"base:{cand}"),
                )
            if cand in self.english_lexicon and cand not in self.franco_lexicon:
                return TokenSpan(
                    text=token,
                    start=start,
                    end=end,
                    category=TokenCategory.ENGLISH,
                    evidence=("elongated_english_lexicon_match", f"base:{cand}"),
                )

        # Check English contractions not explicitly listed (e.g. wasn't, project's)
        if "'" in lower:
            stem = lower.split("'", 1)[0]
            if stem in self.english_lexicon:
                return TokenSpan(
                    text=token,
                    start=start,
                    end=end,
                    category=TokenCategory.ENGLISH,
                    evidence=("english_contraction_or_possessive",),
                )

        # Alphanumeric with non-Arabizi digits (0, 1, 4) or version strings
        if _DIGIT_WORD_RE.match(token):
            return TokenSpan(
                text=token,
                start=start,
                end=end,
                category=TokenCategory.UNKNOWN,
                evidence=("alphanumeric_unlisted_pattern",),
                is_uncertain=True,
                possible_categories=("ENGLISH", "FRANCO", "NUMBER"),
            )

        # English inflection morphology (e.g. results -> result, lights -> light, booked -> book)
        lemma = self._match_english_lemma(lower)
        if lemma is not None:
            return TokenSpan(
                text=token,
                start=start,
                end=end,
                category=TokenCategory.ENGLISH,
                evidence=("english_morphological_inflection", f"base:{lemma}"),
            )

        # CamelCase technical terms / uppercase English acronyms not matching Franco lexicon
        if self.strict_proper_noun_protection and lower not in self.franco_lexicon:
            is_upper_acronym = token.isupper() and token.isalpha() and 2 <= len(token) <= 6
            is_camel_case = bool(re.match(r"^[A-Z][a-z]+(?:[A-Z][A-Za-z]+)+$", token))
            if is_upper_acronym or is_camel_case:
                return TokenSpan(
                    text=token,
                    start=start,
                    end=end,
                    category=TokenCategory.ENGLISH,
                    evidence=("english_proper_or_acronym_pattern",),
                )

        # Orthographic / morphological heuristics for out-of-vocabulary Latin words
        if _ENGLISH_SUFFIX_RE.match(lower):
            return TokenSpan(
                text=token,
                start=start,
                end=end,
                category=TokenCategory.ENGLISH,
                evidence=("english_morphological_suffix",),
                is_uncertain=True,
                possible_categories=("ENGLISH",),
            )

        # Letters 'p' and 'v' are strong English cues when free of Franco markers
        if re.search(r"[pv]", lower) and not re.search(r"(?:kh|gh|3|7|2|5|6|8|9)", lower):
            # Guard against common Arabized typos like 'plz' -> English slang
            if len(lower) >= 3:
                return TokenSpan(
                    text=token,
                    start=start,
                    end=end,
                    category=TokenCategory.ENGLISH,
                    evidence=("latin_non_arabic_phoneme_cue_pv",),
                    is_uncertain=True,
                    possible_categories=("ENGLISH", "FRANCO"),
                )

        # Franco orthographic cues: strict mode suppresses false-positive English 'ay'/'ee'/'oo'/'ght' matches
        if self.strict_digraph_context:
            has_non_eng_gh = bool(re.search(r"gh", lower)) and "ght" not in lower
            if re.search(r"(?:kh|3|7)", lower) or has_non_eng_gh:
                return TokenSpan(
                    text=token,
                    start=start,
                    end=end,
                    category=TokenCategory.FRANCO,
                    evidence=("franco_strict_orthographic_cue",),
                    is_uncertain=True,
                    possible_categories=("FRANCO", "ENGLISH"),
                )
        elif re.search(r"(?:kh|gh|aa|ee|oo|ei|ay|ey|3|7)", lower):
            return TokenSpan(
                text=token,
                start=start,
                end=end,
                category=TokenCategory.FRANCO,
                evidence=("franco_orthographic_digraph_cue",),
                is_uncertain=True,
                possible_categories=("FRANCO", "ENGLISH"),
            )

        return TokenSpan(
            text=token,
            start=start,
            end=end,
            category=TokenCategory.UNKNOWN,
            evidence=("no_decisive_lexical_or_orthographic_match",),
            is_uncertain=True,
            possible_categories=("ENGLISH", "FRANCO"),
        )

    def _apply_context_pass(self, spans: List[TokenSpan]) -> List[TokenSpan]:
        """Pass-2 contextual disambiguation for AMBIGUOUS and UNKNOWN Latin tokens."""
        resolved = list(spans)

        # Gather confident lexical context counts (excluding punctuation/numbers/etc.)
        franco_anchors = sum(
            1 for s in spans if s.category == TokenCategory.FRANCO and not s.is_uncertain
        )
        english_anchors = sum(
            1 for s in spans if s.category == TokenCategory.ENGLISH and not s.is_uncertain
        )

        # Find nearest non-punctuation left and right lexical neighbors
        def neighbor_categories(idx: int) -> Tuple[Optional[TokenCategory], Optional[TokenCategory]]:
            left_cat = None
            for j in range(idx - 1, -1, -1):
                if spans[j].category not in {TokenCategory.PUNCTUATION, TokenCategory.EMOJI}:
                    left_cat = spans[j].category
                    break
            right_cat = None
            for j in range(idx + 1, len(spans)):
                if spans[j].category not in {TokenCategory.PUNCTUATION, TokenCategory.EMOJI}:
                    right_cat = spans[j].category
                    break
            return left_cat, right_cat

        for idx, span in enumerate(spans):
            if span.category not in {TokenCategory.AMBIGUOUS, TokenCategory.UNKNOWN}:
                continue
            if not _LATIN_CHAR_RE.search(span.text):
                continue

            left_cat, right_cat = neighbor_categories(idx)
            lower = span.text.lower()

            # Preserve explicit uncertainty on ambiguous words like "may" unless surrounded
            # exclusively by unanimous multi-word context of one language!
            if span.category == TokenCategory.AMBIGUOUS:
                # Special handling: "el" before English noun in mixed sentence stays FRANCO proclitic
                if lower == "el" and right_cat in {TokenCategory.ENGLISH, TokenCategory.FRANCO}:
                    resolved[idx] = TokenSpan(
                        text=span.text,
                        start=span.start,
                        end=span.end,
                        category=TokenCategory.FRANCO,
                        evidence=span.evidence + ("contextual_proclitic_before_noun",),
                        is_uncertain=False,
                        possible_categories=(),
                    )
                    continue

                if english_anchors >= 2 and franco_anchors == 0 and (
                    left_cat == TokenCategory.ENGLISH or right_cat == TokenCategory.ENGLISH
                ):
                    resolved[idx] = TokenSpan(
                        text=span.text,
                        start=span.start,
                        end=span.end,
                        category=TokenCategory.ENGLISH,
                        evidence=span.evidence + ("resolved_by_unanimous_english_context",),
                        is_uncertain=True,
                        possible_categories=span.possible_categories,
                    )
                elif (
                    self.relax_neighbor_franco_disambiguation
                    and lower != "may"
                    and left_cat == TokenCategory.FRANCO
                    and right_cat == TokenCategory.FRANCO
                ):
                    resolved[idx] = TokenSpan(
                        text=span.text,
                        start=span.start,
                        end=span.end,
                        category=TokenCategory.FRANCO,
                        evidence=span.evidence + ("resolved_by_adjacent_franco_neighbors",),
                        is_uncertain=True,
                        possible_categories=span.possible_categories,
                    )
                elif (
                    franco_anchors >= 2
                    and english_anchors == 0
                    and (left_cat == TokenCategory.FRANCO or right_cat == TokenCategory.FRANCO)
                    and lower != "may"
                ):
                    # Note: keep "may" ambiguous in mixed/Franco context unless explicit user intent
                    resolved[idx] = TokenSpan(
                        text=span.text,
                        start=span.start,
                        end=span.end,
                        category=TokenCategory.FRANCO,
                        evidence=span.evidence + ("resolved_by_unanimous_franco_context",),
                        is_uncertain=True,
                        possible_categories=span.possible_categories,
                    )
                continue

            # Guard against absorbing English-like words (-ght) into Franco UNKNOWN neighborhood
            looks_like_eng_ght = self.strict_digraph_context and "ght" in lower

            # UNKNOWN Latin word contextual fallback
            if (
                not looks_like_eng_ght
                and (
                    (left_cat == TokenCategory.FRANCO and right_cat in {TokenCategory.FRANCO, None} and franco_anchors >= 1)
                    or (right_cat == TokenCategory.FRANCO and left_cat in {TokenCategory.FRANCO, None} and franco_anchors >= 1)
                )
            ):
                resolved[idx] = TokenSpan(
                    text=span.text,
                    start=span.start,
                    end=span.end,
                    category=TokenCategory.FRANCO,
                    evidence=span.evidence + ("contextual_franco_neighborhood",),
                    is_uncertain=True,
                    possible_categories=("FRANCO", "UNKNOWN"),
                )
            elif (
                left_cat == TokenCategory.ENGLISH
                and right_cat in {TokenCategory.ENGLISH, None}
                and english_anchors >= 1
            ) or (
                right_cat == TokenCategory.ENGLISH
                and left_cat in {TokenCategory.ENGLISH, None}
                and english_anchors >= 1
            ):
                resolved[idx] = TokenSpan(
                    text=span.text,
                    start=span.start,
                    end=span.end,
                    category=TokenCategory.ENGLISH,
                    evidence=span.evidence + ("contextual_english_neighborhood",),
                    is_uncertain=True,
                    possible_categories=("ENGLISH", "UNKNOWN"),
                )

        return resolved

    def detect_tokens(self, text: str) -> List[TokenSpan]:
        """Detect token-level spans with categories, exact character offsets, and evidence."""
        if not isinstance(text, str):
            raise TypeError(f"Expected str input, got {type(text).__name__}")
        nfc_text, norm_to_orig_start, norm_to_orig_end = _nfc_with_offset_map(text)
        raw_tokens = self._raw_tokenize(nfc_text)

        first_pass: List[TokenSpan] = []
        kind_map = {
            "EMAIL": TokenCategory.EMAIL,
            "URL": TokenCategory.URL,
            "MENTION": TokenCategory.MENTION,
            "HASHTAG": TokenCategory.HASHTAG,
            "EMOJI": TokenCategory.EMOJI,
            "NUMBER": TokenCategory.NUMBER,
            "PUNCT": TokenCategory.PUNCTUATION,
        }

        for tok, n_start, n_end, kind in raw_tokens:
            if self.preserve_original_offsets and n_end > 0:
                orig_start = norm_to_orig_start[n_start]
                orig_end = norm_to_orig_end[n_end - 1]
                orig_tok = text[orig_start:orig_end]
            else:
                orig_start, orig_end, orig_tok = n_start, n_end, tok

            if kind in kind_map:
                first_pass.append(
                    TokenSpan(
                        text=orig_tok,
                        start=orig_start,
                        end=orig_end,
                        category=kind_map[kind],
                        evidence=(f"structural_{kind.lower()}_pattern",),
                    )
                )
            elif kind == "WORD":
                classified = self._classify_word_with_span(tok, orig_start, orig_end)
                if orig_tok != classified.text:
                    classified = TokenSpan(
                        text=orig_tok,
                        start=orig_start,
                        end=orig_end,
                        category=classified.category,
                        evidence=classified.evidence,
                        is_uncertain=classified.is_uncertain,
                        possible_categories=classified.possible_categories,
                    )
                first_pass.append(classified)
            else:
                first_pass.append(
                    TokenSpan(
                        text=orig_tok,
                        start=orig_start,
                        end=orig_end,
                        category=TokenCategory.UNKNOWN,
                        evidence=("unrecognized_symbol_or_char",),
                        is_uncertain=True,
                    )
                )

        return self._apply_context_pass(first_pass)

    def detect(self, text: str) -> SentenceDetectionResult:
        """Analyze token spans and compute sentence-level script & language summary."""
        if not isinstance(text, str):
            raise TypeError(f"Expected str input, got {type(text).__name__}")
        nfc_text = unicodedata.normalize("NFC", text)
        spans = self.detect_tokens(text)
        reported_text = text if self.preserve_original_offsets else nfc_text

        cats = {s.category for s in spans}
        has_arabic = TokenCategory.ARABIC_SCRIPT in cats
        has_franco = TokenCategory.FRANCO in cats
        has_english = TokenCategory.ENGLISH in cats
        has_mixed_tok = TokenCategory.MIXED_TOKEN in cats
        has_ambiguous = TokenCategory.AMBIGUOUS in cats
        has_unknown = TokenCategory.UNKNOWN in cats

        scripts: List[str] = []
        if has_arabic or _ARABIC_CHAR_RE.search(nfc_text):
            scripts.append("arabic")
        if has_franco or has_english or has_ambiguous or has_mixed_tok or _LATIN_CHAR_RE.search(nfc_text):
            scripts.append("latin")
        if not scripts:
            scripts.append("none")

        warnings: List[str] = []

        # Determine sentence-level detected_language
        active_langs = []
        if has_arabic:
            active_langs.append("arabic_script")
        if has_franco:
            active_langs.append("franco")
        if has_english:
            active_langs.append("english")

        if has_mixed_tok and len(active_langs) <= 1:
            # Check if mixed token introduces franco/english/arabic
            if any("franco_proclitic_with_english_stem" in s.evidence for s in spans):
                detected_language = "mixed_franco_english"
            else:
                detected_language = "mixed_token_script"
        elif len(active_langs) == 3:
            detected_language = "mixed_arabic_franco_english"
        elif set(active_langs) == {"franco", "english"}:
            detected_language = "mixed_franco_english"
        elif set(active_langs) == {"arabic_script", "franco"}:
            detected_language = "mixed_arabic_franco"
        elif set(active_langs) == {"arabic_script", "english"}:
            detected_language = "mixed_arabic_english"
        elif active_langs == ["arabic_script"]:
            detected_language = "arabic_script"
        elif active_langs == ["franco"]:
            detected_language = "franco"
        elif active_langs == ["english"]:
            detected_language = "english"
        elif has_ambiguous:
            detected_language = "ambiguous"
        elif has_unknown:
            detected_language = "unknown"
        elif spans:
            detected_language = "structured_only"
        else:
            detected_language = "empty"

        # Explicit dialect vs script assessment
        arabic_tokens = [s.text for s in spans if s.category == TokenCategory.ARABIC_SCRIPT]
        egy_markers_found = [t for t in arabic_tokens if t in self.egyptian_arabic_markers]

        if has_arabic and not has_franco:
            if egy_markers_found:
                dialect_assessment = "arabic_script_with_egyptian_lexical_markers"
                warnings.append(
                    "Arabic script detected with Egyptian lexical markers; script alone does not prove dialect."
                )
            else:
                dialect_assessment = "arabic_script_only_dialect_unverified"
                warnings.append(
                    "Arabic script detected; Egyptian dialect cannot be reliably inferred from Arabic script alone."
                )
        elif has_franco and has_arabic:
            dialect_assessment = "mixed_egyptian_franco_and_arabic_script"
        elif has_franco:
            dialect_assessment = "egyptian_franco_orthography_detected"
        elif has_english and not has_franco and not has_arabic:
            dialect_assessment = "english_latin_script"
        else:
            dialect_assessment = "non_dialectal_or_uncertain"

        uncertain_tokens = [s for s in spans if s.is_uncertain]
        for u in uncertain_tokens:
            if u.category == TokenCategory.AMBIGUOUS:
                warnings.append(
                    f"Ambiguous token '{u.text}' (candidates: {', '.join(u.possible_categories)})."
                )
            elif u.category == TokenCategory.UNKNOWN:
                warnings.append(f"Unclassified token '{u.text}' marked as UNKNOWN.")

        return SentenceDetectionResult(
            text=reported_text,
            detected_language=detected_language,
            detected_scripts=tuple(scripts),
            dialect_assessment=dialect_assessment,
            token_spans=tuple(spans),
            warnings=tuple(dict.fromkeys(warnings)),
        )
