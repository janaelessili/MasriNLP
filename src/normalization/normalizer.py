"""Configurable Egyptian Arabic display, search, and Franco input normalization."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "normalization.json"

_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\ufeff\u200e\u200f]")
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"
# Keep proclitic Arabic-Latin connector tatweel such as "الـ app" or "للـ project"
_DECORATIVE_TATWEEL_RE = re.compile(r"(?<!ال)(?<!لل)\u0640|\u0640(?!\s+[A-Za-z])")
_DECORATIVE_TATWEEL_V2_RE = re.compile(r"(?<!ال)(?<!لل)(?<!\bل)(?<!\bب)\u0640|\u0640(?!\s+[A-Za-z])")
_MULTI_SPACE_RE = re.compile(r"[ \t\r\n]+")
_ARABIC_TOKEN_RE = re.compile(r"[\u0600-\u06FF]+")
_ARABIC_REPEAT_3PLUS_RE = re.compile(r"([\u0621-\u064A])\1{2,}")

_LATIN_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
_TRAILING_VOWEL_ELONGATION_RE = re.compile(r"([aeiouy])\1{2,}$", re.IGNORECASE)
_LONG_EO_ELONGATION_RE = re.compile(r"([eo])\1{2,}", re.IGNORECASE)
_GENERAL_LETTER_ELONGATION_RE = re.compile(r"([A-Za-z])\1{2,}")


@dataclass(frozen=True)
class NormalizationResult:
    """Detailed output of a normalization pass."""

    original_text: str
    normalized_text: str
    mode: str
    applied_rules: Tuple[str, ...]


def _normalize_repeated_punctuation(text: str) -> str:
    """Collapse excessive repeated punctuation conservatively while keeping '...'."""
    text = re.sub(r"!{2,}", "!", text)
    text = re.sub(r"\?{2,}", "?", text)
    text = re.sub(r"؟{2,}", "؟", text)
    text = re.sub(r",{2,}", ",", text)
    text = re.sub(r"،{2,}", "،", text)
    text = re.sub(r"\.{4,}", "...", text)
    return text


def _normalize_franco_token(token: str) -> str:
    """Conservatively reduce character elongation in a single Franco token without dropping digits."""
    if not any(ch.isalpha() for ch in token):
        return token

    # First collapse trailing vowel elongations (e.g., anaaaa -> ana, 3ayzaaa -> 3ayza)
    # while keeping internal 'oo'/'ee' long vowels intact.
    out = _TRAILING_VOWEL_ELONGATION_RE.sub(r"\1", token)
    # Preserve 'ee' / 'oo' for 3+ internal runs like keteeeer -> keteer, arooo7 -> aroo7
    out = _LONG_EO_ELONGATION_RE.sub(lambda m: m.group(1) * 2, out)
    # Collapse any remaining 3+ letter runs (preserving case of first letter)
    out = _GENERAL_LETTER_ELONGATION_RE.sub(r"\1", out)
    return out


class EgyptianArabicNormalizer:
    """Multi-mode text normalizer for Egyptian Arabic and Franco-Arabic text."""

    def __init__(self, config_path: Path | str = DEFAULT_CONFIG_PATH) -> None:
        self.config_path = Path(config_path)
        cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.display_word_corrections: Dict[str, str] = dict(
            cfg.get("display_word_corrections", {})
        )
        self.display_phrase_corrections: List[Tuple[str, str]] = [
            (pair[0], pair[1]) for pair in cfg.get("display_phrase_corrections", []) if len(pair) == 2
        ]
        self.franco_spelling_variants: Dict[str, List[str]] = dict(
            cfg.get("franco_spelling_variants", {})
        )
        self.preserve_single_letter_proclitic_tatweel: bool = bool(
            cfg.get("preserve_single_letter_proclitic_tatweel", False)
        )
        self.version: str = str(cfg.get("version", "1.0"))

    def normalize_display(
        self,
        text: str,
        protected_ranges: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> NormalizationResult:
        """Apply conservative display normalization preserving dialect, negation, and protected spans.

        If `protected_ranges` (character `[start, end)` intervals) are provided, substrings
        inside those intervals are preserved verbatim while surrounding Arabic/punctuation is
        normalized safely.
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected str input, got {type(text).__name__}")

        if protected_ranges:
            return self._normalize_display_with_protected(text, protected_ranges)

        rules: List[str] = []
        current = unicodedata.normalize("NFC", text)
        if current != text:
            rules.append("unicode_nfc")

        cleaned = _INVISIBLE_CHARS_RE.sub("", current)
        if cleaned != current:
            rules.append("strip_invisible_controls")
        current = cleaned

        tatweel_re = (
            _DECORATIVE_TATWEEL_V2_RE
            if self.preserve_single_letter_proclitic_tatweel
            else _DECORATIVE_TATWEEL_RE
        )
        no_tatweel = tatweel_re.sub("", current)
        if no_tatweel != current:
            rules.append("strip_decorative_tatweel")
        current = no_tatweel

        punct_norm = _normalize_repeated_punctuation(current)
        if punct_norm != current:
            rules.append("normalize_repeated_punctuation")
        current = punct_norm

        spaced = _MULTI_SPACE_RE.sub(" ", current).strip()
        if spaced != current:
            rules.append("whitespace_cleanup")
        current = spaced

        # Apply high-confidence word corrections
        def _replace_ar_word(match: re.Match[str]) -> str:
            tok = match.group(0)
            return self.display_word_corrections.get(tok, tok)

        corrected = _ARABIC_TOKEN_RE.sub(_replace_ar_word, current)
        if corrected != current:
            rules.append("egyptian_display_spelling_corrections")
        current = corrected

        # Apply phrase-level conservative fixes (e.g., "ان شاء الله" -> "إن شاء الله")
        for src_phrase, dst_phrase in self.display_phrase_corrections:
            if src_phrase in current:
                current = current.replace(src_phrase, dst_phrase)
                rules.append(f"phrase_correction:{src_phrase}")

        return NormalizationResult(
            original_text=text,
            normalized_text=current,
            mode="display_conservative",
            applied_rules=tuple(dict.fromkeys(rules)),
        )

    def _normalize_display_with_protected(
        self,
        text: str,
        protected_ranges: Sequence[Tuple[int, int]],
    ) -> NormalizationResult:
        """Normalize unprotected segments while keeping protected spans completely intact."""
        sorted_ranges = sorted(protected_ranges, key=lambda r: (r[0], r[1]))
        pieces: List[str] = []
        rules: List[str] = []
        cursor = 0

        for start, end in sorted_ranges:
            if start < cursor or start < 0 or end > len(text) or end < start:
                continue
            if start > cursor:
                seg = text[cursor:start]
                lead = " " if seg[:1].isspace() else ""
                trail = " " if seg[-1:].isspace() else ""
                # Preserve Arabic-Latin proclitic connector 'الـ' / 'للـ' / ('لـ'/'بـ' in v2) before Latin text
                if self.preserve_single_letter_proclitic_tatweel:
                    proclitic_pat = r"(?:^|\s)(?:[وفب]?ال|لل|[لب])\u0640\s*$"
                    suffixes: Tuple[str, ...] = ("ال", "لل", "ل", "ب")
                else:
                    proclitic_pat = r"(?:^|\s)(?:[وفب]?ال|لل)\u0640\s*$"
                    suffixes = ("ال", "لل")
                keep_proclitic_tatweel = bool(
                    re.match(r"^[A-Za-z]", text[start:end])
                    and re.search(proclitic_pat, seg)
                )
                norm_seg = self.normalize_display(seg)
                seg_text = norm_seg.normalized_text
                if (
                    keep_proclitic_tatweel
                    and any(seg_text.endswith(suf) and (suf in {"ال", "لل"} or re.search(rf"(?:^|\s){suf}$", seg_text)) for suf in suffixes)
                    and not seg_text.endswith("\u0640")
                ):
                    seg_text = seg_text + "\u0640"
                rules.extend(norm_seg.applied_rules)
                if seg_text:
                    pieces.append(f"{lead}{seg_text}{trail}")
                elif seg:
                    pieces.append(" ")
            pieces.append(text[start:end])
            cursor = end

        if cursor < len(text):
            seg = text[cursor:]
            lead = " " if seg[:1].isspace() else ""
            norm_seg = self.normalize_display(seg)
            rules.extend(norm_seg.applied_rules)
            if norm_seg.normalized_text:
                pieces.append(f"{lead}{norm_seg.normalized_text}")

        joined = _MULTI_SPACE_RE.sub(" ", "".join(pieces)).strip()
        return NormalizationResult(
            original_text=text,
            normalized_text=joined,
            mode="display_conservative",
            applied_rules=tuple(dict.fromkeys(["protected_span_preservation", *rules])),
        )

    def normalize_search(
        self,
        text: str,
        strip_punctuation: bool = True,
    ) -> NormalizationResult:
        """Apply aggressive normalization for search, deduplication, and lexical comparison."""
        if not isinstance(text, str):
            raise TypeError(f"Expected str input, got {type(text).__name__}")

        rules: List[str] = ["unicode_nfkc"]
        out = unicodedata.normalize("NFKC", text)
        out = _INVISIBLE_CHARS_RE.sub("", out)
        out = out.replace(_TATWEEL, "")
        out = _ARABIC_DIACRITICS_RE.sub("", out)
        rules.extend(["strip_tatweel", "strip_diacritics"])

        # Aggressive Arabic letter folding (only for search/comparison, never user display)
        out = re.sub(r"[أإآٱ]", "ا", out)
        out = out.replace("ى", "ي")
        out = out.replace("ة", "ه")
        out = out.replace("ؤ", "و").replace("ئ", "ي")
        rules.append("arabic_orthographic_folding")

        out = _ARABIC_REPEAT_3PLUS_RE.sub(r"\1", out)
        out = out.lower()
        rules.append("lowercase_latin")

        if strip_punctuation:
            out = re.sub(r"[^\w\s\u0600-\u06FF]", " ", out)
            rules.append("strip_punctuation")

        out = _MULTI_SPACE_RE.sub(" ", out).strip()
        return NormalizationResult(
            original_text=text,
            normalized_text=out,
            mode="search_aggressive",
            applied_rules=tuple(rules),
        )

    def normalize_franco_input(self, text: str) -> NormalizationResult:
        """Apply conservative Franco normalization (repetitions & spacing) preserving digits."""
        if not isinstance(text, str):
            raise TypeError(f"Expected str input, got {type(text).__name__}")

        rules: List[str] = []
        current = unicodedata.normalize("NFC", text)
        if current != text:
            rules.append("unicode_nfc")

        cleaned = _INVISIBLE_CHARS_RE.sub("", current)
        if cleaned != current:
            rules.append("strip_invisible_controls")
        current = cleaned

        punct_norm = _normalize_repeated_punctuation(current)
        if punct_norm != current:
            rules.append("normalize_repeated_punctuation")
        current = punct_norm

        spaced = _MULTI_SPACE_RE.sub(" ", current).strip()
        if spaced != current:
            rules.append("whitespace_cleanup")
        current = spaced

        def _norm_tok(match: re.Match[str]) -> str:
            tok = match.group(0)
            return _normalize_franco_token(tok)

        reduced = _LATIN_TOKEN_RE.sub(_norm_tok, current)
        if reduced != current:
            rules.append("collapse_franco_elongation")
        current = reduced

        return NormalizationResult(
            original_text=text,
            normalized_text=current,
            mode="franco_input_conservative",
            applied_rules=tuple(dict.fromkeys(rules)),
        )
