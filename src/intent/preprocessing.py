"""Text preprocessing, AraBERT-aligned normalization, and leakage-dedup keys for Phase 05 intent classification."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Any, Dict

_INVISIBLE_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u200e\u200f\ufe0e\ufe0f]")
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_MENTION_RE = re.compile(r"(?<![A-Za-z0-9_])@[A-Za-z0-9_]+")
_HTML_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"</?[^>]+>")
_HASHTAG_RE = re.compile(r"(?<![A-Za-z0-9_\u0621-\u064A])#([A-Za-z0-9_\u0621-\u064A]+)")
_NON_DIGIT_REPETITION_RE = re.compile(r"([^\d\s])\1{2,}", re.DOTALL)
_DIGIT_ARABIC_RE = re.compile(r"(\d+)([\u0621-\u063A\u0641-\u064A]+)")
_ARABIC_DIGIT_RE = re.compile(r"([\u0621-\u063A\u0641-\u064A]+)(\d+)")
_SINGLE_EMOJI_RE = re.compile(
    r"([\U0001F1E6-\U0001F1FF]|[\U0001F300-\U0001FAFF]|[\u2600-\u27BF]|[\u231A-\u231B]|[\u23E9-\u23FA])"
)
_PUNCT_SPACE_RE = re.compile(r"([!\"#$%&'()*+,\-./:;<=>?@\\^_`{|}~،؛؟…“”«»—–]+)")
_MULTI_SPACE_RE = re.compile(r"\s+")
_ARABIC_CHAR_RE = re.compile(r"[\u0621-\u065F\u066E-\u06D5\u06FA-\u06FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_DIGIT_RE = re.compile(r"[0-9٠-٩]")
_HINDI_TO_ASCII = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

QUESTION_WORDS = frozenset(
    {
        "كم",
        "متى",
        "أين",
        "اين",
        "كيف",
        "ما",
        "ماذا",
        "هل",
        "من",
        "لماذا",
        "وش",
        "ايش",
        "إيه",
        "ايه",
        "امتى",
        "فين",
        "ليه",
        "ازاي",
        "إزاي",
        "مين",
        "كام",
    }
)
NEGATION_AND_CANCEL_MARKERS = frozenset(
    {
        "لا",
        "لم",
        "لن",
        "ما",
        "مش",
        "ميش",
        "مفيش",
        "مافيش",
        "معنديش",
        "بلاش",
        "بدون",
        "غير",
        "الغ",
        "ألغ",
        "الغي",
        "ألغي",
        "الغاء",
        "إلغاء",
        "امسح",
        "احذف",
        "وقف",
        "أوقف",
        "اطفي",
        "أطفئ",
    }
)


def _normalize_intent_base(text: str, *, for_arabert: bool) -> str:
    """Shared conservative intent normalization preserving questions, negation, numbers, and times."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str input, got {type(text).__name__}")

    out = html.unescape(unicodedata.normalize("NFKC", text))
    out = _HTML_BR_RE.sub(" ", out)
    out = _HTML_TAG_RE.sub(" ", out)

    urls: list[str] = []
    if for_arabert:
        out = _URL_RE.sub(" INTENTURLTOKEN ", out)
        out = _EMAIL_RE.sub(" INTENTEMAILTOKEN ", out)
        out = _MENTION_RE.sub(" INTENTUSERTOKEN ", out)
    else:
        def _mask_url(match: re.Match[str]) -> str:
            idx = len(urls)
            urls.append(match.group(0))
            return f" INTENTCLSURLTOKEN{idx} "

        out = _URL_RE.sub(_mask_url, out)

    out = _INVISIBLE_RE.sub("", out)
    out = _ARABIC_DIACRITICS_RE.sub("", out)
    out = out.replace("\u0640", "")
    out = out.translate(_HINDI_TO_ASCII)
    out = _HASHTAG_RE.sub(lambda m: " " + m.group(1).replace("_", " ") + " ", out)
    out = _NON_DIGIT_REPETITION_RE.sub(r"\1\1", out)
    out = _DIGIT_ARABIC_RE.sub(r" \1 \2 ", out)
    out = _ARABIC_DIGIT_RE.sub(r" \1 \2 ", out)
    out = _SINGLE_EMOJI_RE.sub(r" \1 ", out)
    out = _PUNCT_SPACE_RE.sub(r" \1 ", out)

    if for_arabert:
        out = out.replace("INTENTURLTOKEN", "[رابط]")
        out = out.replace("INTENTEMAILTOKEN", "[بريد]")
        out = out.replace("INTENTUSERTOKEN", "[مستخدم]")
    else:
        # Preserve URL tokens intact while lowercasing ordinary Latin command words for classical TF-IDF
        out = _LATIN_CHAR_RE.sub(lambda m: m.group(0).lower(), out)
        for idx, url in enumerate(urls):
            out = out.replace(f"intentclsurltoken{idx}", url)

    return _MULTI_SPACE_RE.sub(" ", out).strip()


def normalize_for_intent_classical(text: str) -> str:
    """Normalize utterances for classical TF-IDF intent models without stripping stopwords or commands."""
    return _normalize_intent_base(text, for_arabert=False)


def normalize_for_intent_arabert(text: str) -> str:
    """Normalize utterances cleanly for AraBERTv02-Twitter (`do_lower_case=False`) intent inference/training."""
    return _normalize_intent_base(text, for_arabert=True)


def make_intent_dedup_keys(text: str) -> Dict[str, str]:
    """Generate strict normalized keys used solely for train-validation leakage & duplicate audits."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str input, got {type(text).__name__}")
    basic = unicodedata.normalize("NFKC", text)
    basic = _INVISIBLE_RE.sub("", basic)
    basic = _ARABIC_DIACRITICS_RE.sub("", basic).replace("\u0640", "")
    basic = basic.translate(_HINDI_TO_ASCII)
    basic_norm = _MULTI_SPACE_RE.sub(" ", basic).strip().lower()

    # Collapse punctuation/spacing variance and orthographical alef/taa/yaa for strict cross-split overlap audit
    strict = re.sub(r"[\"'`~!@#$%^&*()\-_=+\[\]{};:,<.>/?\\|،؛؟…“”«»—–]", " ", basic_norm)
    strict = strict.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    strict = re.sub(r"ة\b", "ه", strict)
    strict = re.sub(r"ى\b", "ي", strict)
    intent_norm = _MULTI_SPACE_RE.sub(" ", strict).strip()
    return {
        "exact_norm_key": basic_norm,
        "intent_norm_key": intent_norm,
    }


def extract_intent_text_diagnostics(text: str) -> Dict[str, Any]:
    """Extract lightweight script, length, question, and negation diagnostics."""
    norm = _normalize_intent_base(text, for_arabert=True)
    words = norm.split() if norm else []
    tokens_lower = {w.lower() for w in words}
    has_question_mark = ("?" in text) or ("؟" in text)
    return {
        "char_len": len(text),
        "norm_char_len": len(norm),
        "word_len": len(words),
        "has_arabic": bool(_ARABIC_CHAR_RE.search(text)),
        "has_latin": bool(_LATIN_CHAR_RE.search(text)),
        "has_digits": bool(_DIGIT_RE.search(text)),
        "has_question_mark": has_question_mark,
        "has_question_word": any(w in QUESTION_WORDS for w in tokens_lower),
        "has_negation_or_cancel": any(w in NEGATION_AND_CANCEL_MARKERS for w in tokens_lower),
    }
