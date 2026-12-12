"""Sentiment normalization, ASTD label mapping, and dataset inspection helpers."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "sentiment.json"

CANONICAL_LABELS: Tuple[str, ...] = ("POSITIVE", "NEGATIVE", "MIXED", "OBJECTIVE")

RAW_TO_CANONICAL_LABEL: Dict[str, str] = {
    "POS": "POSITIVE",
    "NEG": "NEGATIVE",
    "NEUTRAL": "MIXED",
    "OBJ": "OBJECTIVE",
}

_INVISIBLE_RE = re.compile(r"[\u200b\u200c\ufeff\u200e\u200f]")
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_DECORATIVE_TATWEEL_RE = re.compile(r"(?<!ال)(?<!لل)\u0640|\u0640(?!\s+[A-Za-z])")
_ARABIC_CHAR_RE = re.compile(r"[\u0621-\u065F\u066E-\u06D5\u06FA-\u06FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+")
_MENTION_RE = re.compile(r"(?<![A-Za-z0-9_])@[A-Za-z0-9_]+")
_HASHTAG_RE = re.compile(r"(?<![A-Za-z0-9_\u0621-\u064A])\#([A-Za-z0-9_\u0621-\u064A]+)")
_EMOJI_RE = re.compile(
    r"(?:[\U0001F1E6-\U0001F1FF]{2}|[0-9\#*]\uFE0F?\u20E3"
    r"|(?:[\U0001F300-\U0001FAFF\u2600-\u27BF\u231A-\u231B\u23E9-\u23F3\u23F8-\u23FA]"
    r"[\uFE0E\uFE0F\U0001F3FB-\U0001F3FF]?"
    r"(?:\u200D[\U0001F300-\U0001FAFF\u2600-\u27BF\u200D\uFE0E\uFE0F\U0001F3FB-\U0001F3FF]+)*))"
)
_ASCII_EMOTICON_RE = re.compile(r"(?:\^_\^|-_-|:\)|:\(|:D|:P|:\$|T_T|<3)")
_ARABIC_ELONGATION_3PLUS_RE = re.compile(r"([\u0621-\u064A])\1{2,}")
_MULTI_SPACE_RE = re.compile(r"\s+")

EGYPTIAN_SENTIMENT_NEGATIONS = frozenset(
    {"مش", "ميش", "ما", "مفيش", "مافيش", "معنديش", "معرفش", "لا", "لأ", "لم", "لن", "ليس", "غير", "بلاش"}
)
EGYPTIAN_CONTRAST_MARKERS = frozenset({"بس", "لكن", "ولكن", "رغم", "الا", "إلا", "بينما"})


def map_astd_label(raw_label: str) -> str:
    """Map raw ASTD label string strictly to canonical sentiment label without collapsing MIXED."""
    if not isinstance(raw_label, str):
        raise TypeError(f"Expected str label, got {type(raw_label).__name__}")
    cleaned = raw_label.strip().upper()
    if cleaned not in RAW_TO_CANONICAL_LABEL:
        raise ValueError(f"Unknown raw ASTD label: {raw_label!r}")
    return RAW_TO_CANONICAL_LABEL[cleaned]


def normalize_for_sentiment(text: str, split_hashtags: bool = True) -> str:
    """Normalize text for Egyptian sentiment classification without dropping sentiment cues.

    Preserves negation, intensifiers, contrast markers, emojis/emoticons, emotion-bearing
    punctuation ('!', '?', '؟'), English words, and meaningful double-character emphasis,
    while unifying NFKC presentation forms, stripping diacritics/tatweel, and spacing emojis.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str input, got {type(text).__name__}")

    out = unicodedata.normalize("NFKC", text)
    out = _INVISIBLE_RE.sub("", out)
    out = _DECORATIVE_TATWEEL_RE.sub("", out)
    out = _ARABIC_DIACRITICS_RE.sub("", out)

    # Collapse 3+ Arabic character runs to 2 chars (preserves emphasis e.g. كتيير while normalizing noise)
    out = _ARABIC_ELONGATION_3PLUS_RE.sub(r"\1\1", out)

    # Expand multi-word Arabic/English hashtag tokens while preserving sentiment words inside
    if split_hashtags:
        out = _HASHTAG_RE.sub(lambda m: " " + m.group(1).replace("_", " ") + " ", out)

    # Separate emojis, ASCII emoticons, and emotion-bearing punctuation (skipping inside URLs)
    urls: List[str] = []

    def _mask_url(match: re.Match[str]) -> str:
        idx = len(urls)
        urls.append(match.group(0))
        return f" __SENT_URL_{idx}__ "

    out = _URL_RE.sub(_mask_url, out)
    out = _EMOJI_RE.sub(lambda m: f" {m.group(0)} ", out)
    out = _ASCII_EMOTICON_RE.sub(lambda m: f" {m.group(0)} ", out)
    out = re.sub(r"([!؟?]){2,}", r" \1\1 ", out)
    out = re.sub(r"(?<![!؟?])([!؟?])(?![!؟?])", r" \1 ", out)

    # Lowercase Latin tokens only (preserve URLs/words cleanly without aggressive Arabic folding)
    out = _LATIN_CHAR_RE.sub(lambda m: m.group(0).lower(), out)
    for idx, url in enumerate(urls):
        out = out.replace(f"__sent_url_{idx}__", url)
    out = _MULTI_SPACE_RE.sub(" ", out).strip()
    return out


def make_dedup_keys(text: str) -> Dict[str, str]:
    """Compute exact, basic-normalized, aggressive-normalized, and content-only keys for leakage checks."""
    basic = _MULTI_SPACE_RE.sub(" ", unicodedata.normalize("NFKC", text)).strip()
    agg = unicodedata.normalize("NFKC", text)
    agg = _INVISIBLE_RE.sub("", agg)
    agg = _ARABIC_DIACRITICS_RE.sub("", agg)
    agg = agg.replace("\u0640", "")
    agg = re.sub(r"[أإآٱ]", "ا", agg)
    agg = agg.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    agg = _MULTI_SPACE_RE.sub(" ", agg).strip().lower()

    content = _URL_RE.sub(" ", agg)
    content = _MENTION_RE.sub(" ", content)
    content = re.sub(r"\brt\b|رتويت", " ", content)
    content = re.sub(r"[^\w\u0621-\u064A\s]", " ", content)
    content = _MULTI_SPACE_RE.sub(" ", content).strip()

    return {
        "exact_key": text,
        "basic_norm_key": basic,
        "aggressive_norm_key": agg,
        "content_key": content,
    }


def extract_text_diagnostics(text: str) -> Dict[str, object]:
    """Compute lightweight linguistic and structural statistics for a single text sample."""
    nfc = unicodedata.normalize("NFC", text)
    words = nfc.split()
    arabic_chars = len(_ARABIC_CHAR_RE.findall(nfc))
    latin_chars = len(_LATIN_CHAR_RE.findall(nfc))
    emojis = _EMOJI_RE.findall(nfc)
    hashtags = _HASHTAG_RE.findall(nfc)
    return {
        "char_len": len(nfc),
        "word_len": len(words),
        "arabic_chars": arabic_chars,
        "latin_chars": latin_chars,
        "has_arabic": arabic_chars > 0,
        "has_latin": latin_chars > 0,
        "emoji_count": len(emojis),
        "hashtag_count": len(hashtags),
    }


def load_sentiment_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> Dict[str, object]:
    """Load Phase 04A sentiment configuration JSON."""
    return json.loads(Path(config_path).read_text(encoding="utf-8"))
