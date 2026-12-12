"""AraBERTv02-Twitter aligned text preprocessing for Egyptian Arabic sentiment."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Dict

from src.sentiment.preprocessing import CANONICAL_LABELS

LABEL2ID: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(CANONICAL_LABELS)}
ID2LABEL: Dict[int, str] = {idx: lbl for idx, lbl in enumerate(CANONICAL_LABELS)}

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_MENTION_RE = re.compile(r"(?<![A-Za-z0-9_])@[A-Za-z0-9_]+")
_HTML_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"</?[^>]+>")
_INVISIBLE_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u200e\u200f\ufe0e\ufe0f]")
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_HASHTAG_RE = re.compile(r"(?<![A-Za-z0-9_\u0621-\u064A])#([A-Za-z0-9_\u0621-\u064A]+)")
_NON_DIGIT_REPETITION_RE = re.compile(r"([^\d\s])\1{2,}", re.DOTALL)
_DIGIT_ARABIC_RE = re.compile(r"(\d+)([\u0621-\u063A\u0641-\u064A]+)")
_ARABIC_DIGIT_RE = re.compile(r"([\u0621-\u063A\u0641-\u064A]+)(\d+)")
_SINGLE_EMOJI_RE = re.compile(
    r"([\U0001F1E6-\U0001F1FF]|[\U0001F300-\U0001FAFF]|[\u2600-\u27BF]|[\u231A-\u231B]|[\u23E9-\u23FA])"
)
_PUNCT_SPACE_RE = re.compile(r"([!\"#$%&'()*+,\-./:;<=>?@\\^_`{|}~،؛؟…“”«»—–]+)")
_MULTI_SPACE_RE = re.compile(r"\s+")

_HINDI_TO_ASCII = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize_for_arabert_twitter(
    text: str,
    *,
    split_hashtags: bool = True,
    replace_urls_emails_mentions: bool = True,
) -> str:
    """Normalize text compatibly with `aubmindlab/bert-base-arabertv02-twitter` without erasing sentiment cues.

    Follows upstream AraBERTv02-Twitter conventions (`strip_tashkeel`, `strip_tatweel`,
    URL/email/mention placeholders `[رابط]`/`[بريد]`/`[مستخدم]`, Hindi-to-ASCII digits,
    non-digit repetition collapse >2 -> 2, emoji isolation + `\uFE0F` removal so emojis
    like heart match `vocab.txt`, and exact casing preservation since `do_lower_case=False`).
    Crucially avoids aggressive Arabic folding (`أ/إ/آ`, `ة`, `ي/ى`), negation removal, or stopword removal.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str input, got {type(text).__name__}")

    out = html.unescape(unicodedata.normalize("NFKC", text))
    out = _HTML_BR_RE.sub(" ", out)
    out = _HTML_TAG_RE.sub(" ", out)

    if replace_urls_emails_mentions:
        out = _URL_RE.sub(" ARABERTURLTOKEN ", out)
        out = _EMAIL_RE.sub(" ARABERTEMAILTOKEN ", out)
        out = _MENTION_RE.sub(" ARABERTUSERTOKEN ", out)

    # Remove invisible format chars and emoji variation selector FE0F/FE0E so hearts & icons hit vocab.txt
    out = _INVISIBLE_RE.sub("", out)
    # Remove Arabic diacritics and decorative tatweel
    out = _ARABIC_DIACRITICS_RE.sub("", out)
    out = out.replace("\u0640", "")
    # Map Hindi/Eastern Arabic digits to ASCII 0-9
    out = out.translate(_HINDI_TO_ASCII)

    if split_hashtags:
        out = _HASHTAG_RE.sub(lambda m: " " + m.group(1).replace("_", " ") + " ", out)

    # Collapse 3+ consecutive identical non-digit characters to 2 chars (preserves conversational emphasis)
    out = _NON_DIGIT_REPETITION_RE.sub(r"\1\1", out)

    # Separate digits attached directly to Arabic letters
    out = _DIGIT_ARABIC_RE.sub(r" \1 \2 ", out)
    out = _ARABIC_DIGIT_RE.sub(r" \1 \2 ", out)

    # Isolate individual emojis so adjacent emojis tokenize independently instead of producing [UNK]
    out = _SINGLE_EMOJI_RE.sub(r" \1 ", out)

    # Space punctuation cleanly before restoring special bracketed placeholders
    out = _PUNCT_SPACE_RE.sub(r" \1 ", out)

    if replace_urls_emails_mentions:
        out = out.replace("ARABERTURLTOKEN", "[رابط]")
        out = out.replace("ARABERTEMAILTOKEN", "[بريد]")
        out = out.replace("ARABERTUSERTOKEN", "[مستخدم]")

    out = _MULTI_SPACE_RE.sub(" ", out).strip()
    return out
