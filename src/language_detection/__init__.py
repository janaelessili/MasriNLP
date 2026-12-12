"""Deterministic token-level and sentence-level script & language detection."""

from src.language_detection.detector import (
    DEFAULT_CONFIG_PATH,
    LanguageDetector,
    SentenceDetectionResult,
    TokenCategory,
    TokenSpan,
)

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "LanguageDetector",
    "SentenceDetectionResult",
    "TokenCategory",
    "TokenSpan",
]
