"""Egyptian Arabic and Franco sentiment classification package (Classical ML + AraBERTv02-Twitter)."""

from src.sentiment.arabert_preprocessing import (
    ID2LABEL,
    LABEL2ID,
    normalize_for_arabert_twitter,
)
from src.sentiment.preprocessing import (
    CANONICAL_LABELS,
    RAW_TO_CANONICAL_LABEL,
    extract_text_diagnostics,
    make_dedup_keys,
    map_astd_label,
    normalize_for_sentiment,
)
from src.sentiment.sentiment_classifier import (
    DEFAULT_MODEL_DIR,
    DEFAULT_TRANSFORMER_DIR,
    SentimentClassifier,
    SentimentResult,
    create_sentiment_classifier,
    resolve_auto_sentiment_policy,
)
from src.sentiment.transformer_classifier import (
    DEFAULT_TRANSFORMER_MODEL_DIR,
    TransformerSentimentClassifier,
)

__all__ = [
    "CANONICAL_LABELS",
    "DEFAULT_MODEL_DIR",
    "DEFAULT_TRANSFORMER_DIR",
    "DEFAULT_TRANSFORMER_MODEL_DIR",
    "ID2LABEL",
    "LABEL2ID",
    "RAW_TO_CANONICAL_LABEL",
    "SentimentClassifier",
    "SentimentResult",
    "TransformerSentimentClassifier",
    "create_sentiment_classifier",
    "extract_text_diagnostics",
    "make_dedup_keys",
    "map_astd_label",
    "normalize_for_arabert_twitter",
    "normalize_for_sentiment",
    "resolve_auto_sentiment_policy",
]
