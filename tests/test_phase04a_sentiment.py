"""Unit and integration tests for Phase 04A sentiment dataset engineering and classification."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.language_detection import LanguageDetector
from src.pipeline import MasriNLPPipeline
from src.sentiment.preprocessing import (
    CANONICAL_LABELS,
    RAW_TO_CANONICAL_LABEL,
    extract_text_diagnostics,
    make_dedup_keys,
    map_astd_label,
    normalize_for_sentiment,
)
from src.sentiment.sentiment_classifier import SentimentClassifier, SentimentResult


EXPECTED_RESULT_KEYS = {
    "original_text",
    "processed_text",
    "sentiment",
    "model_name",
    "class_scores",
    "score_type",
    "warnings",
    "processing_time_ms",
    "is_simulation",
}


class _NoProcessPipelineSpy:
    """Minimal spy verifying Arabic-only inputs do not trigger Franco transliteration."""

    def __init__(self) -> None:
        self.detector = LanguageDetector()
        self.process_called = False

    def process(self, text: str, include_raw_transliteration: bool = False):  # noqa: ARG002
        self.process_called = True
        raise AssertionError("MasriNLPPipeline.process must not be called when no Franco tokens exist.")


def test_label_mapping_preserves_mixed_distinct_from_objective() -> None:
    assert CANONICAL_LABELS == ("POSITIVE", "NEGATIVE", "MIXED", "OBJECTIVE")
    assert RAW_TO_CANONICAL_LABEL["POS"] == "POSITIVE"
    assert RAW_TO_CANONICAL_LABEL["NEG"] == "NEGATIVE"
    assert RAW_TO_CANONICAL_LABEL["NEUTRAL"] == "MIXED"
    assert RAW_TO_CANONICAL_LABEL["OBJ"] == "OBJECTIVE"
    assert map_astd_label("POS") == "POSITIVE"
    assert map_astd_label("neg") == "NEGATIVE"
    assert map_astd_label("NEUTRAL") == "MIXED"
    assert map_astd_label("OBJ") == "OBJECTIVE"
    assert map_astd_label("NEUTRAL") != map_astd_label("OBJ")
    with pytest.raises(ValueError):
        map_astd_label("UNKNOWN_LABEL")


def test_normalization_and_dedup_keys_preserve_signals() -> None:
    sample = "الخدمة تحفةةة أوي!! #مصر_الحلوة https://example.com/a_b 😊"
    norm = normalize_for_sentiment(sample)
    assert "تحفةة" in norm  # 3+ elongation reduced conservatively to 2 chars
    assert "أوي" in norm  # sentiment normalizer preserves lexical forms lightly
    assert "مصر الحلوة" in norm  # underscore inside hashtag split to words
    assert "https://example.com/a_b" in norm  # URL preserved intact
    assert "😊" in norm  # emoji preserved

    keys_a = make_dedup_keys("شكرًا   جزيلا")
    keys_b = make_dedup_keys("شكرا جزيلا")
    assert keys_a["exact_key"] != keys_b["exact_key"]
    assert keys_a["aggressive_norm_key"] == keys_b["aggressive_norm_key"]
    assert make_dedup_keys("شكرًا جزيلا!!!")["content_key"] == keys_b["content_key"]

    diag = extract_text_diagnostics("RT #مصر awesome http://x.y 😊")
    assert diag["hashtag_count"] == 1
    assert diag["emoji_count"] == 1
    assert diag["has_arabic"] is True
    assert diag["has_latin"] is True


def test_splits_exist_have_all_four_classes_and_zero_leakage() -> None:
    splits_dir = PROJECT_ROOT / "data" / "splits" / "sentiment"
    train_path = splits_dir / "train.csv"
    val_path = splits_dir / "validation.csv"
    test_path = splits_dir / "test.csv"
    manifest_path = splits_dir / "split_manifest.json"

    assert train_path.is_file(), "train.csv must be generated before running tests."
    assert val_path.is_file(), "validation.csv must be generated before running tests."
    assert test_path.is_file(), "test.csv must be generated before running tests."
    assert manifest_path.is_file()

    # Structural leakage audit only (no model inference or tuning on test.csv).
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    for df in (train_df, val_df, test_df):
        assert set(CANONICAL_LABELS).issubset(set(df["canonical_label"].unique()))

    for col in ("exact_key", "basic_norm_key", "aggressive_norm_key", "content_key", "group_id"):
        tr_set = set(train_df[col].astype(str))
        va_set = set(val_df[col].astype(str))
        te_set = set(test_df[col].astype(str))
        assert tr_set.isdisjoint(va_set), f"Overlap between train and validation on {col}"
        assert tr_set.isdisjoint(te_set), f"Overlap between train and test on {col}"
        assert va_set.isdisjoint(te_set), f"Overlap between validation and test on {col}"


def test_saved_model_artifacts_and_roundtrip_consistency() -> None:
    sentiment_models_root = PROJECT_ROOT / "models" / "sentiment"
    for name in ("naive_bayes", "logistic_regression", "linear_svm", "selected"):
        mdir = sentiment_models_root / name
        assert (mdir / "pipeline.joblib").is_file()
        assert (mdir / "model_config.json").is_file()
        assert (mdir / "label_mapping.json").is_file()
        assert (mdir / "metrics.json").is_file()
        assert (mdir / "training_manifest.json").is_file()

    selected_cfg = json.loads((sentiment_models_root / "selected" / "model_config.json").read_text(encoding="utf-8"))
    source_family = selected_cfg["model_key"]
    selected_pipe = joblib.load(sentiment_models_root / "selected" / "pipeline.joblib")
    source_pipe = joblib.load(sentiment_models_root / source_family / "pipeline.joblib")

    probe = [
        normalize_for_sentiment("المطعم جميل جدا والخدمة ممتازة"),
        normalize_for_sentiment("الخدمة سيئة جدا ومش كويسة خالص"),
        normalize_for_sentiment("الاجتماع الساعة عشرة الصبح"),
    ]
    assert list(selected_pipe.predict(probe)) == list(source_pipe.predict(probe))


def test_sentiment_classifier_schema_arabic_only_and_warnings(tmp_path: Path) -> None:
    spy_pipeline = _NoProcessPipelineSpy()
    classifier = SentimentClassifier(pipeline=spy_pipeline)  # type: ignore[arg-type]

    res = classifier.predict("المطعم ده أكله حلو أوي والخدمة ممتازة")
    assert isinstance(res, SentimentResult)
    assert spy_pipeline.process_called is False

    payload = res.to_dict()
    assert set(payload.keys()) == EXPECTED_RESULT_KEYS
    assert payload["is_simulation"] is False
    assert payload["sentiment"] in CANONICAL_LABELS
    assert set(payload["class_scores"].keys()) == set(CANONICAL_LABELS)
    assert payload["score_type"] in {"predict_proba", "decision_function"}
    if payload["score_type"] == "predict_proba":
        assert abs(sum(payload["class_scores"].values()) - 1.0) < 1e-3

    # English-only warning check
    eng_res = classifier.predict("This application is very slow and keeps crashing")
    assert any("English-only" in w for w in eng_res.warnings)

    # Ambiguous word ('may') / non-sentiment structured-only warning checks
    amb_res = classifier.predict("قد يحضر الاجتماع")
    assert amb_res.sentiment in CANONICAL_LABELS

    struct_res = classifier.predict("123456 https://example.com")
    assert any("structured_only" in w or "unknown" in w for w in struct_res.warnings)

    # Empty / invalid input handling
    with pytest.raises(ValueError):
        classifier.predict("   ")
    with pytest.raises(TypeError):
        classifier.predict(123)  # type: ignore[arg-type]

    # Security boundary check on untrusted model_dir
    with pytest.raises(ValueError):
        SentimentClassifier(model_dir=tmp_path, allow_untrusted_model_dir=False)


def test_end_to_end_franco_and_code_switching_sentiment() -> None:
    pipeline = MasriNLPPipeline.from_config(device="auto", lazy_load_model=True)
    classifier = SentimentClassifier(pipeline=pipeline)

    franco_res = classifier.predict("el mat3am da aklo 7elw awy wel khedma momtaza")
    assert franco_res.sentiment in CANONICAL_LABELS
    assert any("\u0600" <= ch <= "\u06FF" for ch in franco_res.processed_text)
    assert franco_res.is_simulation is False

    cs_res = classifier.predict("el app el gedeed saree3 gdn wel design bta3o gameel")
    assert cs_res.sentiment in CANONICAL_LABELS
    assert "app" in cs_res.processed_text
    assert "design" in cs_res.processed_text
    assert any("\u0600" <= ch <= "\u06FF" for ch in cs_res.processed_text)
