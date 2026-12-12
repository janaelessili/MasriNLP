"""Unit and integration tests for Phase 04B AraBERTv02-Twitter sentiment fine-tuning and inference."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.language_detection import LanguageDetector
from src.pipeline import MasriNLPPipeline
from src.sentiment.arabert_preprocessing import (
    ID2LABEL,
    LABEL2ID,
    normalize_for_arabert_twitter,
)
from src.sentiment.preprocessing import CANONICAL_LABELS
from src.sentiment.sentiment_classifier import (
    SentimentClassifier,
    SentimentResult,
    create_sentiment_classifier,
    resolve_auto_sentiment_policy,
)
from src.sentiment.transformer_classifier import (
    DEFAULT_TRANSFORMER_MODEL_DIR,
    REQUIRED_TRANSFORMER_FILES,
    TransformerSentimentClassifier,
)
from src.sentiment.transformer_trainer import compute_class_weights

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
    """Spy confirming Arabic-only and English-only inputs do not invoke Franco ByT5 transliteration."""

    def __init__(self) -> None:
        self.detector = LanguageDetector()
        self.process_called = False

    def process(self, text: str, include_raw_transliteration: bool = False):  # noqa: ARG002
        self.process_called = True
        raise AssertionError("ByT5 pipeline must not be invoked when no FRANCO tokens exist.")


def test_arabert_preprocessing_and_label_mapping() -> None:
    assert LABEL2ID == {"POSITIVE": 0, "NEGATIVE": 1, "MIXED": 2, "OBJECTIVE": 3}
    assert ID2LABEL == {0: "POSITIVE", 1: "NEGATIVE", 2: "MIXED", 3: "OBJECTIVE"}
    assert LABEL2ID["MIXED"] != LABEL2ID["OBJECTIVE"]

    sample = "الخدمة تحفةةة أوي ❤️👏 #مصر_الحلوة https://masr.eg @omar test@mnu.edu.eg 5جنيه الـ App"
    out = normalize_for_arabert_twitter(sample)
    assert "تحفةة" in out
    assert "أوي" in out  # Arabic hamza & orthography preserved
    assert "\ufe0f" not in out  # FE0F stripped so heart matches vocab.txt
    assert "❤ 👏" in out  # Emojis spaced individually
    assert "مصر الحلوة" in out
    assert "[رابط]" in out
    assert "[مستخدم]" in out
    assert "[بريد]" in out
    assert "5 جنيه" in out
    assert "App" in out  # Case preserved (do_lower_case=False)


def test_class_weighting_formulas_and_pretrained_vs_exported_separation() -> None:
    labels = ["POSITIVE"] * 10 + ["NEGATIVE"] * 20 + ["MIXED"] * 10 + ["OBJECTIVE"] * 60
    w_none, map_none = compute_class_weights(labels, "none")
    assert w_none is None
    assert all(v == 1.0 for v in map_none.values())

    w_sqrt, map_sqrt = compute_class_weights(labels, "sqrt_inverse_freq")
    assert w_sqrt is not None
    assert map_sqrt["POSITIVE"] > map_sqrt["NEGATIVE"] > map_sqrt["OBJECTIVE"]
    assert pytest.approx(sum(map_sqrt.values()) / 4.0, abs=1e-4) == 1.0

    # Base MLM weights remain cleanly separated from fine-tuned exported artifacts
    base_dir = PROJECT_ROOT / "models" / "pretrained" / "arabertv02_twitter"
    assert (base_dir / "PROVENANCE.json").is_file()
    assert (base_dir / "model.safetensors").is_file()

    assert DEFAULT_TRANSFORMER_MODEL_DIR.is_dir()
    for fname in REQUIRED_TRANSFORMER_FILES + (
        "label_mapping.json",
        "preprocessing_config.json",
        "provenance.json",
        "training_manifest.json",
        "validation_metrics.json",
    ):
        assert (DEFAULT_TRANSFORMER_MODEL_DIR / fname).is_file(), f"Missing exported file {fname}"

    cfg = json.loads((DEFAULT_TRANSFORMER_MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    assert cfg["id2label"] == {str(k): v for k, v in ID2LABEL.items()}
    val_metrics = json.loads((DEFAULT_TRANSFORMER_MODEL_DIR / "validation_metrics.json").read_text(encoding="utf-8"))
    assert val_metrics["test_split_accessed"] is False
    assert val_metrics["macro_f1"] > 0.43776


def test_transformer_classifier_cpu_schema_warnings_and_guards(tmp_path: Path) -> None:
    spy_pipeline = _NoProcessPipelineSpy()
    clf = TransformerSentimentClassifier(
        model_dir=DEFAULT_TRANSFORMER_MODEL_DIR,
        device="cpu",
        pipeline=spy_pipeline,  # type: ignore[arg-type]
    )

    res = clf.predict("المطعم ده أكله حلو أوي والخدمة ممتازة ❤️👏")
    assert isinstance(res, SentimentResult)
    assert spy_pipeline.process_called is False
    assert "❤ 👏" in res.processed_text
    assert res.sentiment == "POSITIVE"

    payload = res.to_dict()
    assert set(payload.keys()) == EXPECTED_RESULT_KEYS
    assert payload["is_simulation"] is False
    assert payload["score_type"] == "softmax_probability"
    assert set(payload["class_scores"].keys()) == set(CANONICAL_LABELS)
    assert abs(sum(payload["class_scores"].values()) - 1.0) < 1e-3

    # English-only warning
    eng = clf.predict("This mobile app crashes every two minutes")
    assert spy_pipeline.process_called is False
    assert any("English-only" in w for w in eng.warnings)

    # Ambiguous / structured-only warnings
    amb = clf.predict("may")
    assert any("may" in w or "ambiguous" in w for w in amb.warnings)
    struct = clf.predict("123456 https://example.com")
    assert any("structured_only" in w or "unknown" in w for w in struct.warnings)

    # Truncation warning check on low max_length
    short_clf = TransformerSentimentClassifier(
        model_dir=DEFAULT_TRANSFORMER_MODEL_DIR,
        device="cpu",
        max_length=10,
        pipeline=spy_pipeline,  # type: ignore[arg-type]
    )
    trunc = short_clf.predict("الخدمة ممتازة جدا والأستاذ شرحه بسيط ومفهوم وبيساعد الطلبة دايما في كل المحاضرات")
    assert any("truncated to max_length=10" in w for w in trunc.warnings)

    # Invalid inputs and security boundary
    with pytest.raises(ValueError):
        clf.predict("   ")
    with pytest.raises(TypeError):
        clf.predict(42)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TransformerSentimentClassifier(model_dir=tmp_path, device="cpu", allow_untrusted_model_dir=False)
    with pytest.raises(ValueError):
        TransformerSentimentClassifier(model_dir=DEFAULT_TRANSFORMER_MODEL_DIR, device="tpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_transformer_cuda_matches_cpu_and_explicit_vram_fallback() -> None:
    pipe_cpu = MasriNLPPipeline.from_config(device="cpu", lazy_load_model=True)
    pipe_cuda = MasriNLPPipeline.from_config(device="cuda", lazy_load_model=True)

    cpu_clf = TransformerSentimentClassifier(device="cpu", pipeline=pipe_cpu)
    cuda_clf = TransformerSentimentClassifier(device="cuda", pipeline=pipe_cuda)

    samples = [
        "المطعم ده أكله حلو أوي والخدمة ممتازة",
        "الخدمة بطيئة ومش كويسة خالص",
        "el app el gedeed saree3 gdn wel design bta3o gameel",
        "الـ camera بتاعة الموبايل حلوة أوي بس الـ battery life ضعيفة",
    ]
    for txt in samples:
        r_cpu = cpu_clf.predict(txt)
        r_cuda = cuda_clf.predict(txt)
        assert r_cpu.sentiment == r_cuda.sentiment
        assert r_cuda.score_type == "softmax_probability"
        assert r_cuda.is_simulation is False

    # Verify explicit CPU fallback warning when VRAM budget is below requirement
    vram_guard_clf = TransformerSentimentClassifier(
        device="auto",
        min_cuda_free_mib=999_999.0,
        pipeline=pipe_cpu,
    )
    assert vram_guard_clf.device_str == "cpu"
    res = vram_guard_clf.predict("الأستاذ شرحه بسيط ومفهوم جدا")
    assert any("CPU fallback" in w for w in res.warnings)


def test_unified_selector_policy_and_explicit_fallback(tmp_path: Path) -> None:
    backend_choice, reason = resolve_auto_sentiment_policy()
    assert backend_choice == "transformer"
    assert "Macro F1" in reason

    # Backward-compatible default stays classical
    c_default = SentimentClassifier(device="cpu")
    assert c_default.active_backend == "classical"
    assert c_default.score_type == "predict_proba"

    # Explicit factory auto / transformer
    c_auto = create_sentiment_classifier(backend="auto", device="cpu")
    assert c_auto.active_backend == "transformer"
    assert c_auto.score_type == "softmax_probability"

    # Explicit 'transformer' mode MUST NOT silently substitute classical on failure
    missing_dir = PROJECT_ROOT / "models" / "sentiment" / "nonexistent_arabert_model"
    with pytest.raises(FileNotFoundError):
        SentimentClassifier(model_dir=missing_dir, backend="transformer", device="cpu")

    # Explicit fallback reporting when 'auto' policy chose transformer, then loading fails
    with patch(
        "src.sentiment.sentiment_classifier.resolve_auto_sentiment_policy",
        return_value=("transformer", "Test forced policy -> transformer"),
    ):
        c_fallback = SentimentClassifier(
            model_dir=missing_dir,
            backend="auto",
            device="cpu",
        )
    assert c_fallback.active_backend == "classical"
    res = c_fallback.predict("الأستاذ شرحه بسيط ومفهوم جدا")
    assert any("explicitly falling back to classical classifier" in w for w in res.warnings)
