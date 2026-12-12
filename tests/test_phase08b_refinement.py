"""Regression and reliability tests for MasriNLP Phase 08B refinements."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import BackendSettings
from backend.app.main import create_app
from src.engine import TASK_INTENT, TASK_SENTIMENT, MasriEngine, create_engine
from src.language_detection import LanguageDetector, TokenCategory
from src.sentiment.sentiment_classifier import (
    SentimentResult,
    assess_sentiment_uncertainty,
    create_sentiment_classifier,
)


def test_sentiment_uncertainty_logic_preserves_labels_and_svm_boundary() -> None:
    # 1. Observed hairline product contrast vector (AraBERT exp_b on 'الموبايل حلو بس البطارية ضعيفة')
    status, top1, margin, entropy, reason = assess_sentiment_uncertainty(
        {"POSITIVE": 0.215739, "NEGATIVE": 0.263451, "MIXED": 0.249859, "OBJECTIVE": 0.270951},
        "softmax_probability",
    )
    assert status == "uncertain"
    assert abs(top1 - 0.270951) < 1e-6
    assert abs(margin - 0.0075) < 1e-4
    assert entropy is not None and entropy > 0.95
    assert reason is not None

    # 2. High-confidence score passes cleanly
    st_ok, top_ok, m_ok, ent_ok, r_ok = assess_sentiment_uncertainty(
        {"POSITIVE": 0.864803, "NEGATIVE": 0.024943, "MIXED": 0.024322, "OBJECTIVE": 0.085932},
        "softmax_probability",
    )
    assert st_ok == "confident"
    assert top_ok > 0.86
    assert m_ok > 0.77
    assert ent_ok is not None and ent_ok < 0.50
    assert r_ok is None

    # 3. Linear SVM decision_function never invents entropy/probabilities
    st_svm, _, m_svm, ent_svm, _ = assess_sentiment_uncertainty(
        {"MIXED": -0.354356, "NEGATIVE": -0.726165, "OBJECTIVE": -0.01828, "POSITIVE": -0.812437},
        "decision_function",
    )
    assert ent_svm is None
    assert abs(m_svm - 0.336076) < 1e-4
    assert st_svm == "confident"

    st_svm_unc, _, _, ent_svm_unc, r_svm = assess_sentiment_uncertainty(
        {"MIXED": 0.12, "NEGATIVE": 0.05, "OBJECTIVE": -0.4, "POSITIVE": -0.7},
        "decision_function",
    )
    assert ent_svm_unc is None
    assert st_svm_unc == "uncertain"
    assert r_svm is not None


def test_detector_eer_guard_fixes_modeer_without_breaking_english() -> None:
    det = LanguageDetector(PROJECT_ROOT / "configs" / "language_detection_v2.json")
    res_fr = det.detect("ba3at el file lel modeer")
    tok_cats = {s.text: s.category for s in res_fr.token_spans}
    assert tok_cats["file"] == TokenCategory.ENGLISH
    assert tok_cats["modeer"] == TokenCategory.FRANCO

    res_kebeer = det.detect("el mashroo3 kebeer awy")
    assert {s.text: s.category for s in res_kebeer.token_spans}["kebeer"] == TokenCategory.FRANCO

    # Genuine English -eer nouns (from lexicon) and standard -er nouns stay ENGLISH
    res_eng = det.detect("The manager sent an engineer tomorrow.")
    eng_cats = {s.text: s.category for s in res_eng.token_spans if s.category != TokenCategory.PUNCTUATION}
    assert eng_cats["manager"] == TokenCategory.ENGLISH


def test_engine_and_api_raw_translit_opt_in_and_sentiment_reliability(tmp_path: Path) -> None:
    eng = create_engine(pipeline_profile="improved", device="cpu")
    try:
        # Multi-segment code-switched prompt skips redundant 2nd ByT5 pass by default
        r_fast = eng.analyze("ana 3andy meeting bokra")
        assert r_fast.normalized_text == "أنا عندي meeting بكرة"
        assert r_fast.raw_transliteration == ""

        # Opt-in diagnostic flag produces raw whole-sentence ByT5 output cleanly
        r_diag = eng.analyze("ana 3andy meeting bokra", include_raw_transliteration=True)
        assert len(r_diag.raw_transliteration) > 0
        assert r_diag.normalized_text == "أنا عندي meeting بكرة"

        # Mixed product review preserves raw OBJECTIVE class while surfacing uncertainty status
        r_mixed = eng.analyze("الموبايل حلو بس البطارية ضعيفة", tasks=[TASK_SENTIMENT, TASK_INTENT])
        assert r_mixed.sentiment["sentiment"] == "OBJECTIVE"
        assert r_mixed.sentiment["prediction_status"] == "uncertain"
        assert float(r_mixed.sentiment["score_margin"]) < 0.05
        assert any("uncertainty" in w.lower() for w in r_mixed.warnings)
    finally:
        eng.unload()

    # Classical & Transformer SentimentResult.to_dict() keeps exact 9 legacy keys cleanly
    clf_c = create_sentiment_classifier(backend="classical", device="cpu")
    res_c = clf_c.predict("الموبايل حلو بس البطارية ضعيفة")
    assert len(res_c.to_dict().keys()) == 9
    ext_c = res_c.to_extended_dict()
    assert ext_c["prediction_status"] == "uncertain"

    # FastAPI backend accepts optional include_raw_transliteration boolean cleanly
    cfg = BackendSettings(default_device="cpu", log_dir=tmp_path, log_file=tmp_path / "req.jsonl")
    with TestClient(create_app(settings=cfg)) as client:
        r_api = client.post(
            "/api/v1/analyze",
            json={"text": "zabat el alarm el sa3a 8", "device": "cpu", "include_raw_transliteration": False},
        )
        assert r_api.status_code == 200
        body = r_api.json()
        assert body["raw_transliteration"] == ""
        assert body["sentiment"]["prediction_status"] in {"confident", "uncertain"}
        assert "score_margin" in body["sentiment"]
