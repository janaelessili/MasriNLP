"""Unit and integration tests for MasriNLP Phase 06 Unified Engine and Reliability Improvements."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine import (
    ENGINE_SCHEMA_VERSION,
    TASK_INTENT,
    TASK_LANGUAGE_DETECTION,
    TASK_NORMALIZATION,
    TASK_SENTIMENT,
    TASK_TRANSLITERATION,
    MasriEngine,
    create_engine,
)
from src.intent import (
    ACTIONABILITY_STATUSES,
    INTENT_TO_ID,
    IntentClassifier,
    create_intent_classifier,
)
from src.language_detection import LanguageDetector, TokenCategory
from src.normalization import EgyptianArabicNormalizer
from src.pipeline import MasriNLPPipeline
from src.sentiment import create_sentiment_classifier

REQUIRED_UNIFIED_KEYS = {
    "request_id",
    "schema_version",
    "pipeline_profile",
    "original_text",
    "detected_language",
    "language_spans",
    "raw_transliteration",
    "code_switching_output",
    "normalized_text",
    "protected_tokens",
    "sentiment",
    "intent",
    "scenario",
    "top_intents",
    "prediction_status",
    "warnings",
    "models_used",
    "devices_used",
    "fallback_events",
    "timing_breakdown_ms",
    "total_processing_time_ms",
    "is_simulation",
    "task_statuses",
}


@pytest.fixture(scope="module")
def shared_cpu_engine() -> MasriEngine:
    eng = create_engine(pipeline_profile="improved", device="cpu", max_concurrent_requests=2)
    yield eng
    eng.unload()


def test_improved_detection_digraphs_plurals_structured_and_nfd_offsets() -> None:
    legacy_det = MasriNLPPipeline.from_profile("legacy", device="cpu", lazy_load_model=True).detector
    improved_det = MasriNLPPipeline.from_profile("improved", device="cpu", lazy_load_model=True).detector

    # Legacy incorrectly flagged Friday as FRANCO; improved resolves genuine English & plurals
    assert legacy_det.detect("Friday").token_spans[0].category == TokenCategory.FRANCO
    en_res = improved_det.detect("Coffee delay tonight on Friday results lights alarms meetings.")
    cats = {s.text: s.category for s in en_res.token_spans if s.category != TokenCategory.PUNCTUATION}
    for word in ("Coffee", "delay", "tonight", "on", "Friday", "results", "lights", "alarms", "meetings"):
        assert cats[word] == TokenCategory.ENGLISH

    # Ambiguous standalone token remains AMBIGUOUS with uncertainty flag
    amb = improved_det.detect("tab")
    assert amb.token_spans[0].category == TokenCategory.AMBIGUOUS
    assert amb.token_spans[0].is_uncertain is True

    # Exact original character offsets hold even under NFD combining marks
    nfd_samples = [
        "Cafe\u0301 review: el service momtaza @nada!",
        "Re\u0301sume\u0301 el project fel email please",
        "ا\u0654نا مبسوط جداً بـ update الـ UI",
    ]
    for raw in nfd_samples:
        d = improved_det.detect(raw)
        for sp in d.token_spans:
            assert raw[sp.start:sp.end] == sp.text
    assert improved_det.detect("أحلى صباح").dialect_assessment == "arabic_script_only_dialect_unverified"
    assert "unverified" in improved_det.detect("ا\u0654نا مبسوط جداً بـ update الـ UI").dialect_assessment

    # Structured token preservation
    st = improved_det.detect("Mail admin@masrinlp.org or visit https://portal.masrinlp.edu/docs?v=2 @karim #NLP 14")
    st_map = {s.text: s.category for s in st.token_spans}
    assert st_map["admin@masrinlp.org"] == TokenCategory.EMAIL
    assert st_map["https://portal.masrinlp.edu/docs?v=2"] == TokenCategory.URL
    assert st_map["@karim"] == TokenCategory.MENTION
    assert st_map["#NLP"] == TokenCategory.HASHTAG
    assert st_map["14"] == TokenCategory.NUMBER


def test_task_specific_lazy_loading_and_skipped_markers() -> None:
    eng = create_engine(pipeline_profile="improved", device="cpu")
    try:
        # 1. Language detection only loads ZERO neural weights
        r_det = eng.analyze("el alarm bokra el sa3a 7", tasks=[TASK_LANGUAGE_DETECTION])
        d_det = r_det.to_dict()
        assert REQUIRED_UNIFIED_KEYS.issubset(d_det.keys())
        assert d_det["schema_version"] == ENGINE_SCHEMA_VERSION
        assert d_det["sentiment"]["status"] == "skipped"
        assert d_det["intent"]["status"] == "skipped"
        assert d_det["scenario"] == "skipped"
        assert d_det["prediction_status"]["status"] == "skipped"
        assert d_det["task_statuses"][TASK_TRANSLITERATION] == "skipped"
        loaded = eng.registry.loaded_components()
        assert loaded["byt5_loaded"] is False
        assert loaded["sentiment_loaded"] is False
        assert loaded["intent_loaded"] is False

        # 2. Normalization only still loads ZERO neural weights
        r_norm = eng.analyze("انا عايزه تساعدنى", tasks=[TASK_NORMALIZATION])
        assert r_norm.normalized_text == "أنا عايزة تساعدني"
        loaded = eng.registry.loaded_components()
        assert loaded["byt5_loaded"] is False
        assert loaded["sentiment_loaded"] is False
        assert loaded["intent_loaded"] is False

        # 3. Sentiment on pure Arabic leaves ByT5 & Intent unloaded
        r_sent = eng.analyze("المطعم ده أكله تحفة جدا", tasks=[TASK_SENTIMENT])
        assert r_sent.sentiment["status"] == "completed"
        assert r_sent.intent["status"] == "skipped"
        loaded = eng.registry.loaded_components()
        assert loaded["byt5_loaded"] is False
        assert loaded["sentiment_loaded"] is True
        assert loaded["intent_loaded"] is False
        assert r_sent.models_used["transliteration"] is None
    finally:
        eng.unload()


def test_single_pass_no_duplicate_byt5_singleton_reuse_and_preprocessing(shared_cpu_engine: MasriEngine) -> None:
    # Ensure improved pipeline & classifiers run single shared pass on mixed Franco-English text
    pipe = shared_cpu_engine.registry.get_pipeline("improved")
    before_req = pipe.total_requests
    before_byt5 = pipe.byt5_invocation_count

    detect_calls = 0
    orig_detect = pipe.detector.detect

    def _spy_detect(txt: str):
        nonlocal detect_calls
        detect_calls += 1
        return orig_detect(txt)

    process_calls = 0
    orig_process = pipe.process

    def _spy_process(*args, **kwargs):
        nonlocal process_calls
        process_calls += 1
        return orig_process(*args, **kwargs)

    with patch.object(pipe.detector, "detect", side_effect=_spy_detect), patch.object(pipe, "process", side_effect=_spy_process):
        res = shared_cpu_engine.analyze("el alarm lel meeting bokra el sa3a 8")

    assert detect_calls == 1
    assert process_calls == 1
    assert pipe.total_requests == before_req + 1
    assert pipe.byt5_invocation_count == before_byt5 + 1

    # Display normalization retains proclitic 'الـ', while downstream AraBERT preprocessing strips tatweel cleanly
    assert "alarm" in res.normalized_text
    assert "meeting" in res.normalized_text
    assert "الـ" in res.normalized_text or "للـ" in res.normalized_text
    assert "ـ" not in res.sentiment["processed_text"]
    assert "ـ" not in res.intent["processed_text"]

    # JSON serialization roundtrip + model-derived score verification
    as_json = json.dumps(res.to_dict(), ensure_ascii=False)
    parsed = json.loads(as_json)
    assert parsed["is_simulation"] is False
    assert parsed["sentiment"]["score_type"] == "softmax_probability"
    assert parsed["intent"]["score_type"] == "softmax_probability"
    assert len(parsed["top_intents"]) == 3

    # Repeated requests reuse singletons (load_counts == 1) and pure Arabic skips ByT5
    before_byt5_2 = pipe.byt5_invocation_count
    res_ar = shared_cpu_engine.analyze("صحيني الساعة سبعة الصبح بكرة")
    assert pipe.byt5_invocation_count == before_byt5_2
    assert res_ar.models_used["transliteration"] is None
    counts = shared_cpu_engine.registry.loaded_components()["load_counts"]
    assert counts["pipeline_improved"] == 1
    assert counts["sentiment"] == 1
    assert counts["intent"] == 1


def test_code_switching_proclitics_and_real_scope_statuses(shared_cpu_engine: MasriEngine) -> None:
    # Proclitic connector & password protection
    r_pw = shared_cpu_engine.analyze("ana 3ayza a8ayar el password", tasks=[TASK_TRANSLITERATION, TASK_INTENT])
    assert "password" in r_pw.normalized_text
    assert r_pw.prediction_status["scope_status"] == "possible_out_of_scope"
    assert len(r_pw.top_intents) == 3

    # Negated non-action statement flagged outside MASSIVE IDs cleanly without fabricating sentiment
    r_neg = shared_cpu_engine.analyze(
        "الجو وحش النهاردة بس أنا مش بسأل على توقعات الطقس دلوقتي",
        tasks=[TASK_SENTIMENT, TASK_INTENT],
    )
    assert r_neg.sentiment["sentiment"] in {"POSITIVE", "NEGATIVE", "MIXED", "OBJECTIVE"}
    assert sum(r_neg.sentiment["class_scores"].values()) == pytest.approx(1.0, abs=1e-3)
    assert r_neg.prediction_status["scope_status"] == "non_actionable_candidate"
    assert r_neg.prediction_status["is_actionable_candidate"] is False

    # Multi-intent statement preserves top-3 candidates cleanly
    r_multi = shared_cpu_engine.analyze("صحيني الساعة سبعة الصبح وطفي النور بتاع الصالة", tasks=[TASK_INTENT])
    assert r_multi.prediction_status["scope_status"] == "possible_multi_intent"
    assert len(r_multi.top_intents) == 3

    # Ambiguous standalone token
    r_amb = shared_cpu_engine.analyze("بكرة", tasks=[TASK_INTENT])
    assert r_amb.prediction_status["scope_status"] == "ambiguous"
    assert all(st not in INTENT_TO_ID for st in ACTIONABILITY_STATUSES)


def test_input_validation_explicit_fallbacks_and_partial_failure() -> None:
    eng = create_engine(pipeline_profile="improved", device="cpu")
    try:
        with pytest.raises(TypeError):
            eng.analyze(12345)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            eng.analyze("   ")
        with pytest.raises(ValueError):
            eng.analyze("x" * 2005)
        with pytest.raises(ValueError):
            eng.analyze("hello", tasks=["non_existent_task"])

        # Partial failure reports error explicitly rather than silently substituting classical classifier
        with patch.object(eng.registry, "get_intent", side_effect=RuntimeError("simulated intent failure")):
            r_partial = eng.analyze("الجو لطيف النهاردة", allow_partial_failure=True)
            assert r_partial.sentiment["status"] == "completed"
            assert r_partial.intent["status"] == "failed"
            assert "simulated intent failure" in r_partial.intent["error"]
            assert any("Intent task failed explicitly" in w for w in r_partial.warnings)
    finally:
        eng.unload()

    # Auto device fallback when CUDA is unavailable must appear in fallback_events; explicit CUDA raises
    with patch("src.engine.resource_manager.torch.cuda.is_available", return_value=False):
        eng_auto = create_engine(pipeline_profile="improved", device="auto")
        try:
            res_fb = eng_auto.analyze("المطعم حلو أوي", tasks=[TASK_SENTIMENT])
            assert res_fb.devices_used["sentiment"] == "cpu"
            assert any(
                e["component"] == "sentiment" and e["from"] == "cuda" and e["to"] == "cpu"
                for e in res_fb.fallback_events
            )
        finally:
            eng_auto.unload()

        eng_strict_cuda = create_engine(pipeline_profile="improved", device="cuda")
        try:
            with pytest.raises(RuntimeError, match="CUDA requested"):
                eng_strict_cuda.analyze("المطعم حلو", tasks=[TASK_SENTIMENT], allow_partial_failure=False)
        finally:
            eng_strict_cuda.unload()


def test_concurrency_bounded_requests_and_legacy_compatibility(shared_cpu_engine: MasriEngine) -> None:
    inputs = [
        "الجو جميل النهاردة",
        "صحيني الساعة سبعة الصبح",
        "التوصيل بطيء أوي",
        "el alarm bokra el sa3a 8",
        "ابعت الإيميل للتيم دلوقتي",
        "etfa el lights fel bedroom",
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(lambda s: shared_cpu_engine.analyze(s), inputs))

    assert len(outputs) == len(inputs)
    assert len({r.request_id for r in outputs}) == len(inputs)
    assert all(not r.is_simulation for r in outputs)
    status = shared_cpu_engine.get_status()
    assert status["resources"]["peak_active_requests"] <= 2

    # Legacy Phase 03/04A/05 standalone interfaces remain intact and distinct from improved v2 profile
    p_leg = MasriNLPPipeline.from_profile("legacy", device="cpu", lazy_load_model=True)
    p_imp = MasriNLPPipeline.from_profile("improved", device="cpu", lazy_load_model=True)
    assert p_leg.detector.detect("Friday").detected_language == "franco"
    assert p_imp.detector.detect("Friday").detected_language == "english"

    s_clf = create_sentiment_classifier(backend="classical", device="cpu")
    assert set(s_clf.predict("حلو جدا").to_dict().keys()) == {
        "original_text", "processed_text", "sentiment", "model_name",
        "class_scores", "score_type", "warnings", "processing_time_ms", "is_simulation",
    }
    i_clf = create_intent_classifier(backend="classical", device="cpu")
    i_res = i_clf.predict("صحيني الساعة 7")
    assert len(i_res.to_dict().keys()) == 14
    assert i_res.to_extended_dict()["scope_status"] in ACTIONABILITY_STATUSES


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_real_cuda_engine_parity_and_vram(shared_cpu_engine: MasriEngine) -> None:
    eng_cuda = create_engine(pipeline_profile="improved", device="cuda")
    try:
        probes = [
            "el alarm lel meeting bokra el sa3a 8",
            "الجو لطيف النهاردة والشمس طالعة",
            "المطعم ده وحش ومقرف",
        ]
        for txt in probes:
            r_cpu = shared_cpu_engine.analyze(txt)
            r_cuda = eng_cuda.analyze(txt)
            assert r_cuda.devices_used["sentiment"] == "cuda"
            assert r_cuda.devices_used["intent"] == "cuda"
            if r_cuda.models_used["transliteration"] is not None:
                assert r_cuda.devices_used["transliteration"] == "cuda"
            assert r_cuda.normalized_text == r_cpu.normalized_text
            assert r_cuda.sentiment["sentiment"] == r_cpu.sentiment["sentiment"]
            assert r_cuda.intent["intent"] == r_cpu.intent["intent"]
    finally:
        eng_cuda.unload()
