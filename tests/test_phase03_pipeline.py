"""Unit and integration tests for MasriNLP Phase 03 language processing modules."""

from __future__ import annotations

from typing import List
from unittest.mock import MagicMock

import pytest
import torch

from src.code_switching import CodeSwitchingHandler
from src.language_detection import LanguageDetector, TokenCategory
from src.normalization import EgyptianArabicNormalizer
from src.pipeline import MasriNLPPipeline
from src.transliteration import TransliterationResult


# =====================================================================
# 1. Language & Script Detection Unit Tests
# =====================================================================


def test_detector_franco_words_and_arabizi_digits() -> None:
    detector = LanguageDetector()
    res = detector.detect("ana mesh keda momken 3ayza")
    cats = [s.category for s in res.token_spans]
    assert cats == [TokenCategory.FRANCO] * 5
    assert res.detected_language == "franco"
    assert res.detected_scripts == ("latin",)
    for span in res.token_spans:
        assert res.text[span.start : span.end] == span.text


def test_detector_structured_tokens_and_offsets() -> None:
    detector = LanguageDetector()
    text = "mail s.ali@mnu.edu.eg or https://masr.eg/app. @omar_1 #مصر 250.50 😊"
    res = detector.detect(text)
    by_text = {s.text: s for s in res.token_spans}
    assert by_text["s.ali@mnu.edu.eg"].category == TokenCategory.EMAIL
    assert by_text["https://masr.eg/app"].category == TokenCategory.URL
    assert by_text["@omar_1"].category == TokenCategory.MENTION
    assert by_text["#مصر"].category == TokenCategory.HASHTAG
    assert by_text["250.50"].category == TokenCategory.NUMBER
    assert by_text["😊"].category == TokenCategory.EMOJI
    for span in res.token_spans:
        assert res.text[span.start : span.end] == span.text


def test_detector_ambiguous_token_uncertainty_without_fake_probs() -> None:
    detector = LanguageDetector()
    standalone = detector.detect("may")
    assert standalone.detected_language == "ambiguous"
    assert standalone.token_spans[0].category == TokenCategory.AMBIGUOUS
    assert standalone.token_spans[0].is_uncertain is True
    assert set(standalone.token_spans[0].possible_categories) == {"ENGLISH", "FRANCO"}
    assert standalone.warnings

    # Contextual English resolution vs Franco mixed uncertainty
    eng = detector.detect("They may deploy the system.")
    assert eng.detected_language == "english"
    assert eng.token_spans[1].category == TokenCategory.ENGLISH

    mixed = detector.detect("ana 3ayza may")
    assert mixed.token_spans[-1].category == TokenCategory.AMBIGUOUS
    assert mixed.token_spans[-1].is_uncertain is True


def test_detector_distinguishes_arabic_script_from_dialect_proof() -> None:
    detector = LanguageDetector()
    msa_like = detector.detect("الطقس جميل اليوم")
    assert msa_like.detected_language == "arabic_script"
    assert msa_like.dialect_assessment == "arabic_script_only_dialect_unverified"
    assert any("cannot be reliably inferred" in w for w in msa_like.warnings)

    egy_markers = detector.detect("أنا مش فاهمة حاجة")
    assert egy_markers.detected_language == "arabic_script"
    assert egy_markers.dialect_assessment == "arabic_script_with_egyptian_lexical_markers"
    assert any("script alone does not prove dialect" in w for w in egy_markers.warnings)


def test_detector_zero_width_skip_and_unknown_tokens() -> None:
    detector = LanguageDetector()
    res = detector.detect("أنا\u200b عايزه qxzm xkcd404")
    texts = [s.text for s in res.token_spans]
    assert texts == ["أنا", "عايزه", "qxzm", "xkcd404"]
    assert res.token_spans[2].category == TokenCategory.UNKNOWN
    assert res.token_spans[3].category == TokenCategory.UNKNOWN
    for span in res.token_spans:
        assert res.text[span.start : span.end] == span.text


# =====================================================================
# 2. Normalization Unit Tests
# =====================================================================


def test_normalizer_conservative_display_and_false_positive_guards() -> None:
    norm = EgyptianArabicNormalizer()
    res = norm.normalize_display("انا   عايزه\u200b  تساعدنى   دلوقتى  فى  الجامعه")
    assert res.normalized_text == "أنا عايزة تساعدني دلوقتي في الجامعة"

    # Must NOT blindly replace every final ه -> ة or ى -> ي, and must preserve negation
    guarded = "كتابه على بيته معاه ده كده سلمى مستشفى مش مفيش معنديش"
    assert norm.normalize_display(guarded).normalized_text == guarded

    # Must strip decorative tatweel while keeping 'الـ <Latin>' and 'للـ <Latin>' connectors
    tatweel = norm.normalize_display("الاب مـــــش شغــــال بس الـ app تمام للـ user")
    assert tatweel.normalized_text == "الاب مش شغال بس الـ app تمام للـ user"


def test_normalizer_protected_ranges_preserve_english_and_proclitic_tatweel() -> None:
    norm = EgyptianArabicNormalizer()
    text = "ممكن تساعدني في الـ project?"
    p_start = text.index("project")
    q_start = text.index("?")
    res = norm.normalize_display(
        text,
        protected_ranges=[(p_start, p_start + len("project")), (q_start, q_start + 1)],
    )
    assert res.normalized_text == "ممكن تساعدني في الـ project?"


def test_normalizer_search_mode_is_separate_and_aggressive() -> None:
    norm = EgyptianArabicNormalizer()
    display = norm.normalize_display("أنا عايزه كتيييير!!!")
    assert "أنا" in display.normalized_text

    search = norm.normalize_search("أَنا عَايزَة كتيييير مـــــمكن الله!!!")
    assert search.normalized_text == "انا عايزه كتير ممكن الله"


def test_normalizer_franco_input_conservative() -> None:
    norm = EgyptianArabicNormalizer()
    assert norm.normalize_franco_input("anaaaa   3ayzaaa  anaaam").normalized_text == "ana 3ayza anam"
    assert norm.normalize_franco_input("keteeeer arooo7").normalized_text == "keteer aroo7"
    # Meaningful digits and valid Franco variants stay untouched
    assert norm.normalize_franco_input("33 msh mesh 7aga").normalized_text == "33 msh mesh 7aga"


# =====================================================================
# 3. Code-Switching Handler Unit Tests (Isolated)
# =====================================================================


def test_code_switching_span_planning_and_proclitic_peeling() -> None:
    detector = LanguageDetector()
    cs = CodeSwitchingHandler()
    text = "ana 3andy el meeting bokra"
    spans = detector.detect_tokens(text)

    captured_chunks: List[str] = []

    def fake_transliterate(chunks: List[str]) -> List[TransliterationResult]:
        captured_chunks.extend(chunks)
        mapping = {"ana 3andy": "انا عندى", "bokra": "بكره"}
        return [
            TransliterationResult(
                input_text=c,
                normalized_input=c,
                prediction=mapping[c],
                reached_eos=True,
                latency_ms=1.0,
                device="cpu",
                input_token_count=len(c),
                generated_token_count=len(mapping[c]),
            )
            for c in chunks
        ]

    out = cs.process(text, spans, fake_transliterate)
    assert out.model_invoked is True
    assert captured_chunks == ["ana 3andy", "bokra"]
    assert out.code_switching_output == "انا عندى الـ meeting بكره"


def test_code_switching_skips_model_for_proclitic_only_and_warns_on_long_chunk() -> None:
    detector = LanguageDetector()
    cs = CodeSwitchingHandler()

    # Pure Arabic + el + English -> proclitic rule handles 'el', model not invoked
    text = "ممكن تساعدني في el project?"
    out = cs.process(text, detector.detect_tokens(text), lambda _: [])
    assert out.model_invoked is False
    assert out.code_switching_output == "ممكن تساعدني في الـ project?"

    # Long Franco span chunking & non-EOS warning
    long_franco = " ".join(["momken"] * 45)
    spans = detector.detect_tokens(long_franco)

    def non_eos_translit(chunks: List[str]) -> List[TransliterationResult]:
        return [
            TransliterationResult(
                input_text=c,
                normalized_input=c,
                prediction="ممكن",
                reached_eos=False,
                latency_ms=1.0,
                device="cpu",
                input_token_count=len(c),
                generated_token_count=2,
            )
            for c in chunks
        ]

    long_out = cs.process(long_franco, spans, non_eos_translit)
    assert any("split into" in w for w in long_out.warnings)
    assert any("did not emit EOS" in w for w in long_out.warnings)


def test_pipeline_validation_and_mocked_skip_model_used_none() -> None:
    mock_translit = MagicMock()
    pipe = MasriNLPPipeline(transliterator=mock_translit)

    with pytest.raises(TypeError):
        pipe.process(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        pipe.process("   ")
    with pytest.raises(ValueError, match="max_input_chars"):
        pipe.process("a" * (pipe.max_input_chars + 1))

    res = pipe.process("Please cancel my meeting.")
    mock_translit.transliterate.assert_not_called()
    mock_translit.transliterate_batch.assert_not_called()
    assert res.model_used is None
    assert res.is_simulation is False
    assert res.normalized_text == "Please cancel my meeting."


# =====================================================================
# 4. Real Trained ByT5 Integration Tests
# =====================================================================


@pytest.fixture(scope="module")
def real_cpu_pipeline() -> MasriNLPPipeline:
    return MasriNLPPipeline.from_config(device="cpu")


def test_pipeline_reuses_single_transliterator_instance(real_cpu_pipeline: MasriNLPPipeline) -> None:
    t1 = real_cpu_pipeline.transliterator
    _ = real_cpu_pipeline.process("ana ba7eb masr")
    t2 = real_cpu_pipeline.transliterator
    assert t1 is t2


def test_pipeline_real_code_switching_and_structured_preservation(
    real_cpu_pipeline: MasriNLPPipeline,
) -> None:
    cases = [
        ("el app msh sha8al", "الـ app مش شغال", "byt5_short_expanded_v1"),
        ("3ayza a3ml cancel", "عايزة أعمل cancel", "byt5_short_expanded_v1"),
        ("ana 3andy meeting bokra", "أنا عندي meeting بكرة", "byt5_short_expanded_v1"),
        ("ممكن تساعدني في el project؟؟؟", "ممكن تساعدني في الـ project؟", None),
        ("Please cancel my meeting tomorrow.", "Please cancel my meeting tomorrow.", None),
    ]
    for inp, expected_norm, expected_model in cases:
        res = real_cpu_pipeline.process(inp)
        d = res.to_dict()
        assert d["is_simulation"] is False
        assert d["model_used"] == expected_model
        assert d["normalized_text"] == expected_norm
        assert d["processing_time_ms"] > 0.0

    # URL, email, number, emoji preservation with real ByT5
    mixed = "eb3at el file 3ala sara@mnu.edu.eg aw https://masr.eg/demo b 250.50 EGP 😊"
    mixed_res = real_cpu_pipeline.process(mixed)
    assert mixed_res.model_used == "byt5_short_expanded_v1"
    for must_keep in ("file", "sara@mnu.edu.eg", "https://masr.eg/demo", "250.50", "EGP", "😊"):
        assert must_keep in mixed_res.normalized_text


def test_pipeline_real_elongated_franco_and_ambiguous_warning(
    real_cpu_pipeline: MasriNLPPipeline,
) -> None:
    elong = real_cpu_pipeline.process("anaaaa 3ayzaaa arooo7")
    assert elong.model_used == "byt5_short_expanded_v1"
    assert "أنا" in elong.normalized_text
    assert "عايزة" in elong.normalized_text

    amb = real_cpu_pipeline.process("may")
    assert amb.model_used is None
    assert amb.detected_language == "ambiguous"
    assert any("may" in w for w in amb.warnings)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_pipeline_real_cuda_matches_cpu(real_cpu_pipeline: MasriNLPPipeline) -> None:
    cuda_pipe = MasriNLPPipeline.from_config(device="cuda")
    for text in ("el app msh sha8al", "3ayza a3ml cancel", "ana 3andy meeting bokra"):
        cpu_out = real_cpu_pipeline.process(text).normalized_text
        cuda_out = cuda_pipe.process(text).normalized_text
        assert cuda_out == cpu_out
