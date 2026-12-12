"""Unit and integration tests for Phase 05 Egyptian Arabic, Franco, and CS intent classification."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import pandas as pd
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.intent import (
    DEFAULT_CLASSICAL_INTENT_DIR,
    DEFAULT_TRANSFORMER_INTENT_DIR,
    INTENT_METADATA,
    INTENT_TO_ID,
    MASSIVE_INTENTS,
    MASSIVE_SCENARIOS,
    PREDICTION_STATUSES,
    PREDICTION_STATUS_AMBIGUOUS,
    PREDICTION_STATUS_LOW_CONFIDENCE,
    PREDICTION_STATUS_UNSUPPORTED,
    IntentClassifier,
    IntentResult,
    TransformerIntentClassifier,
    create_intent_classifier,
    make_intent_dedup_keys,
    normalize_for_intent_arabert,
    normalize_for_intent_classical,
    resolve_auto_intent_policy,
)
from src.intent.transformer_trainer import (
    IntentTrainingConfig,
    run_intent_training_experiment,
)
from src.language_detection import LanguageDetector
from src.pipeline import MasriNLPPipeline

EXPECTED_RESULT_KEYS = {
    "original_text",
    "processed_text",
    "intent",
    "intent_arabic",
    "intent_english",
    "scenario",
    "top_intents",
    "class_scores",
    "score_type",
    "model_name",
    "prediction_status",
    "warnings",
    "processing_time_ms",
    "is_simulation",
}


class _NoProcessPipelineSpy:
    """Confirms Arabic-only and English-only intent inputs never invoke Franco ByT5 transliteration."""

    def __init__(self) -> None:
        self.detector = LanguageDetector()
        self.process_called = False

    def process(self, text: str, include_raw_transliteration: bool = False):  # noqa: ARG002
        self.process_called = True
        raise AssertionError("ByT5 pipeline must not be invoked when no FRANCO tokens exist.")


def test_taxonomy_bilingual_labels_and_preprocessing() -> None:
    assert len(MASSIVE_INTENTS) == 60
    assert len(MASSIVE_SCENARIOS) == 18
    assert len(INTENT_METADATA) == 60
    assert INTENT_TO_ID["alarm_set"] == 48
    assert INTENT_TO_ID["weather_query"] == 13
    assert all(st not in INTENT_TO_ID for st in PREDICTION_STATUSES)

    for intent_name, spec in INTENT_METADATA.items():
        assert spec.intent == intent_name
        assert spec.intent_english.strip()
        assert spec.intent_arabic.strip()
        assert spec.scenario in MASSIVE_SCENARIOS

    s = "بلاش تضبط المنبه الساعة ٧:٠٠ الصبح!! #تنبيه https://masr.eg ❤️"
    arabert_out = normalize_for_intent_arabert(s)
    cls_out = normalize_for_intent_classical("Abcdef https://masr.eg ٧")
    assert "7" in arabert_out  # Hindi digits mapped to ASCII
    assert "بلاش" in arabert_out  # Negation preserved
    assert "[رابط]" in arabert_out
    assert "\ufe0f" not in arabert_out
    assert "abcdef https://masr.eg 7" == cls_out


def test_dataset_schema_and_zero_train_val_leakage() -> None:
    splits_dir = PROJECT_ROOT / "data" / "splits" / "intent"
    manifest = json.loads((splits_dir / "split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["test_split_locked"] is True
    assert manifest["test_rows_inspected"] is False

    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "validation.csv")
    assert len(train_df) == 11165
    assert len(val_df) == 2033
    assert train_df["intent"].nunique() == 60
    assert set(train_df["exact_norm_key"]).isdisjoint(set(val_df["exact_norm_key"]))
    assert set(train_df["intent_norm_key"]).isdisjoint(set(val_df["intent_norm_key"]))
    assert set(train_df["id"]).isdisjoint(set(val_df["id"]))

    # Verify normalized keys match preprocessing function behavior
    sample = "صحيني تسعة الصباح!"
    assert make_intent_dedup_keys(sample)["intent_norm_key"] == "صحيني تسعه الصباح"


def test_saved_intent_artifacts_and_provenance() -> None:
    assert (DEFAULT_CLASSICAL_INTENT_DIR / "pipeline.joblib").is_file()
    assert (DEFAULT_CLASSICAL_INTENT_DIR / "metrics.json").is_file()

    assert DEFAULT_TRANSFORMER_INTENT_DIR.is_dir()
    for fname in (
        "config.json",
        "model.safetensors",
        "label_mapping.json",
        "preprocessing_config.json",
        "provenance.json",
        "training_manifest.json",
        "validation_metrics.json",
        "tokenizer_config.json",
        "vocab.txt",
    ):
        assert (DEFAULT_TRANSFORMER_INTENT_DIR / fname).is_file(), f"Missing {fname}"

    prov = json.loads((DEFAULT_TRANSFORMER_INTENT_DIR / "provenance.json").read_text(encoding="utf-8"))
    assert prov["initialized_from_sentiment_head"] is False
    val_m = json.loads((DEFAULT_TRANSFORMER_INTENT_DIR / "validation_metrics.json").read_text(encoding="utf-8"))
    assert val_m["test_split_accessed"] is False
    assert val_m["num_samples"] == 2033
    assert val_m["accuracy"] > 0.70

    # Verify Linear SVM explicitly reports decision_function rather than fake probabilities
    svm_clf = IntentClassifier(
        model_dir=PROJECT_ROOT / "models" / "intent" / "linear_svm",
        backend="classical",
        device="cpu",
        pipeline=_NoProcessPipelineSpy(),  # type: ignore[arg-type]
    )
    assert svm_clf.score_type == "decision_function"
    svm_res = svm_clf.predict("صحيني الساعة سبعة الصبح بكرة")
    assert svm_res.score_type == "decision_function"


def test_transformer_cpu_inference_uncertainty_and_guards(tmp_path: Path) -> None:
    spy = _NoProcessPipelineSpy()
    clf = TransformerIntentClassifier(device="cpu", pipeline=spy)  # type: ignore[arg-type]

    res = clf.predict("صحيني الساعة سبعة الصبح بكرة")
    assert isinstance(res, IntentResult)
    assert spy.process_called is False
    assert res.intent == "alarm_set"
    assert res.scenario == "alarm"
    assert res.intent_english and res.intent_arabic

    d = res.to_dict()
    assert set(d.keys()) == EXPECTED_RESULT_KEYS
    assert d["score_type"] == "softmax_probability"
    assert d["is_simulation"] is False
    assert len(d["top_intents"]) == 3
    assert len(d["class_scores"]) == 60
    assert abs(sum(d["class_scores"].values()) - 1.0) < 1e-3

    # Unsupported English-only & structured inputs
    eng = clf.predict("What is the weather forecast tomorrow?")
    assert eng.prediction_status == PREDICTION_STATUS_UNSUPPORTED
    assert any("English-only" in w for w in eng.warnings)

    struct = clf.predict("12345 https://masr.eg")
    assert struct.prediction_status == PREDICTION_STATUS_UNSUPPORTED

    # Strict threshold low_confidence trigger
    strict_clf = TransformerIntentClassifier(
        device="cpu",
        confidence_threshold=0.9999,
        pipeline=spy,  # type: ignore[arg-type]
    )
    amb_or_low = strict_clf.predict("المنبه")
    assert amb_or_low.prediction_status in {PREDICTION_STATUS_LOW_CONFIDENCE, PREDICTION_STATUS_AMBIGUOUS}
    assert any("softmax" in w.lower() or "margin" in w.lower() for w in amb_or_low.warnings)

    # Validation & path guards
    with pytest.raises(ValueError):
        clf.predict("   ")
    with pytest.raises(TypeError):
        clf.predict(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TransformerIntentClassifier(model_dir=tmp_path, device="cpu", allow_untrusted_model_dir=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_parity_franco_code_switching_and_vram_fallback() -> None:
    pipe_cpu = MasriNLPPipeline.from_config(device="cpu", lazy_load_model=True)
    pipe_cuda = MasriNLPPipeline.from_config(device="cuda", lazy_load_model=True)

    cpu_clf = IntentClassifier(backend="transformer", device="cpu", pipeline=pipe_cpu)
    cuda_clf = IntentClassifier(backend="transformer", device="cuda", pipeline=pipe_cuda)

    probes = [
        ("صحيني الساعة سبعة الصبح بكرة", "alarm_set"),
        ("sa7eeny el sa3a 7 el sob7 bokra darory", "alarm_set"),
        ("el gaw 3amel eh bokra fy cairo?", "weather_query"),
        ("ابعت email ل سارة قولها ال report جاهز", "email_sendemail"),
    ]
    for txt, expected_intent in probes:
        r_cpu = cpu_clf.predict(txt)
        r_cuda = cuda_clf.predict(txt)
        assert r_cpu.intent == r_cuda.intent == expected_intent
        assert r_cuda.is_simulation is False

    # Explicit CPU fallback reporting when VRAM headroom threshold exceeds free memory
    vram_guard = TransformerIntentClassifier(device="auto", min_cuda_free_mib=999_999.0, pipeline=pipe_cpu)
    assert vram_guard.device_str == "cpu"
    res = vram_guard.predict("الجو عامل إيه النهاردة؟")
    assert any("CPU fallback" in w for w in res.warnings)


def test_backend_selection_and_explicit_fallback() -> None:
    choice, reason = resolve_auto_intent_policy()
    assert choice == "transformer"
    assert "Macro F1" in reason

    c_auto = create_intent_classifier(backend="auto", device="cpu")
    assert c_auto.active_backend == "transformer"

    missing_dir = PROJECT_ROOT / "models" / "intent" / "nonexistent_intent_model"
    with pytest.raises(FileNotFoundError):
        IntentClassifier(model_dir=missing_dir, backend="transformer", device="cpu")

    with patch(
        "src.intent.intent_classifier.resolve_auto_intent_policy",
        return_value=("transformer", "Forced policy test"),
    ):
        c_fb = IntentClassifier(model_dir=missing_dir, backend="auto", device="cpu")
    assert c_fb.active_backend == "classical"
    res = c_fb.predict("صحيني بكرة الصبح")
    assert any("explicitly falling back to classical classifier" in w for w in res.warnings)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_atomic_checkpoint_pause_and_resume_recovery(tmp_path: Path) -> None:
    train_df = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "intent" / "train.csv").head(16)
    val_df = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "intent" / "validation.csv").head(8)
    t_csv = tmp_path / "train_tiny.csv"
    v_csv = tmp_path / "val_tiny.csv"
    train_df.to_csv(t_csv, index=False, encoding="utf-8")
    val_df.to_csv(v_csv, index=False, encoding="utf-8")

    exp_name = "_pytest_recovery_tmp"
    ckpt_root = PROJECT_ROOT / "checkpoints" / "intent"
    exp_dir = ckpt_root / exp_name
    cfg = IntentTrainingConfig(
        experiment_name=exp_name,
        weighted_loss_mode="none",
        max_epochs=1,
        max_length=64,
        micro_batch_size=4,
        gradient_accumulation_steps=1,
        effective_batch_size=4,
    )
    try:
        paused = run_intent_training_experiment(
            cfg,
            train_csv=t_csv,
            val_csv=v_csv,
            checkpoints_root=ckpt_root,
            resume=False,
            max_optimizer_steps_stop=2,
            checkpoint_every_steps=0,
        )
        assert paused["status"] == "interrupted_paused"
        assert paused["final_global_step"] == 2
        assert (exp_dir / "latest" / "checkpoint_meta.json").is_file()
        assert (exp_dir / "latest" / "training_state.pt").is_file()

        resumed = run_intent_training_experiment(
            cfg,
            train_csv=t_csv,
            val_csv=v_csv,
            checkpoints_root=ckpt_root,
            resume=True,
            checkpoint_every_steps=0,
        )
        assert resumed["status"] == "completed"
        assert resumed["resumed_from_checkpoint"] is True
        assert resumed["resume_start_step"] == 2
        assert resumed["final_global_step"] == 4

        # Dataset hash mismatch guard on stale checkpoint resume
        val_df.iloc[:4].to_csv(v_csv, index=False, encoding="utf-8")
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            run_intent_training_experiment(
                cfg,
                train_csv=t_csv,
                val_csv=v_csv,
                checkpoints_root=ckpt_root,
                resume=True,
            )
    finally:
        if exp_dir.exists():
            shutil.rmtree(exp_dir, ignore_errors=True)
