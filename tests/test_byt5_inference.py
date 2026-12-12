"""Unit and local integration tests for MasriNLP ByT5 transliteration inference."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from rapidfuzz.distance import Levenshtein

from src.transliteration import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MODEL_DIR,
    DEFAULT_PROMPT_PREFIX,
    REQUIRED_MODEL_FILES,
    ByT5Transliterator,
    TransliterationResult,
    normalize_franco_text,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results" / "byt5_short_expanded_v1"

SAMPLE_INPUTS = [
    "ana msh fahma 7aga",
    "ana 3ayza aroo7 el gam3a",
    "enta 3amel eh",
    "momken tsa3edny",
    "ana ba7eb masr",
    "el app msh sha8al",
    "3ayza a3ml cancel",
    "delwa2ty ana kwayesa",
    "el mawdo3 da gamed bgd",
    "ana mesh 3arfa a3mel eh",
]


def test_normalize_franco_text_collapses_whitespace_and_normalizes_nfc() -> None:
    assert normalize_franco_text("  ana   msh\t\nfahma   7aga  ") == "ana msh fahma 7aga"
    # Decomposed 'e' + combining acute accent -> NFC single code point
    decomposed = "e\u0301"
    assert normalize_franco_text(decomposed) == "\u00e9"


def test_normalize_franco_text_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        normalize_franco_text(123)  # type: ignore[arg-type]


def test_validate_model_dir_errors_on_missing_dir(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        ByT5Transliterator.validate_model_dir(missing)


def test_validate_model_dir_errors_on_incomplete_files(tmp_path: Path) -> None:
    model_dir = tmp_path / "partial_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing required files"):
        ByT5Transliterator.validate_model_dir(model_dir)


def test_constructor_validation_and_cuda_guard() -> None:
    with pytest.raises(ValueError, match="max_new_tokens"):
        ByT5Transliterator(max_new_tokens=0)
    with pytest.raises(ValueError, match="num_beams"):
        ByT5Transliterator(num_beams=0)
    with pytest.raises(ValueError, match="Unsupported device"):
        ByT5Transliterator(device="tpu")
    with patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(RuntimeError, match="CUDA device requested"):
            ByT5Transliterator(device="cuda")


def test_local_model_files_and_config_integrity() -> None:
    assert DEFAULT_MODEL_DIR.is_dir()
    for fname in REQUIRED_MODEL_FILES:
        assert (DEFAULT_MODEL_DIR / fname).is_file()

    cfg = json.loads((DEFAULT_MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_type"] == "t5"
    assert cfg["tokenizer_class"] == "ByT5Tokenizer"
    assert cfg["dtype"] == "float32"

    inf_cfg = json.loads(
        (PROJECT_ROOT / "configs" / "byt5_inference.json").read_text(encoding="utf-8")
    )
    assert inf_cfg["prompt_prefix"] == DEFAULT_PROMPT_PREFIX
    assert inf_cfg["max_new_tokens"] == DEFAULT_MAX_NEW_TOKENS
    assert inf_cfg["local_files_only"] is True


def test_exported_validation_metrics_match_predictions_csv() -> None:
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    assert summary["test_loaded"] is False

    refs: list[str] = []
    preds: list[str] = []
    eos_flags: list[bool] = []
    with (RESULTS_DIR / "selected_full_validation_predictions.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        for row in csv.DictReader(f):
            refs.append(normalize_franco_text(row["arabic"]))
            preds.append(normalize_franco_text(row["prediction"]))
            eos_flags.append(str(row["reached_eos"]).strip().lower() == "true")

    cer = sum(Levenshtein.distance(r, p) for r, p in zip(refs, preds)) / sum(
        len(r) for r in refs
    )
    wer = sum(
        Levenshtein.distance(r.split(), p.split()) for r, p in zip(refs, preds)
    ) / sum(len(r.split()) for r in refs)
    em = sum(r == p for r, p in zip(refs, preds)) / len(refs)
    eos_rate = sum(eos_flags) / len(eos_flags)

    selected = summary["selected"]
    assert len(refs) == selected["Samples"] == 1692
    assert cer == pytest.approx(selected["CER"], abs=1e-12)
    assert wer == pytest.approx(selected["WER"], abs=1e-12)
    assert em == pytest.approx(selected["Exact_Match"], abs=1e-12)
    assert eos_rate == pytest.approx(selected["EOS_rate"], abs=1e-12)


@pytest.fixture(scope="module")
def cpu_inferencer() -> ByT5Transliterator:
    return ByT5Transliterator.from_config(device="cpu")


def test_empty_input_validation(cpu_inferencer: ByT5Transliterator) -> None:
    assert cpu_inferencer.transliterate_batch([]) == []
    with pytest.raises(ValueError, match="empty"):
        cpu_inferencer.transliterate("   ")
    with pytest.raises(ValueError, match="batch_size"):
        cpu_inferencer.transliterate_batch(["ana"], batch_size=0)


def test_cpu_inference_outputs_and_batch_parity(cpu_inferencer: ByT5Transliterator) -> None:
    single = cpu_inferencer.transliterate("ana ba7eb masr")
    assert isinstance(single, TransliterationResult)
    assert single.device == "cpu"
    assert single.reached_eos is True
    assert single.prediction != ""
    assert any("\u0600" <= ch <= "\u06ff" for ch in single.prediction)

    # Deterministic greedy decoding
    single_repeat = cpu_inferencer.transliterate("  ana   ba7eb   masr ")
    assert single_repeat.prediction == single.prediction

    batch_results = cpu_inferencer.transliterate_batch(SAMPLE_INPUTS, batch_size=5)
    assert len(batch_results) == len(SAMPLE_INPUTS)
    for item in batch_results:
        assert item.reached_eos is True
        assert item.prediction != ""
        assert item.latency_ms > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device not available")
def test_cuda_inference_matches_cpu(cpu_inferencer: ByT5Transliterator) -> None:
    cuda_inferencer = ByT5Transliterator.from_config(device="cuda")
    cpu_results = cpu_inferencer.transliterate_batch(SAMPLE_INPUTS[:3], batch_size=3)
    cuda_results = cuda_inferencer.transliterate_batch(SAMPLE_INPUTS[:3], batch_size=3)
    assert [r.prediction for r in cuda_results] == [r.prediction for r in cpu_results]
    assert all(r.device.startswith("cuda") and r.reached_eos for r in cuda_results)
