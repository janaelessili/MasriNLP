"""Stage 1: Freeze all model weights, configs, code, and test split hashes before opening any locked test data."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "results" / "final_evaluation"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    artifact_groups: Dict[str, List[str]] = {
        "transliteration_models": [
            "models/rule_based/config.json",
            "models/seq2seq_lstm/config.json",
            "models/seq2seq_lstm/best.pt",
            "models/seq2seq_lstm/latest.pt",
            "models/byt5_short_pilot_v1/config.json",
            "models/byt5_short_pilot_v1/generation_config.json",
            "models/byt5_short_pilot_v1/model.safetensors",
            "models/byt5_short_pilot_v1/tokenizer_config.json",
            "models/byt5_short_expanded_v1/config.json",
            "models/byt5_short_expanded_v1/generation_config.json",
            "models/byt5_short_expanded_v1/model.safetensors",
            "models/byt5_short_expanded_v1/tokenizer_config.json",
        ],
        "sentiment_models": [
            "models/sentiment/arabert_twitter/config.json",
            "models/sentiment/arabert_twitter/model.safetensors",
            "models/sentiment/arabert_twitter/tokenizer_config.json",
            "models/sentiment/arabert_twitter/label_mapping.json",
            "models/sentiment/arabert_twitter/preprocessing_config.json",
            "checkpoints/sentiment/exp_a_standard_ce/best/model.safetensors",
            "models/sentiment/majority_baseline/pipeline.joblib",
            "models/sentiment/naive_bayes/pipeline.joblib",
            "models/sentiment/logistic_regression/pipeline.joblib",
            "models/sentiment/linear_svm/pipeline.joblib",
            "models/sentiment/selected/pipeline.joblib",
        ],
        "intent_models": [
            "models/intent/arabert_intent/config.json",
            "models/intent/arabert_intent/model.safetensors",
            "models/intent/arabert_intent/tokenizer_config.json",
            "models/intent/arabert_intent/label_mapping.json",
            "models/intent/arabert_intent/preprocessing_config.json",
            "models/intent/majority_baseline/pipeline.joblib",
            "models/intent/naive_bayes/pipeline.joblib",
            "models/intent/logistic_regression/pipeline.joblib",
            "models/intent/linear_svm/pipeline.joblib",
            "models/intent/selected_classical/pipeline.joblib",
        ],
        "pretrained_base": [
            "models/pretrained/arabertv02_twitter/model.safetensors",
        ],
        "frozen_configs": [
            "configs/engine.json",
            "configs/pipeline.json",
            "configs/pipeline_v2.json",
            "configs/byt5_inference.json",
            "configs/language_detection.json",
            "configs/language_detection_v2.json",
            "configs/code_switching.json",
            "configs/code_switching_v2.json",
            "configs/normalization.json",
            "configs/normalization_v2.json",
            "configs/sentiment.json",
            "configs/sentiment_transformer.json",
            "configs/intent.json",
        ],
        "frozen_source_modules": [
            "src/transliteration/byt5_inferencer.py",
            "src/language_detection/detector.py",
            "src/code_switching/handler.py",
            "src/normalization/normalizer.py",
            "src/pipeline/processor.py",
            "src/sentiment/preprocessing.py",
            "src/sentiment/sentiment_classifier.py",
            "src/sentiment/transformer_classifier.py",
            "src/intent/preprocessing.py",
            "src/intent/taxonomy.py",
            "src/intent/scope_evaluator.py",
            "src/intent/intent_classifier.py",
            "src/intent/transformer_classifier.py",
            "src/engine/engine.py",
            "src/engine/model_registry.py",
            "src/engine/schemas.py",
            "src/engine/resource_manager.py",
        ],
        "split_files_raw_bytes": [
            "data/splits/train.csv",
            "data/splits/validation.csv",
            "data/splits/test.csv",
            "results/byt5_short_expanded_v1/train_manifest.csv",
            "results/byt5_short_expanded_v1/validation_manifest.csv",
            "results/byt5_short_expanded_v1/run_config.json",
            "data/splits/sentiment/train.csv",
            "data/splits/sentiment/validation.csv",
            "data/splits/sentiment/test.csv",
            "data/splits/sentiment/split_manifest.json",
            "data/splits/intent/train.csv",
            "data/splits/intent/validation.csv",
            "data/splits/intent/test.parquet",
            "data/splits/intent/split_manifest.json",
        ],
        "dev_benchmarks": [
            "data/custom/phase03_dev_benchmark.json",
            "data/custom/phase04a_sentiment_dev_benchmark.json",
            "data/custom/phase05_intent_dev_benchmark.json",
            "data/custom/phase06_eval_benchmark.json",
            "data/custom/phase08b_sentiment_dev_probes.json",
            "data/custom/phase08b_franco_intent_probes.json",
        ],
    }

    manifest_groups: Dict[str, Dict[str, Dict[str, Any]]] = {}
    missing: List[str] = []
    for group_name, rel_paths in artifact_groups.items():
        manifest_groups[group_name] = {}
        for rel in rel_paths:
            p = PROJECT_ROOT / rel
            if not p.is_file():
                missing.append(rel)
                continue
            manifest_groups[group_name][rel] = {
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }

    if missing:
        raise FileNotFoundError(f"Missing required frozen artifacts: {missing}")

    # Cross-check historical Colab and Phase 04/05/08B hashes without reading test rows
    lstm_cfg = json.loads((PROJECT_ROOT / "models/seq2seq_lstm/config.json").read_text(encoding="utf-8"))
    sent_manifest = json.loads((PROJECT_ROOT / "data/splits/sentiment/split_manifest.json").read_text(encoding="utf-8"))
    intent_manifest = json.loads((PROJECT_ROOT / "data/splits/intent/split_manifest.json").read_text(encoding="utf-8"))
    p08b_manifest = json.loads((PROJECT_ROOT / "results/refinement/phase08b_artifact_manifest.json").read_text(encoding="utf-8"))

    historical_verifications = {
        "translit_train_matches_lstm_config_sha256": (
            manifest_groups["split_files_raw_bytes"]["data/splits/train.csv"]["sha256"] == lstm_cfg["train_sha256"]
        ),
        "translit_validation_matches_lstm_config_sha256": (
            manifest_groups["split_files_raw_bytes"]["data/splits/validation.csv"]["sha256"] == lstm_cfg["validation_sha256"]
        ),
        "sentiment_test_matches_split_manifest_sha256": (
            manifest_groups["split_files_raw_bytes"]["data/splits/sentiment/test.csv"]["sha256"]
            == sent_manifest["file_hashes_sha256"]["test_csv"]
        ),
        "intent_test_matches_split_manifest_sha256": (
            manifest_groups["split_files_raw_bytes"]["data/splits/intent/test.parquet"]["sha256"]
            == intent_manifest["files"]["locked_test_parquet"]["sha256"]
        ),
        "phase08b_19_baseline_hashes_still_exact": all(
            manifest_groups[g][rel]["sha256"] == expected_hash
            for rel, expected_hash in p08b_manifest["baseline_hashes"].items()
            for g in manifest_groups
            if rel in manifest_groups[g]
        ),
    }

    now_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    frozen_manifest = {
        "phase": "09",
        "created_before_test_inspection_utc": now_utc,
        "test_rows_inspected": False,
        "historical_verifications": historical_verifications,
        "artifacts": manifest_groups,
    }
    (OUT_DIR / "frozen_artifact_manifest.json").write_text(
        json.dumps(frozen_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Freeze exact Phase 09 Evaluation Protocol BEFORE reading any locked test rows
    byt5_cfg = json.loads((PROJECT_ROOT / "configs/byt5_inference.json").read_text(encoding="utf-8"))
    engine_cfg = json.loads((PROJECT_ROOT / "configs/engine.json").read_text(encoding="utf-8"))
    sent_tr_cfg = json.loads((PROJECT_ROOT / "configs/sentiment_transformer.json").read_text(encoding="utf-8"))
    intent_cfg = json.loads((PROJECT_ROOT / "configs/intent.json").read_text(encoding="utf-8"))

    protocol = {
        "phase": "09",
        "protocol_version": "1.0.0",
        "frozen_utc": now_utc,
        "test_rows_inspected": False,
        "non_negotiable_rules": [
            "Zero model training or weight modification.",
            "Zero threshold, hyperparameter, lexicon, or preprocessing changes after inspecting test sets.",
            "Zero hidden sample exclusions or synthetic substitution on locked test sets.",
            "No counting rejected/uncertain examples as correct classifications.",
            "Accepted-only accuracy must always be reported alongside coverage and full-test accuracy.",
            "Strict separation among train, validation, authored development, independent test, and supplementary challenge metrics.",
        ],
        "frozen_model_selections": {
            "transliteration_selected": "models/byt5_short_expanded_v1 (step 6,206)",
            "transliteration_baselines": [
                "models/rule_based/config.json",
                "models/seq2seq_lstm/best.pt (epoch 13)",
                "models/byt5_short_pilot_v1",
            ],
            "transliteration_enhanced_pipeline": "src.pipeline.MasriNLPPipeline (configs/pipeline_v2.json)",
            "sentiment_selected": "models/sentiment/arabert_twitter (exp_b_weighted_ce, epoch 2)",
            "sentiment_baselines": [
                "models/sentiment/majority_baseline",
                "models/sentiment/naive_bayes",
                "models/sentiment/logistic_regression (selected classical)",
                "models/sentiment/linear_svm",
                "checkpoints/sentiment/exp_a_standard_ce/best",
            ],
            "intent_selected": "models/intent/arabert_intent (arabert_intent_sqrt_inverse_freq, epoch 5)",
            "intent_baselines": [
                "models/intent/majority_baseline",
                "models/intent/naive_bayes",
                "models/intent/logistic_regression (selected classical)",
                "models/intent/linear_svm",
            ],
            "unified_engine": "src.engine.MasriEngine (configs/engine.json, schema_version=1.0.0)",
        },
        "transliteration_protocol": {
            "test_file": "data/splits/test.csv",
            "expected_samples": 1800,
            "decoding": {
                "prompt_prefix": byt5_cfg["prompt_prefix"],
                "max_new_tokens": byt5_cfg["max_new_tokens"],
                "num_beams": byt5_cfg["num_beams"],
                "do_sample": byt5_cfg["do_sample"],
                "dtype": byt5_cfg["torch_dtype"],
                "lstm_limit_formula": "int(2 * src_len + 32)",
            },
            "reference_normalization": "re.sub(r'\\s+', ' ', unicodedata.normalize('NFC', text)).strip()",
            "metrics": [
                "CER (micro corpus Levenshtein char edits / ref chars)",
                "WER (micro corpus Levenshtein word edits / ref words)",
                "Exact Match",
                "EOS generation rate",
                "Character insertions/deletions/substitutions + word insertions/deletions/substitutions (Levenshtein opcodes)",
                "Length ratio, short (<=20 words) vs long (>20 words) stratification, Latin-mixed reference-policy stratification",
                "Mean, median, and 95% bootstrap CIs (1,000 resamples, seed=42) + paired bootstrap delta CIs",
            ],
            "reference_policy_disclosure": (
                "MBZUAI-Paris/Egyptian-SFT-Mixture references target Egyptian Arabic script targets. "
                "The Enhanced MasriNLP Pipeline intentionally preserves English words under code-switching protection; "
                "therefore English-containing test rows exhibit an intentional reference-policy mismatch against "
                "pure-Arabic references and must be reported both overall and stratified by English-token presence."
            ),
        },
        "sentiment_protocol": {
            "test_file": "data/splits/sentiment/test.csv",
            "expected_samples": 997,
            "canonical_labels": ["POSITIVE", "NEGATIVE", "MIXED", "OBJECTIVE"],
            "raw_label_mapping": {"POS": "POSITIVE", "NEG": "NEGATIVE", "NEUTRAL": "MIXED", "OBJ": "OBJECTIVE"},
            "frozen_preprocessing": {
                "classical": "src.sentiment.preprocessing.normalize_for_sentiment(text, split_hashtags=True)",
                "transformer": "TransformerSentimentClassifier._preprocess_arabert_text(text) (identical to Phase 04B training/val)",
            },
            "frozen_uncertainty_thresholds": sent_tr_cfg["inference"]["uncertainty_policy"],
            "frozen_oof_temperature_reference": 1.063,
            "metrics": [
                "Accuracy",
                "Balanced Accuracy",
                "Macro Precision / Recall / F1",
                "Weighted Precision / Recall / F1",
                "Per-class Precision / Recall / F1 / Support",
                "4x4 Confusion Matrix",
                "ECE (10 equal-width bins), Brier Score, NLL (for probability models)",
                "95% Wilson CIs + bootstrap F1 CIs + McNemar paired significance test vs classical & exp_a",
                "Reliability policy (frozen min_max_prob=0.50, min_margin=0.12, min_decision_margin=0.25): coverage, accepted_accuracy, uncertain_rate, accepted_incorrect, rejected_correct, per-class rejection rate",
            ],
        },
        "intent_protocol": {
            "test_file": "data/splits/intent/test.parquet",
            "expected_samples": 2974,
            "num_classes": 60,
            "num_scenarios": 18,
            "frozen_preprocessing": {
                "classical": "src.intent.preprocessing.normalize_for_intent_classical(text)",
                "transformer": "src.intent.preprocessing.normalize_for_intent_arabert(text), max_length=96",
            },
            "frozen_uncertainty_thresholds": intent_cfg["uncertainty_policy"],
            "metrics": [
                "Top-1 Accuracy",
                "Top-3 Accuracy",
                "Balanced Accuracy",
                "Macro Precision / Recall / F1 over test-supported classes AND across all 60 official classes",
                "Weighted F1",
                "Per-intent Support/F1 & Scenario-level Accuracy/Macro F1",
                "Full 60x60 Confusion Matrix + top confused intent pairs",
                "Low-confidence/ambiguous rates, coverage, accepted accuracy, McNemar test vs classical",
            ],
        },
        "engine_and_performance_protocol": {
            "config": engine_cfg,
            "frozen_benchmarks_referenced_separately": [
                "data/custom/phase03_dev_benchmark.json (n=92, authored dev)",
                "data/custom/phase04a_sentiment_dev_benchmark.json (n=96, authored dev)",
                "data/custom/phase05_intent_dev_benchmark.json (n=136, authored dev)",
                "data/custom/phase06_eval_benchmark.json (n=64, authored dev)",
                "data/custom/phase08b_sentiment_dev_probes.json (n=30, authored dev)",
                "data/custom/phase08b_franco_intent_probes.json (n=40, authored parallel dev)",
            ],
            "fresh_frozen_challenge_set": "data/custom/phase09_supplementary_challenge.json",
            "oracle_propagation_experiment": "Compare Arabic reference text vs Enhanced Pipeline transliterated output into Sentiment & Intent on paired Arabic/Franco challenge cases",
        },
    }
    (OUT_DIR / "evaluation_protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    progress = {
        "phase": "09",
        "status": "in_progress",
        "current_stage": "stage_1_protocol_frozen",
        "updated_at_utc": now_utc,
        "completed_stages": ["stage_1_audit_and_freeze"],
        "historical_verifications": historical_verifications,
        "artifacts_created": [
            "results/final_evaluation/frozen_artifact_manifest.json",
            "results/final_evaluation/evaluation_protocol.json",
        ],
    }
    (OUT_DIR / "phase09_progress.json").write_text(
        json.dumps(progress, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("STAGE1_FROZEN_OK", json.dumps(historical_verifications))


if __name__ == "__main__":
    main()
