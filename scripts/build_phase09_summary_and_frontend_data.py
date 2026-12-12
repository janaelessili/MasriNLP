"""Build final_model_comparison.json & frontend/src/data/finalEvaluationData.json directly from verified Phase 09 JSON artifacts."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_DIR = PROJECT_ROOT / "results" / "final_evaluation"
FRONTEND_OUT = PROJECT_ROOT / "frontend" / "src" / "data" / "finalEvaluationData.json"


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    audit = _load(FINAL_DIR / "dataset_integrity_audit.json")
    trans = _load(FINAL_DIR / "transliteration_test_metrics.json")
    sent = _load(FINAL_DIR / "sentiment_test_metrics.json")
    rel = _load(FINAL_DIR / "sentiment_reliability_metrics.json")
    intent = _load(FINAL_DIR / "intent_test_metrics.json")
    eng = _load(FINAL_DIR / "integrated_engine_evaluation.json")
    perf = _load(FINAL_DIR / "computational_performance.json")

    now_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    # 1. Consolidate final_model_comparison.json across all validation vs independent test vs authored dev populations
    final_comparison = {
        "generated_utc": now_utc,
        "population_separation_guarantee": (
            "Independent test metrics come strictly from locked datasets (n=1,800; n=997; n=2,974). "
            "Validation, authored dev, and supplementary challenge metrics remain strictly separated."
        ),
        "transliteration": {
            "validation_short_1692_historical": _load(PROJECT_ROOT / "results/byt5_short_expanded_v1/summary.json"),
            "independent_test_1800": trans["overall_1800"],
            "paired_bootstrap_deltas_95_ci": trans["paired_bootstrap_deltas_95_ci"],
            "stratified_summary": {
                k: {
                    m: {
                        "samples": mv["samples"],
                        "cer": mv["cer"],
                        "wer": mv["wer"],
                        "eos_rate": mv.get("eos_rate"),
                    }
                    for m, mv in v.items()
                    if m in ("rule_based", "seq2seq_lstm", "byt5_short_pilot", "byt5_short_expanded_selected", "enhanced_pipeline_v2_normalized", "enhanced_pipeline_v2_code_switched_raw_norm")
                }
                for k, v in trans["stratified_breakdowns"].items()
            },
        },
        "sentiment": {
            "validation_997_summary": _load(PROJECT_ROOT / "results/sentiment_transformer/model_comparison.json").get("models", {}),
            "independent_test_997": sent["models"],
            "paired_significance_mcnemar": sent["paired_significance_mcnemar"],
            "reliability_policy": rel["exp_b_weighted_ce_raw_softmax"],
            "reliability_oof_temp_1_063": rel["exp_b_weighted_ce_oof_temp_1_063"],
            "risk_coverage_curve": rel["risk_coverage_curve_exp_b"],
        },
        "intent": {
            "validation_2033_summary": {
                k: {sk: v[sk] for sk in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "top3_accuracy") if sk in v}
                for k, v in _load(PROJECT_ROOT / "results/intent/classical_validation_metrics.json").get("models", {}).items()
            },
            "independent_test_all_2974": intent["models_all_2974"],
            "independent_test_unseen_clean_2690": intent["models_unseen_clean_2690"],
            "independent_test_overlapping_284": intent["models_overlapping_284"],
            "paired_significance_mcnemar": intent["paired_significance_mcnemar"],
            "confidence_and_coverage": intent["confidence_and_coverage_arabert"],
            "scope_distribution_in_domain_2974": intent["scope_evaluator_distribution_on_in_domain_test"],
        },
        "integrated_engine_and_perf": {
            "supplementary_challenge_24_summary": {
                k: v
                for k, v in (eng.get("supplementary_challenge_24") or {}).items()
                if k != "item_results"
            },
            "phase06_dev_64_recheck": eng.get("phase06_dev_64_live_recheck"),
            "cuda_perf": perf.get("cuda_engine"),
            "cpu_perf": perf.get("cpu_engine"),
        },
    }
    (FINAL_DIR / "final_model_comparison.json").write_text(
        json.dumps(final_comparison, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. Emit exact compact JSON payload imported cleanly by React Model Laboratory
    frontend_payload = {
        "generatedUtc": now_utc,
        "datasetAudit": {
            "totalLockedTestSamples": audit["total_locked_test_samples"],
            "translitTestCount": audit["transliteration"]["split_counts"]["test_locked"],
            "translitMinWords": audit["transliteration"]["test_length_stats"]["franco_words_min"],
            "translitMedianWords": audit["transliteration"]["test_length_stats"]["franco_words_median"],
            "translitMedianRefChars": audit["transliteration"]["test_length_stats"]["arabic_chars_median"],
            "translitLatinRefCount": audit["transliteration"]["test_length_stats"]["has_latin_in_arabic_reference_count"],
            "translitZeroLeakage": audit["transliteration"]["all_zero_leakage"],
            "sentimentTestCount": audit["sentiment"]["split_counts"]["test_locked"],
            "sentimentClassDist": audit["sentiment"]["test_class_distribution"],
            "sentimentZeroLeakage": audit["sentiment"]["all_zero_leakage"],
            "intentTestCount": audit["intent"]["split_counts"]["test_locked_official"],
            "intentSupportedClasses": audit["intent"]["unique_test_intents"],
            "intentMissingTestClass": audit["intent"]["missing_official_intents_in_test"],
            "intentUnseenCleanCount": audit["intent"]["leakage_and_official_overlap"]["unseen_clean_test_rows"],
            "intentOverlapCount": audit["intent"]["leakage_and_official_overlap"]["total_test_rows_matching_train_or_val_norm_key"],
        },
        "transliterationTest": [
            {
                "key": mkey,
                "label": lbl,
                "cerPct": round(trans["overall_1800"][mkey]["cer"] * 100.0, 2),
                "cerCi": [round(x * 100.0, 2) for x in trans["overall_1800"][mkey]["cer_95_bootstrap_ci"]],
                "werPct": round(trans["overall_1800"][mkey]["wer"] * 100.0, 2),
                "exactMatchPct": round(trans["overall_1800"][mkey]["exact_match"] * 100.0, 2),
                "eosRatePct": (
                    round(trans["overall_1800"][mkey]["eos_rate"] * 100.0, 2)
                    if trans["overall_1800"][mkey].get("eos_rate") is not None
                    else None
                ),
                "lengthRatio": trans["overall_1800"][mkey]["char_edits"]["length_ratio_pred_to_ref"],
                "latencyMs": round(trans["overall_1800"][mkey]["mean_latency_ms_per_sample"], 2),
            }
            for mkey, lbl in [
                ("rule_based", "Rule-Based Baseline"),
                ("seq2seq_lstm", "Seq2Seq BiLSTM + Attention"),
                ("byt5_short_pilot", "ByT5-small Pilot (Single Pass)"),
                ("byt5_short_expanded_selected", "ByT5-small Expanded (Single Pass, max=320)"),
                ("enhanced_pipeline_v2_code_switched_raw_norm", "Enhanced Pipeline v2 (CS Output, Chunked)"),
                ("enhanced_pipeline_v2_normalized", "Enhanced Pipeline v2 (Final Display Norm)"),
            ]
        ],
        "sentimentTest": [
            {
                "key": mkey,
                "label": lbl,
                "accuracyPct": round(sent["models"][mkey]["accuracy"] * 100.0, 2),
                "accuracyCi": [round(x * 100.0, 2) for x in sent["models"][mkey]["accuracy_95_wilson_ci"]],
                "balancedAccPct": round(sent["models"][mkey]["balanced_accuracy"] * 100.0, 2),
                "macroF1Pct": round(sent["models"][mkey]["macro_f1"] * 100.0, 2),
                "weightedF1Pct": round(sent["models"][mkey]["weighted_f1"] * 100.0, 2),
                "mixedF1Pct": round(sent["models"][mkey]["per_class"]["MIXED"]["f1"] * 100.0, 2),
                "ece": sent["models"][mkey].get("ece_10bins"),
            }
            for mkey, lbl in [
                ("majority_baseline", "Majority Baseline"),
                ("naive_bayes", "Multinomial Naive Bayes"),
                ("logistic_regression", "Logistic Regression (Selected Classical)"),
                ("linear_svm", "Linear SVM"),
                ("exp_a_standard_ce", "AraBERTv02-Twitter (Standard CE)"),
                ("exp_b_weighted_ce_selected", "AraBERTv02-Twitter (Weighted CE, Selected)"),
            ]
        ],
        "sentimentTestPerClassExpB": [
            {
                "label": lbl,
                "support": sent["models"]["exp_b_weighted_ce_selected"]["per_class"][lbl]["support"],
                "precisionPct": round(sent["models"]["exp_b_weighted_ce_selected"]["per_class"][lbl]["precision"] * 100.0, 2),
                "recallPct": round(sent["models"]["exp_b_weighted_ce_selected"]["per_class"][lbl]["recall"] * 100.0, 2),
                "f1Pct": round(sent["models"]["exp_b_weighted_ce_selected"]["per_class"][lbl]["f1"] * 100.0, 2),
            }
            for lbl in ("POSITIVE", "NEGATIVE", "MIXED", "OBJECTIVE")
        ],
        "sentimentTestConfusionMatrices": {
            "exp_b": sent["models"]["exp_b_weighted_ce_selected"]["confusion_matrix"]["matrix"],
            "exp_a": sent["models"]["exp_a_standard_ce"]["confusion_matrix"]["matrix"],
            "logistic_regression": sent["models"]["logistic_regression"]["confusion_matrix"]["matrix"],
        },
        "sentimentReliability": {
            "coveragePct": round(rel["exp_b_weighted_ce_raw_softmax"]["coverage"] * 100.0, 2),
            "uncertainPct": round(rel["exp_b_weighted_ce_raw_softmax"]["uncertain_rate"] * 100.0, 2),
            "fullAccPct": round(rel["exp_b_weighted_ce_raw_softmax"]["full_test_accuracy"] * 100.0, 2),
            "acceptedAccPct": round(rel["exp_b_weighted_ce_raw_softmax"]["accepted_accuracy"] * 100.0, 2),
            "acceptedIncorrect": rel["exp_b_weighted_ce_raw_softmax"]["accepted_incorrect_count"],
            "rejectedCorrect": rel["exp_b_weighted_ce_raw_softmax"]["rejected_correct_count"],
            "mixedRejectionPct": round(rel["exp_b_weighted_ce_raw_softmax"]["per_class"]["MIXED"]["rejection_rate"] * 100.0, 2),
            "oofTempAccPct": round(rel["exp_b_weighted_ce_oof_temp_1_063"]["accepted_accuracy"] * 100.0, 2),
            "oofTempCovPct": round(rel["exp_b_weighted_ce_oof_temp_1_063"]["coverage"] * 100.0, 2),
            "riskCurve": [
                {
                    "threshold": f"{pt['min_max_prob']:.2f}/{pt['min_margin']:.2f}",
                    "coveragePct": round(pt["coverage"] * 100.0, 2),
                    "acceptedAccPct": round(pt["accepted_accuracy"] * 100.0, 2),
                    "mixedRejPct": round(pt["mixed_rejection_rate"] * 100.0, 2),
                }
                for pt in rel["risk_coverage_curve_exp_b"]
            ],
        },
        "intentTest": [
            {
                "key": mkey,
                "label": lbl,
                "top1AllPct": round(intent["models_all_2974"][mkey]["top1_accuracy"] * 100.0, 2),
                "top1UnseenPct": round(intent["models_unseen_clean_2690"][mkey]["top1_accuracy"] * 100.0, 2),
                "top3AllPct": round((intent["models_all_2974"][mkey]["top3_accuracy"] or 0.0) * 100.0, 2),
                "macroF1All59Pct": round(intent["models_all_2974"][mkey]["macro_f1_supported"] * 100.0, 2),
                "macroF1All60Pct": round(intent["models_all_2974"][mkey]["macro_f1_all_60"] * 100.0, 2),
                "macroF1Unseen59Pct": round(intent["models_unseen_clean_2690"][mkey]["macro_f1_supported"] * 100.0, 2),
                "weightedF1Pct": round(intent["models_all_2974"][mkey]["weighted_f1"] * 100.0, 2),
            }
            for mkey, lbl in [
                ("majority_baseline", "Majority Baseline"),
                ("naive_bayes", "Multinomial Naive Bayes"),
                ("logistic_regression_selected_classical", "Logistic Regression (Selected Classical)"),
                ("linear_svm", "Linear SVM"),
                ("arabert_intent_selected", "AraBERTv02-Twitter Intent (Selected)"),
            ]
        ],
        "intentCoverageAndScope": {
            "coveragePct": round(intent["confidence_and_coverage_arabert"]["coverage"] * 100.0, 2),
            "acceptedAccPct": round(intent["confidence_and_coverage_arabert"]["accepted_accuracy"] * 100.0, 2),
            "lowConfPct": round(intent["confidence_and_coverage_arabert"]["low_confidence_rate"] * 100.0, 2),
            "ambiguousPct": round(intent["confidence_and_coverage_arabert"]["ambiguous_rate"] * 100.0, 2),
            "scopeDistribution": intent["scope_evaluator_distribution_on_in_domain_test"],
            "topConfusedPairs": intent["top_25_confused_pairs"][:12],
            "scenarioTopBottom": sorted(
                [
                    {
                        "scenario": sc,
                        "support": sv["support"],
                        "top1Pct": round(sv["intent_top1_accuracy"] * 100.0, 2),
                        "weightedF1Pct": round(sv["weighted_f1"] * 100.0, 2),
                    }
                    for sc, sv in intent["per_scenario"].items()
                ],
                key=lambda x: -x["top1Pct"],
            ),
        },
        "engineAndPerf": {
            "challenge24": {
                k: v
                for k, v in (eng.get("supplementary_challenge_24") or {}).items()
                if k in (
                    "num_items",
                    "language_detection_accuracy",
                    "protected_token_preservation_rate",
                    "sentiment_accuracy",
                    "intent_actionable_subset_accuracy",
                    "actionability_accuracy",
                    "scope_group_accuracy",
                    "oracle_propagation_summary",
                )
            },
            "cuda": perf.get("cuda_engine"),
            "cpu": perf.get("cpu_engine"),
            "gpuName": perf.get("hardware", {}).get("gpu_name"),
            "totalVramMib": perf.get("hardware", {}).get("total_vram_mib"),
        },
    }
    FRONTEND_OUT.write_text(json.dumps(frontend_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY_AND_FRONTEND_JSON_OK")


if __name__ == "__main__":
    main()
