/**
 * Sanitized research metrics extracted strictly from verified local project artifacts:
 * - docs/PROJECT_HANDOFF.md
 * - results/byt5_short_expanded_v1/full_validation_comparison.csv & history.csv
 * - results/sentiment/model_comparison.json
 * - results/sentiment_transformer/exp_a_standard_ce_summary.json & exp_b_weighted_ce_summary.json
 * - models/sentiment/arabert_twitter/validation_metrics.json
 * - results/intent/classical_validation_metrics.json, model_comparison.json & arabert_intent_sqrt_inverse_freq_summary.json
 * - results/engine/before_after_existing_benchmarks.json
 * - results/refinement/sentiment_reliability_analysis.json & franco_intent_propagation_analysis.json
 * - results/final_evaluation/*.json (Phase 09 frozen independent test evaluation)
 * Validation, authored development, and frozen independent test populations are strictly labeled and separated.
 */

export interface TransliterationRow {
  model: string;
  shortName: string;
  evalContext: string;
  splitBadge: "Validation (n=1,692)" | "Historical Full Split (n=1,816)" | "Diagnostic Excluded";
  samples: number | null;
  cerPct: number;
  werPct: number;
  exactMatchPct: number | null;
  eosRatePct: number | null;
  sourceArtifact: string;
  notes: string;
}

export const TRANSLITERATION_SHORT_VAL: TransliterationRow[] = [
  {
    model: "Rule-Based Baseline (Char/Digit Map)",
    shortName: "Rule-Based",
    evalContext: "Short-Text Validation (Phase 02 export)",
    splitBadge: "Validation (n=1,692)",
    samples: 1692,
    cerPct: 35.86,
    werPct: 91.72,
    exactMatchPct: 0.47,
    eosRatePct: null,
    sourceArtifact: "results/byt5_short_expanded_v1/full_validation_comparison.csv",
    notes: "Deterministic Franco char/digit rules + dictionary.",
  },
  {
    model: "ByT5-small Short Pilot (1,024 train / 3 ep)",
    shortName: "ByT5 Pilot",
    evalContext: "Short-Text Validation (Comparable cohort)",
    splitBadge: "Validation (n=1,692)",
    samples: 1692,
    cerPct: 17.74,
    werPct: 49.42,
    exactMatchPct: 3.31,
    eosRatePct: 98.94,
    sourceArtifact: "results/byt5_short_expanded_v1/full_validation_comparison.csv",
    notes: "Full fine-tuning stability pilot.",
  },
  {
    model: "ByT5-small Expanded (Selected, Step 6,206)",
    shortName: "ByT5 Final",
    evalContext: "Short-Text Validation (12,412 train / 2 ep)",
    splitBadge: "Validation (n=1,692)",
    samples: 1692,
    cerPct: 9.49,
    werPct: 37.13,
    exactMatchPct: 9.81,
    eosRatePct: 99.94,
    sourceArtifact: "results/byt5_short_expanded_v1/full_validation_comparison.csv",
    notes: "Deployed weights (models/byt5_short_expanded_v1/).",
  },
];

export const TRANSLITERATION_HISTORICAL_OTHER: TransliterationRow[] = [
  {
    model: "Seq2Seq BiLSTM + Attention (scratch)",
    shortName: "BiLSTM",
    evalContext: "Full Split Validation (Different sample population n=1,816)",
    splitBadge: "Historical Full Split (n=1,816)",
    samples: 1816,
    cerPct: 92.27,
    werPct: 125.85,
    exactMatchPct: null,
    eosRatePct: null,
    sourceArtifact: "docs/PROJECT_HANDOFF.md (Experiment 03)",
    notes: "883,831 params, Epoch 13/15; repetitive & incomplete sequence failure.",
  },
  {
    model: "ByT5-small LoRA PEFT",
    shortName: "ByT5 LoRA",
    evalContext: "Diagnostic Colab Run (Excluded)",
    splitBadge: "Diagnostic Excluded",
    samples: null,
    cerPct: 0,
    werPct: 0,
    exactMatchPct: null,
    eosRatePct: null,
    sourceArtifact: "docs/PROJECT_HANDOFF.md (Experiment 04)",
    notes: "Unsuccessful due to repetitive long-sequence degeneration.",
  },
];

export const BYT5_DEV_CURVE = [
  { epoch: "Epoch 0", updates: 0, cerPct: 16.76, werPct: 49.59, exactMatchPct: 1.95 },
  { epoch: "Epoch 1", updates: 3103, cerPct: 10.89, werPct: 39.32, exactMatchPct: 7.03 },
  { epoch: "Epoch 2", updates: 6206, cerPct: 9.0, werPct: 36.76, exactMatchPct: 8.98 },
];

export interface SentimentModelRow {
  key: string;
  shortName: string;
  name: string;
  family: "Baseline" | "Classical ML" | "Transformer";
  accuracyPct: number;
  balancedAccPct: number;
  macroF1Pct: number;
  weightedF1Pct: number;
  mixedF1Pct: number;
  trainDurationS: number;
  notes: string;
}

export const SENTIMENT_MODELS: SentimentModelRow[] = [
  {
    key: "majority_baseline",
    shortName: "Majority",
    name: "Majority Baseline (Dummy)",
    family: "Baseline",
    accuracyPct: 66.9,
    balancedAccPct: 25.0,
    macroF1Pct: 20.04,
    weightedF1Pct: 53.63,
    mixedF1Pct: 0.0,
    trainDurationS: 0.002,
    notes: "Predicts OBJECTIVE only; 0% MIXED/POSITIVE/NEGATIVE recall.",
  },
  {
    key: "naive_bayes",
    shortName: "Naive Bayes",
    name: "Multinomial Naive Bayes",
    family: "Classical ML",
    accuracyPct: 58.58,
    balancedAccPct: 45.61,
    macroF1Pct: 42.76,
    weightedF1Pct: 61.34,
    mixedF1Pct: 18.6,
    trainDurationS: 1.02,
    notes: "TF-IDF baseline on ASTD train split (7,979 samples).",
  },
  {
    key: "logistic_regression",
    shortName: "LogReg",
    name: "Logistic Regression (Char C=1.0)",
    family: "Classical ML",
    accuracyPct: 59.78,
    balancedAccPct: 46.96,
    macroF1Pct: 43.78,
    weightedF1Pct: 62.29,
    mixedF1Pct: 25.59,
    trainDurationS: 2.28,
    notes: "Fast CPU classical alternative.",
  },
  {
    key: "linear_svm",
    shortName: "Linear SVM",
    name: "Linear SVM",
    family: "Classical ML",
    accuracyPct: 67.2,
    balancedAccPct: 41.98,
    macroF1Pct: 43.51,
    weightedF1Pct: 65.57,
    mixedF1Pct: 20.65,
    trainDurationS: 0.93,
    notes: "Emits uncalibrated decision margins.",
  },
  {
    key: "arabert_standard",
    shortName: "AraBERT Std",
    name: "AraBERTv02-Twitter (Standard CE)",
    family: "Transformer",
    accuracyPct: 74.12,
    balancedAccPct: 59.36,
    macroF1Pct: 59.41,
    weightedF1Pct: 74.19,
    mixedF1Pct: 40.0,
    trainDurationS: 363.03,
    notes: "Higher raw accuracy; lower MIXED F1 (40.00%).",
  },
  {
    key: "arabert_weighted",
    shortName: "AraBERT Wtd",
    name: "AraBERTv02-Twitter (Weighted CE, Selected)",
    family: "Transformer",
    accuracyPct: 73.72,
    balancedAccPct: 61.94,
    macroF1Pct: 60.59,
    weightedF1Pct: 74.12,
    mixedF1Pct: 45.81,
    trainDurationS: 284.59,
    notes: "Best Epoch 2 (sqrt_inverse_freq weights); top Macro & MIXED F1.",
  },
];

export const SENTIMENT_WEIGHTED_PER_CLASS = [
  { label: "POSITIVE", support: 79, precisionPct: 47.78, recallPct: 54.43, f1Pct: 50.89 },
  { label: "NEGATIVE", support: 168, precisionPct: 62.65, recallPct: 61.9, f1Pct: 62.28 },
  { label: "MIXED", support: 83, precisionPct: 42.71, recallPct: 49.4, f1Pct: 45.81 },
  { label: "OBJECTIVE", support: 667, precisionPct: 84.81, recallPct: 82.01, f1Pct: 83.38 },
];

export const SENTIMENT_WEIGHTED_EPOCH_CURVE = [
  { epoch: "Epoch 1", trainLoss: 1.036, valLoss: 0.713, valMacroF1Pct: 57.58, valMixedF1Pct: 37.96 },
  { epoch: "Epoch 2", trainLoss: 0.733, valLoss: 0.702, valMacroF1Pct: 60.59, valMixedF1Pct: 45.81 },
  { epoch: "Epoch 3", trainLoss: 0.559, valLoss: 0.759, valMacroF1Pct: 60.23, valMixedF1Pct: 43.0 },
  { epoch: "Epoch 4", trainLoss: 0.424, valLoss: 0.826, valMacroF1Pct: 59.31, valMixedF1Pct: 42.57 },
];

export const SENTIMENT_CONFUSION_LABELS = ["POSITIVE", "NEGATIVE", "MIXED", "OBJECTIVE"] as const;

export const SENTIMENT_WEIGHTED_CONFUSION_MATRIX: number[][] = [
  [43, 1, 5, 30],
  [3, 104, 21, 40],
  [2, 12, 41, 28],
  [42, 49, 29, 547],
];

export const SENTIMENT_LR_CONFUSION_MATRIX: number[][] = [
  [34, 6, 13, 26],
  [13, 72, 36, 47],
  [12, 27, 27, 17],
  [63, 89, 52, 463],
];

export interface IntentModelRow {
  key: string;
  shortName: string;
  name: string;
  family: "Baseline" | "Classical ML" | "Transformer";
  accuracyPct: number;
  balancedAccPct: number;
  macroF1Present59Pct: number;
  macroF1All60Pct: number;
  weightedF1Pct: number;
  top3AccPct: number;
  notes: string;
}

export const INTENT_MODELS: IntentModelRow[] = [
  {
    key: "majority_baseline",
    shortName: "Majority",
    name: "Majority Baseline (Dummy)",
    family: "Baseline",
    accuracyPct: 6.44,
    balancedAccPct: 1.69,
    macroF1Present59Pct: 0.21,
    macroF1All60Pct: 0.2,
    weightedF1Pct: 0.78,
    top3AccPct: 10.82,
    notes: "Predicts most frequent intent class only.",
  },
  {
    key: "naive_bayes",
    shortName: "Naive Bayes",
    name: "Multinomial Naive Bayes",
    family: "Classical ML",
    accuracyPct: 77.23,
    balancedAccPct: 68.69,
    macroF1Present59Pct: 70.26,
    macroF1All60Pct: 69.09,
    weightedF1Pct: 76.49,
    top3AccPct: 91.2,
    notes: "Fast probabilistic bag-of-ngrams baseline.",
  },
  {
    key: "linear_svm",
    shortName: "Linear SVM",
    name: "Linear SVM",
    family: "Classical ML",
    accuracyPct: 78.41,
    balancedAccPct: 73.67,
    macroF1Present59Pct: 75.45,
    macroF1All60Pct: 74.19,
    weightedF1Pct: 78.14,
    top3AccPct: 90.11,
    notes: "High precision classical linear classifier.",
  },
  {
    key: "logistic_regression",
    shortName: "LogReg",
    name: "Logistic Regression (Word+Char C=3.0)",
    family: "Classical ML",
    accuracyPct: 78.65,
    balancedAccPct: 76.53,
    macroF1Present59Pct: 76.98,
    macroF1All60Pct: 75.7,
    weightedF1Pct: 78.88,
    top3AccPct: 91.83,
    notes: "Slightly led unweighted 59-class Macro F1 by +0.11 pts.",
  },
  {
    key: "arabert_intent",
    shortName: "AraBERT",
    name: "AraBERTv02-Twitter Intent (Selected Auto)",
    family: "Transformer",
    accuracyPct: 82.19,
    balancedAccPct: 78.26,
    macroF1Present59Pct: 76.87,
    macroF1All60Pct: 75.59,
    weightedF1Pct: 81.84,
    top3AccPct: 93.41,
    notes: "Selected default: +3.54 pts Acc, +2.96 pts Weighted F1, +1.58 pts Top-3.",
  },
];

export const INTENT_EPOCH_CURVE = [
  { epoch: "Epoch 1", trainLoss: 3.014, valLoss: 1.541, valAccuracyPct: 71.77, valMacroF1Pct: 58.06, valTop3Pct: 88.49 },
  { epoch: "Epoch 2", trainLoss: 1.175, valLoss: 0.948, valAccuracyPct: 79.73, valMacroF1Pct: 70.82, valTop3Pct: 92.23 },
  { epoch: "Epoch 3", trainLoss: 0.742, valLoss: 0.799, valAccuracyPct: 81.51, valMacroF1Pct: 76.08, valTop3Pct: 93.16 },
  { epoch: "Epoch 4", trainLoss: 0.557, valLoss: 0.763, valAccuracyPct: 82.1, valMacroF1Pct: 76.79, valTop3Pct: 93.36 },
  { epoch: "Epoch 5", trainLoss: 0.466, valLoss: 0.754, valAccuracyPct: 82.19, valMacroF1Pct: 76.87, valTop3Pct: 93.41 },
];

export const CROSS_SCRIPT_PROPAGATION_DEV = [
  { mode: "Egyptian Arabic", n: 10, top1Pct: 100.0, top3Pct: 100.0, macroF1Pct: 100.0, meanConfPct: 89.87 },
  { mode: "Pure Franco", n: 10, top1Pct: 90.0, top3Pct: 90.0, macroF1Pct: 88.89, meanConfPct: 75.53 },
  { mode: "Arabic + English", n: 10, top1Pct: 70.0, top3Pct: 80.0, macroF1Pct: 66.67, meanConfPct: 70.73 },
  { mode: "Franco + English", n: 10, top1Pct: 50.0, top3Pct: 80.0, macroF1Pct: 38.52, meanConfPct: 56.76 },
];

export const DATASET_PROVENANCE_SUMMARY = [
  {
    task: "Franco Transliteration",
    dataset: "MBZUAI-Paris/Egyptian-SFT-Mixture (transliteration_efc)",
    splits: "12,412 short train / 1,692 short val / 1,800 paragraph test (min=44w, median=73w)",
    leakageGuard: "Group-based splitting with normalized keys, connected groups & shared 12-word sequences (0 train/val leakage).",
    caveat: "1,800 test rows are paragraph-length (0 rows <=20 words) with 262 targets containing Latin tokens; chunked Pipeline v2 avoids single-pass EOS cutoff (30.50% CER vs 56.14% raw).",
  },
  {
    task: "Sentiment Analysis",
    dataset: "ASTD — Arabic Sentiment Tweets Dataset (GPL-2.0)",
    splits: "7,979 train / 997 val / 997 independent test (10,006 raw -> 9,973 cleaned)",
    leakageGuard: "Deterministic seed-42 group-aware split preserving NEUTRAL -> MIXED separate from OBJECTIVE (0 train/val leakage).",
    caveat: "Heavy OBJECTIVE majority (66.9%), political/news tweet skew, and test MIXED F1 = 40.00% (ece=0.0495); uncertainty filter boosts accepted accuracy to 76.10% at 88.97% coverage.",
  },
  {
    task: "Intent Classification",
    dataset: "AmazonScience/massive (ar-SA, CC BY 4.0)",
    splits: "11,165 train / 2,033 val / 2,974 official test (2,690 strictly unseen + 284 train/val norm-key overlaps)",
    leakageGuard: "Exact & normalized utterance deduplication against validation; Phase 09 audit isolates 2,690 clean unseen test rows.",
    caveat: "Saudi-localized MSA corpus rather than native Egyptian dialect; cooking_query has 0 test support (59/60 test classes supported).",
  },
];

export const PIPELINE_RELIABILITY_GAINS = [
  {
    metric: "Phase 03 Dev Token Detection (539 tokens)",
    before: "97.22%",
    after: "99.81%",
    context: "92 authored dev examples (Phase 03 -> Phase 06 v2; tuned benchmark, not independent test)",
  },
  {
    metric: "Phase 03 Dev English Preservation (125 tokens)",
    before: "96.00%",
    after: "100.00%",
    context: "Digraph & plural improvements on authored benchmark",
  },
  {
    metric: "Phase 05 Dev Special Scope False Acceptance (48 items)",
    before: "72.92%",
    after: "0.00%",
    context: "Decoupled ScopeEvaluator on authored OOD/negation set (disclosed dev benchmark)",
  },
  {
    metric: "Fresh Authored Set NFD Offset Errors (64 items)",
    before: "28 errors",
    after: "0 errors",
    context: "NFC offset map aligning tokens strictly to original text code points",
  },
];
