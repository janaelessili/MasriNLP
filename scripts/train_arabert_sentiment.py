"""CLI orchestrator for AraBERTv02-Twitter sentiment pilot, experiments A/B, resume, and evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sentiment.arabert_preprocessing import ID2LABEL, LABEL2ID, normalize_for_arabert_twitter
from src.sentiment.preprocessing import CANONICAL_LABELS
from src.sentiment.transformer_trainer import (
    TrainingExperimentConfig,
    _EncodedSentimentDataset,
    compute_sha256,
    evaluate_sequence_classifier,
    run_training_experiment,
)


def _load_cfg() -> Dict[str, Any]:
    return json.loads((PROJECT_ROOT / "configs" / "sentiment_transformer.json").read_text(encoding="utf-8"))


def _save_experiment_result(results_dir: Path, name: str, data: Dict[str, Any]) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"{name}_summary.json"
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def run_pilot(cfg: Dict[str, Any]) -> int:
    """Bounded 1-epoch pilot comparing standard, inverse-freq, and sqrt-inverse-freq weighting."""
    t_cfg = cfg["training"]
    results_dir = PROJECT_ROOT / cfg["artifacts"]["results_dir"]
    pilot_modes = [
        ("pilot_a_none", "none"),
        ("pilot_b1_sqrt_inverse_freq", "sqrt_inverse_freq"),
        ("pilot_b2_inverse_freq", "inverse_freq"),
    ]
    pilot_results: List[Dict[str, Any]] = []
    for exp_name, wmode in pilot_modes:
        ecfg = TrainingExperimentConfig(
            experiment_name=exp_name,
            weighted_loss_mode=wmode,
            max_epochs=1,
            max_length=int(t_cfg["max_length"]),
            micro_batch_size=int(t_cfg["micro_batch_size"]),
            gradient_accumulation_steps=int(t_cfg["gradient_accumulation_steps"]),
            effective_batch_size=int(t_cfg["effective_batch_size"]),
            learning_rate=float(t_cfg["learning_rate"]),
            weight_decay=float(t_cfg["weight_decay"]),
            max_grad_norm=float(t_cfg["max_grad_norm"]),
            warmup_ratio=float(t_cfg["warmup_ratio"]),
            early_stopping_patience=1,
            seed=int(t_cfg["seed"]),
            fp16=bool(t_cfg["fp16"]),
            gradient_checkpointing=bool(t_cfg["gradient_checkpointing"]),
            base_model_dir=cfg["base_model"]["local_dir"],
            base_model_revision=cfg["base_model"]["revision_sha"],
        )
        res = run_training_experiment(ecfg)
        pilot_results.append(res)

    # Pick recommended Experiment B weighting mode between b1 and b2 strictly on pilot val Macro F1
    b_candidates = [r for r in pilot_results if r["class_weight_mode"] != "none"]
    recommended_b = max(b_candidates, key=lambda r: r["best_val_macro_f1"])["class_weight_mode"]

    summary = {
        "purpose": "Bounded 1-epoch class-imbalance weighting pilot on train.csv -> validation.csv (test split untouched).",
        "recommended_experiment_b_weight_mode": recommended_b,
        "runs": pilot_results,
        "test_split_accessed": False,
    }
    out_path = results_dir / "pilot_weighting_comparison.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== PILOT COMPLETE === Recommended Exp B weight mode: {recommended_b}")
    for r in pilot_results:
        vm = r["best_val_metrics"]
        print(
            f"  {r['experiment_name']:28s} | mode={r['class_weight_mode']:17s} | "
            f"acc={vm['accuracy']:.4f} | bal_acc={vm['balanced_accuracy']:.4f} | macro_f1={vm['macro_f1']:.4f} | "
            f"pos_f1={vm['per_class']['POSITIVE']['f1']:.4f} | mixed_f1={vm['per_class']['MIXED']['f1']:.4f} | "
            f"obj_recall={vm['per_class']['OBJECTIVE']['recall']:.4f}"
        )
    return 0


def _benchmark_latency_and_val(
    checkpoint_dir: Path,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate exported/checkpoint model on ASTD validation in CPU and CUDA, returning latency & errors."""
    val_df = pd.read_csv(PROJECT_ROOT / cfg["data"]["validation_split"], keep_default_na=False)
    val_raw_texts = val_df[cfg["data"]["text_column"]].tolist()
    val_proc = [normalize_for_arabert_twitter(t) for t in val_raw_texts]
    val_labels = [LABEL2ID[lbl] for lbl in val_df[cfg["data"]["label_column"]].tolist()]

    tok = AutoTokenizer.from_pretrained(str(checkpoint_dir), local_files_only=True, use_fast=True)
    enc = tok(val_proc, truncation=True, max_length=int(cfg["training"]["max_length"]), padding=False)
    ds = _EncodedSentimentDataset(enc["input_ids"], enc["attention_mask"], val_labels)
    collator = DataCollatorWithPadding(tokenizer=tok)
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collator)
    criterion = nn.CrossEntropyLoss()

    # CUDA evaluation
    cuda_res: Dict[str, Any] = {}
    if torch.cuda.is_available():
        torch.cuda.init()
        eval_dev = torch.device("cuda:0")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(eval_dev)
        m_cuda = AutoModelForSequenceClassification.from_pretrained(
            str(checkpoint_dir), local_files_only=True, use_safetensors=True, trust_remote_code=False
        ).cuda()
        cuda_res = evaluate_sequence_classifier(m_cuda, loader, torch.device("cuda:0"), criterion, use_amp=False)

        # Single-item CUDA latency over first 50 val items (excluding warmup item)
        m_cuda.eval()
        cuda_single_times: List[float] = []
        with torch.no_grad():
            for i in range(min(50, len(val_proc))):
                item = tok(val_proc[i], truncation=True, max_length=int(cfg["training"]["max_length"]), return_tensors="pt")
                item = {k: v.cuda() for k, v in item.items()}
                t0 = time.perf_counter()
                _ = m_cuda(**item).logits
                torch.cuda.synchronize(0)
                dt = (time.perf_counter() - t0) * 1000.0
                if i >= 2:
                    cuda_single_times.append(dt)
        cuda_res["single_item_mean_latency_ms"] = round(float(np.mean(cuda_single_times)), 3)
        cuda_res["peak_eval_vram_allocated_mib"] = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)
        del m_cuda
        torch.cuda.empty_cache()

    # CPU single-item latency over first 30 val items (keeps total CPU check fast)
    m_cpu = AutoModelForSequenceClassification.from_pretrained(
        str(checkpoint_dir), local_files_only=True, use_safetensors=True, trust_remote_code=False
    ).cpu()
    m_cpu.eval()
    cpu_single_times: List[float] = []
    with torch.no_grad():
        for i in range(min(30, len(val_proc))):
            item = tok(val_proc[i], truncation=True, max_length=int(cfg["training"]["max_length"]), return_tensors="pt")
            t0 = time.perf_counter()
            _ = m_cpu(**item).logits
            dt = (time.perf_counter() - t0) * 1000.0
            if i >= 2:
                cpu_single_times.append(dt)
    cuda_res["cpu_single_item_mean_latency_ms"] = round(float(np.mean(cpu_single_times)), 3)
    del m_cpu

    # Attach raw validation predictions cleanly
    cuda_res["val_df_meta"] = {
        "raw_row_id": val_df["raw_row_id"].tolist(),
        "original_text": val_raw_texts,
        "preprocessed_text": val_proc,
        "has_negation": val_df["has_negation"].tolist(),
        "has_contrast": val_df["has_contrast"].tolist(),
    }
    return cuda_res


def _export_best_and_compare(cfg: Dict[str, Any], exp_a: Dict[str, Any], exp_b: Dict[str, Any]) -> int:
    results_dir = PROJECT_ROOT / cfg["artifacts"]["results_dir"]
    reports_dir = PROJECT_ROOT / cfg["artifacts"]["reports_dir"]
    export_dir = PROJECT_ROOT / cfg["artifacts"]["exported_model_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Select strictly between Experiment A and Experiment B on validation Macro F1
    chosen = max((exp_a, exp_b), key=lambda x: x["best_val_macro_f1"])
    chosen_ckpt = PROJECT_ROOT / chosen["best_checkpoint_dir"]

    # Copy safetensors weights + tokenizer cleanly to models/sentiment/arabert_twitter/
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "config.json",
        "model.safetensors",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.txt",
    ):
        src = chosen_ckpt / fname
        if src.is_file():
            shutil.copy2(src, export_dir / fname)

    eval_detail = _benchmark_latency_and_val(export_dir, cfg)
    y_true = eval_detail.pop("_y_true")
    y_pred = eval_detail.pop("_y_pred")
    probs = eval_detail.pop("_probs")
    meta = eval_detail.pop("val_df_meta")

    artifact_size_bytes = sum(f.stat().st_size for f in export_dir.iterdir() if f.is_file())
    safetensors_bytes = (export_dir / "model.safetensors").stat().st_size

    # Write required metadata into exported directory
    (export_dir / "label_mapping.json").write_text(
        json.dumps(
            {
                "canonical_labels": list(CANONICAL_LABELS),
                "label2id": LABEL2ID,
                "id2label": {str(k): v for k, v in ID2LABEL.items()},
                "astd_neutral_mapped_to": "MIXED",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (export_dir / "preprocessing_config.json").write_text(
        json.dumps(cfg["preprocessing"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (export_dir / "provenance.json").write_text(
        json.dumps(
            {
                "base_model_id": cfg["base_model"]["model_id"],
                "base_model_revision_sha": cfg["base_model"]["revision_sha"],
                "source_provenance_file": f"{cfg['base_model']['local_dir']}/PROVENANCE.json",
                "dataset_source": "ASTD (Nabil et al., EMNLP 2015, GPL-2.0)",
                "selected_experiment": chosen["experiment_name"],
                "best_checkpoint_source": chosen["best_checkpoint_dir"],
                "exported_at_utc": datetime.now(timezone.utc).isoformat(),
                "model_safetensors_sha256": compute_sha256(export_dir / "model.safetensors"),
                "license": "AraBERT Software License Agreement (AUB Mind Lab; see models/pretrained/arabertv02_twitter/LICENSE.arabert)",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (export_dir / "training_manifest.json").write_text(
        json.dumps(chosen, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    val_metrics_clean = {
        **eval_detail,
        "experiment_name": chosen["experiment_name"],
        "best_epoch": chosen["best_epoch"],
        "class_weight_mode": chosen["class_weight_mode"],
        "class_weights_train_only": chosen["class_weights_train_only"],
        "train_duration_s": chosen["train_duration_s"],
        "peak_train_gpu_allocated_mib": chosen["peak_gpu_allocated_mib"],
        "peak_train_gpu_reserved_mib": chosen["peak_gpu_reserved_mib"],
        "total_parameters": chosen["total_parameters"],
        "trainable_parameters": chosen["trainable_parameters"],
        "model_safetensors_mb": round(safetensors_bytes / (1024**2), 2),
        "total_artifact_dir_mb": round(artifact_size_bytes / (1024**2), 2),
        "test_split_accessed": False,
    }
    (export_dir / "validation_metrics.json").write_text(
        json.dumps(val_metrics_clean, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Save full validation predictions and misclassifications for failure analysis
    pred_rows = []
    for i in range(len(y_true)):
        pred_rows.append(
            {
                "val_index": i,
                "raw_row_id": meta["raw_row_id"][i],
                "original_text": meta["original_text"][i],
                "preprocessed_text": meta["preprocessed_text"][i],
                "has_negation": meta["has_negation"][i],
                "has_contrast": meta["has_contrast"][i],
                "true_label": y_true[i],
                "predicted_label": y_pred[i],
                "correct": y_true[i] == y_pred[i],
                "prob_positive": round(float(probs[i][0]), 6),
                "prob_negative": round(float(probs[i][1]), 6),
                "prob_mixed": round(float(probs[i][2]), 6),
                "prob_objective": round(float(probs[i][3]), 6),
                "top_prob": round(float(max(probs[i])), 6),
            }
        )
    pred_df = pd.DataFrame(pred_rows)
    pred_df.to_csv(results_dir / "validation_predictions.csv", index=False, encoding="utf-8")
    pred_df[~pred_df["correct"]].to_csv(results_dir / "validation_misclassifications.csv", index=False, encoding="utf-8")

    # Compare against Phase 04A classical baselines
    classical_cmp = json.loads(
        (PROJECT_ROOT / "results" / "sentiment" / "model_comparison.json").read_text(encoding="utf-8")
    )
    cmp_rows = []
    for cm in classical_cmp["models"]:
        cmp_rows.append(
            {
                "model_key": cm["model_key"],
                "model_name": cm["model_name"],
                "family": "Classical ML",
                "accuracy": cm["accuracy"],
                "balanced_accuracy": cm["balanced_accuracy"],
                "macro_precision": cm["macro_precision"],
                "macro_recall": cm["macro_recall"],
                "macro_f1": cm["macro_f1"],
                "weighted_f1": cm["weighted_f1"],
                "pos_f1": cm["per_class"]["POSITIVE"]["f1"],
                "neg_f1": cm["per_class"]["NEGATIVE"]["f1"],
                "mixed_f1": cm["per_class"]["MIXED"]["f1"],
                "obj_f1": cm["per_class"]["OBJECTIVE"]["f1"],
                "single_latency_ms": cm["val_single_mean_latency_ms"],
                "artifact_size_mb": cm["artifact_size_mb"],
            }
        )
    for exp in (exp_a, exp_b):
        bm = exp["best_val_metrics"]
        is_sel = exp["experiment_name"] == chosen["experiment_name"]
        cmp_rows.append(
            {
                "model_key": exp["experiment_name"],
                "model_name": (
                    f"AraBERTv02-Twitter ({'Std CE' if exp['class_weight_mode'] == 'none' else 'Weighted CE'})"
                ),
                "family": "Transformer",
                "accuracy": bm["accuracy"],
                "balanced_accuracy": bm["balanced_accuracy"],
                "macro_precision": bm["macro_precision"],
                "macro_recall": bm["macro_recall"],
                "macro_f1": bm["macro_f1"],
                "weighted_f1": bm["weighted_f1"],
                "pos_f1": bm["per_class"]["POSITIVE"]["f1"],
                "neg_f1": bm["per_class"]["NEGATIVE"]["f1"],
                "mixed_f1": bm["per_class"]["MIXED"]["f1"],
                "obj_f1": bm["per_class"]["OBJECTIVE"]["f1"],
                "single_latency_ms": (
                    eval_detail["single_item_mean_latency_ms"] if is_sel else bm.get("eval_per_sample_mean_latency_ms")
                ),
                "artifact_size_mb": val_metrics_clean["total_artifact_dir_mb"],
            }
        )
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(results_dir / "model_comparison.csv", index=False, encoding="utf-8")

    # Charts: 1) Training curves A vs B, 2) Confusion matrix comparison (Selected Transformer vs Logistic Regression), 3) Overall model comparison
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for exp, color, label in (
        (exp_a, "#1f77b4", "Exp A: Std CE"),
        (exp_b, "#d62728", f"Exp B: {exp_b['class_weight_mode']}"),
    ):
        hist = exp["history"]
        epochs = [h["epoch"] for h in hist]
        axes[0].plot(epochs, [h["train_loss"] for h in hist], marker="o", linestyle="-", color=color, label=f"{label} Train")
        axes[0].plot(epochs, [h["val_loss"] for h in hist], marker="s", linestyle="--", color=color, label=f"{label} Val")
        axes[1].plot(epochs, [h["val_macro_f1"] for h in hist], marker="o", linestyle="-", color=color, label=f"{label} Macro F1")
        axes[1].plot(epochs, [h["val_mixed_f1"] for h in hist], marker="^", linestyle=":", color=color, label=f"{label} MIXED F1")
    axes[0].set_title("AraBERTv02-Twitter Loss Curves (ASTD)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[1].axhline(0.4378, color="gray", linestyle="--", linewidth=1.2, label="Classical LR Macro F1 (0.4378)")
    axes[1].set_title("Validation Macro F1 & MIXED F1 Progression")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(reports_dir / "training_curves_arabert.png", dpi=180)
    plt.close(fig)

    # Chart 2: Confusion matrices (Exp A vs Exp B vs Classical LR)
    lr_cm = np.array([m for m in classical_cmp["models"] if m["model_key"] == "logistic_regression"][0]["confusion_matrix"])
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    cm_specs = [
        ("Classical LR\n(Macro F1=0.4378)", lr_cm),
        (
            f"AraBERT Exp A ({exp_a['class_weight_mode']})\nMacro F1={exp_a['best_val_metrics']['macro_f1']:.4f}",
            np.array(exp_a["best_val_metrics"]["confusion_matrix"]["matrix"]),
        ),
        (
            f"AraBERT Exp B ({exp_b['class_weight_mode']})\nMacro F1={exp_b['best_val_metrics']['macro_f1']:.4f}",
            np.array(exp_b["best_val_metrics"]["confusion_matrix"]["matrix"]),
        ),
    ]
    for ax, (title, mat) in zip(axes, cm_specs):
        row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1)
        annot = np.empty_like(mat, dtype=object)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                annot[r, c] = f"{mat[r, c]}\n({100.0 * mat[r, c] / row_sums[r, 0]:.1f}%)"
        sns.heatmap(mat, annot=annot, fmt="", cmap="Blues", cbar=False, xticklabels=CANONICAL_LABELS, yticklabels=CANONICAL_LABELS, ax=ax)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    plt.tight_layout()
    fig.savefig(reports_dir / "confusion_matrices_classical_vs_arabert.png", dpi=180)
    plt.close(fig)

    # Chart 3: Classical vs Transformer Bar Comparison
    melted = cmp_df.melt(
        id_vars=["model_name"],
        value_vars=["macro_f1", "balanced_accuracy", "accuracy", "mixed_f1"],
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].replace(
        {
            "macro_f1": "Macro F1",
            "balanced_accuracy": "Balanced Accuracy",
            "accuracy": "Accuracy",
            "mixed_f1": "MIXED F1",
        }
    )
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    sns.barplot(data=melted, x="model_name", y="Score", hue="Metric", ax=ax)
    ax.set_title("Classical Baselines vs. Fine-Tuned AraBERTv02-Twitter (ASTD Validation, n=997)")
    ax.set_xlabel("")
    ax.set_ylim(0, 1.0)
    ax.tick_params(axis="x", rotation=14)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7.5, padding=2)
    plt.tight_layout()
    fig.savefig(reports_dir / "classical_vs_transformer_validation.png", dpi=180)
    plt.close(fig)

    full_summary = {
        "selected_transformer_experiment": chosen["experiment_name"],
        "selected_model_dir": cfg["artifacts"]["exported_model_dir"],
        "replaces_classical_default_policy": chosen["best_val_macro_f1"] > float(cfg["artifacts"]["classical_baseline_macro_f1"]),
        "classical_lr_baseline_macro_f1": float(cfg["artifacts"]["classical_baseline_macro_f1"]),
        "experiment_a": exp_a,
        "experiment_b": exp_b,
        "exported_validation_details": val_metrics_clean,
        "model_comparison_table": cmp_rows,
        "test_split_accessed": False,
    }
    (results_dir / "model_comparison.json").write_text(
        json.dumps(full_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== EXPORT & FULL VALIDATION COMPARISON COMPLETE ===")
    print(cmp_df[["model_key", "accuracy", "balanced_accuracy", "macro_f1", "pos_f1", "neg_f1", "mixed_f1", "obj_f1"]].to_string(index=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate AraBERTv02-Twitter sentiment models (Phase 04B).")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["pilot", "train_a", "train_b", "export_and_compare", "all_experiments"],
    )
    parser.add_argument("--weight-mode-b", default="sqrt_inverse_freq", choices=["sqrt_inverse_freq", "inverse_freq"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-optimizer-steps", type=int, default=None)
    args = parser.parse_args()

    cfg = _load_cfg()
    t_cfg = cfg["training"]
    results_dir = PROJECT_ROOT / cfg["artifacts"]["results_dir"]

    if args.mode == "pilot":
        return run_pilot(cfg)

    def _build_exp(name: str, wmode: str) -> TrainingExperimentConfig:
        return TrainingExperimentConfig(
            experiment_name=name,
            weighted_loss_mode=wmode,
            max_epochs=int(t_cfg["max_epochs"]),
            max_length=int(t_cfg["max_length"]),
            micro_batch_size=int(t_cfg["micro_batch_size"]),
            gradient_accumulation_steps=int(t_cfg["gradient_accumulation_steps"]),
            effective_batch_size=int(t_cfg["effective_batch_size"]),
            learning_rate=float(t_cfg["learning_rate"]),
            weight_decay=float(t_cfg["weight_decay"]),
            max_grad_norm=float(t_cfg["max_grad_norm"]),
            warmup_ratio=float(t_cfg["warmup_ratio"]),
            early_stopping_patience=int(t_cfg["early_stopping_patience"]),
            seed=int(t_cfg["seed"]),
            fp16=bool(t_cfg["fp16"]),
            gradient_checkpointing=bool(t_cfg["gradient_checkpointing"]),
            base_model_dir=cfg["base_model"]["local_dir"],
            base_model_revision=cfg["base_model"]["revision_sha"],
        )

    if args.mode == "train_a":
        res = run_training_experiment(
            _build_exp("exp_a_standard_ce", "none"),
            resume=args.resume,
            max_optimizer_steps=args.max_optimizer_steps,
        )
        _save_experiment_result(results_dir, "exp_a_standard_ce", res)
        return 0

    if args.mode == "train_b":
        res = run_training_experiment(
            _build_exp("exp_b_weighted_ce", args.weight_mode_b),
            resume=args.resume,
            max_optimizer_steps=args.max_optimizer_steps,
        )
        _save_experiment_result(results_dir, "exp_b_weighted_ce", res)
        return 0

    if args.mode == "export_and_compare":
        exp_a = json.loads((results_dir / "exp_a_standard_ce_summary.json").read_text(encoding="utf-8"))
        exp_b = json.loads((results_dir / "exp_b_weighted_ce_summary.json").read_text(encoding="utf-8"))
        return _export_best_and_compare(cfg, exp_a, exp_b)

    # all_experiments
    exp_a = run_training_experiment(_build_exp("exp_a_standard_ce", "none"), resume=args.resume)
    _save_experiment_result(results_dir, "exp_a_standard_ce", exp_a)
    exp_b = run_training_experiment(_build_exp("exp_b_weighted_ce", args.weight_mode_b), resume=args.resume)
    _save_experiment_result(results_dir, "exp_b_weighted_ce", exp_b)
    return _export_best_and_compare(cfg, exp_a, exp_b)


if __name__ == "__main__":
    raise SystemExit(main())
