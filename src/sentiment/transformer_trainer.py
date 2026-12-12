"""Resumable GPU mixed-precision trainer for AraBERTv02-Twitter 4-class sentiment."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from src.sentiment.arabert_preprocessing import ID2LABEL, LABEL2ID, normalize_for_arabert_twitter
from src.sentiment.preprocessing import CANONICAL_LABELS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRUSTED_CHECKPOINTS_ROOT = PROJECT_ROOT / "checkpoints" / "sentiment"
MIN_REQUIRED_FREE_BYTES = 2 * 1024**3  # 2 GiB minimum headroom before checkpoint write


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(
    canonical_labels: Sequence[str],
    mode: str = "none",
) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
    """Compute class weights strictly from training split counts."""
    counts = Counter(canonical_labels)
    total = sum(counts[c] for c in CANONICAL_LABELS)
    num_classes = len(CANONICAL_LABELS)
    if any(counts[c] <= 0 for c in CANONICAL_LABELS):
        raise ValueError(f"All 4 canonical classes must be present in train set; got {dict(counts)}")

    if mode == "none":
        weights_map = {c: 1.0 for c in CANONICAL_LABELS}
        return None, weights_map

    inv = [total / (num_classes * counts[c]) for c in CANONICAL_LABELS]
    if mode == "inverse_freq":
        raw = inv
    elif mode == "sqrt_inverse_freq":
        sq = [math.sqrt(w) for w in inv]
        mean_w = sum(sq) / len(sq)
        raw = [w / mean_w for w in sq]
    else:
        raise ValueError(f"Unsupported class weight mode: {mode!r}")

    weights_map = {c: round(float(w), 6) for c, w in zip(CANONICAL_LABELS, raw)}
    tensor = torch.tensor(raw, dtype=torch.float32)
    return tensor, weights_map


class _EncodedSentimentDataset(Dataset):
    """Pre-tokenized training/validation examples without dynamic leakage."""

    def __init__(self, input_ids: List[List[int]], attention_mask: List[List[int]], labels: List[int]) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


@dataclass(frozen=True)
class TrainingExperimentConfig:
    """Reproducible training configuration checked on checkpoint resume."""

    experiment_name: str
    weighted_loss_mode: str = "none"
    max_epochs: int = 5
    max_length: int = 128
    micro_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    effective_batch_size: int = 32
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.1
    early_stopping_patience: int = 2
    seed: int = 42
    fp16: bool = True
    gradient_checkpointing: bool = False
    base_model_dir: str = "models/pretrained/arabertv02_twitter"
    base_model_revision: str = "0decc2e761667f0aea7aa94546ada5a32a6e5bb8"

    def compatibility_signature(self) -> Dict[str, Any]:
        """Fields that must match exactly when resuming from an existing checkpoint."""
        return {
            "experiment_name": self.experiment_name,
            "weighted_loss_mode": self.weighted_loss_mode,
            "max_length": self.max_length,
            "effective_batch_size": self.effective_batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "warmup_ratio": self.warmup_ratio,
            "seed": self.seed,
            "fp16": self.fp16,
            "base_model_revision": self.base_model_revision,
        }


def _check_disk_space(target_dir: Path, min_bytes: int = MIN_REQUIRED_FREE_BYTES) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    if usage.free < min_bytes:
        raise RuntimeError(
            f"Insufficient disk space at {target_dir}: free={usage.free / (1024**3):.2f} GiB < {min_bytes / (1024**3):.2f} GiB required."
        )
    return int(usage.free)


def _capture_rng_states() -> Dict[str, Any]:
    states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state_all()
    return states


def _restore_rng_states(states: Dict[str, Any]) -> None:
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in states:
        torch.cuda.set_rng_state_all(states["torch_cuda"])


def _atomic_save_checkpoint(
    dest_dir: Path,
    model: nn.Module,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Optional[torch.amp.GradScaler],
    epoch: int,
    next_batch_idx: int,
    global_step: int,
    best_val_macro_f1: float,
    best_epoch: int,
    epochs_without_improvement: int,
    history: List[Dict[str, Any]],
    dataset_hashes: Dict[str, str],
    exp_config: TrainingExperimentConfig,
    val_metrics: Optional[Dict[str, Any]] = None,
    epoch_loss_sum: float = 0.0,
    epoch_sample_count: int = 0,
    prior_elapsed_s: float = 0.0,
) -> Path:
    """Atomically write safetensors model weights and local training state to F:."""
    resolved_dest = dest_dir.resolve()
    try:
        resolved_dest.relative_to(TRUSTED_CHECKPOINTS_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Checkpoint path must live inside {TRUSTED_CHECKPOINTS_ROOT}: {resolved_dest}") from exc

    parent = resolved_dest.parent
    _check_disk_space(parent)
    staging = parent / f".staging_{resolved_dest.name}_{os.getpid()}_{int(time.time() * 1000)}"
    backup = parent / f".backup_{resolved_dest.name}_{os.getpid()}_{int(time.time() * 1000)}"

    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    try:
        model.save_pretrained(str(staging), safe_serialization=True)
        tokenizer.save_pretrained(str(staging))

        state_payload = {
            "epoch": int(epoch),
            "next_batch_idx": int(next_batch_idx),
            "global_step": int(global_step),
            "best_val_macro_f1": float(best_val_macro_f1),
            "best_epoch": int(best_epoch),
            "epochs_without_improvement": int(epochs_without_improvement),
            "history": history,
            "epoch_loss_sum": float(epoch_loss_sum),
            "epoch_sample_count": int(epoch_sample_count),
            "prior_elapsed_s": float(prior_elapsed_s),
            "dataset_hashes": dataset_hashes,
            "config_signature": exp_config.compatibility_signature(),
            "full_config": exp_config.__dict__,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "rng_states": _capture_rng_states(),
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        torch.save(state_payload, staging / "training_state.pt")

        meta_payload = {
            "epoch": int(epoch),
            "next_batch_idx": int(next_batch_idx),
            "global_step": int(global_step),
            "best_val_macro_f1": float(best_val_macro_f1),
            "best_epoch": int(best_epoch),
            "epochs_without_improvement": int(epochs_without_improvement),
            "dataset_hashes": dataset_hashes,
            "config_signature": exp_config.compatibility_signature(),
            "val_metrics": val_metrics,
            "saved_at_utc": state_payload["saved_at_utc"],
            "model_safetensors_sha256": compute_sha256(staging / "model.safetensors"),
        }
        (staging / "checkpoint_meta.json").write_text(
            json.dumps(meta_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Atomic directory swap
        if backup.exists():
            shutil.rmtree(backup)
        if resolved_dest.exists():
            os.replace(resolved_dest, backup)
        os.replace(staging, resolved_dest)
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        return resolved_dest
    except Exception:
        if backup.exists() and not resolved_dest.exists():
            os.replace(backup, resolved_dest)
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise


def evaluate_sequence_classifier(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    use_amp: bool = True,
) -> Dict[str, Any]:
    """Run deterministic validation evaluation returning full 4-class metrics & probabilities."""
    model.eval()
    total_loss = 0.0
    total_count = 0
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    latencies_ms: List[float] = []

    with torch.no_grad():
        for batch in dataloader:
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            t0 = time.perf_counter()
            if use_amp and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(**inputs).logits
            else:
                logits = model(**inputs).logits
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            loss = criterion(logits.float(), labels)
            bs = int(labels.size(0))
            total_loss += float(loss.item()) * bs
            total_count += bs
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.cpu().numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    pred_ids = probs_arr.argmax(axis=1)

    y_true = [ID2LABEL[int(i)] for i in labels_arr]
    y_pred = [ID2LABEL[int(i)] for i in pred_ids]
    label_list = list(CANONICAL_LABELS)

    report = classification_report(y_true, y_pred, labels=label_list, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=label_list)

    return {
        "loss": round(total_loss / max(total_count, 1), 6),
        "num_samples": total_count,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "macro_precision": round(float(precision_score(y_true, y_pred, labels=label_list, average="macro", zero_division=0)), 6),
        "macro_recall": round(float(recall_score(y_true, y_pred, labels=label_list, average="macro", zero_division=0)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=label_list, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=label_list, average="weighted", zero_division=0)), 6),
        "per_class": {
            lbl: {
                "precision": round(float(report[lbl]["precision"]), 6),
                "recall": round(float(report[lbl]["recall"]), 6),
                "f1": round(float(report[lbl]["f1-score"]), 6),
                "support": int(report[lbl]["support"]),
            }
            for lbl in label_list
        },
        "confusion_matrix": {
            "labels": label_list,
            "matrix": cm.tolist(),
        },
        "eval_batch_mean_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "eval_per_sample_mean_latency_ms": round(float(sum(latencies_ms) / max(total_count, 1)), 4),
        "_y_true": y_true,
        "_y_pred": y_pred,
        "_probs": probs_arr.tolist(),
    }


def run_training_experiment(
    exp_config: TrainingExperimentConfig,
    *,
    train_csv: Path = PROJECT_ROOT / "data" / "splits" / "sentiment" / "train.csv",
    val_csv: Path = PROJECT_ROOT / "data" / "splits" / "sentiment" / "validation.csv",
    text_column: str = "original_text",
    label_column: str = "canonical_label",
    checkpoints_root: Path = TRUSTED_CHECKPOINTS_ROOT,
    resume: bool = False,
    max_optimizer_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Train or resume a 4-class AraBERTv02-Twitter sentiment experiment strictly on train & val splits."""
    set_deterministic_seed(exp_config.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Phase 04B AraBERT training.")

    if exp_config.micro_batch_size * exp_config.gradient_accumulation_steps != exp_config.effective_batch_size:
        raise ValueError("micro_batch_size * gradient_accumulation_steps must equal effective_batch_size.")

    torch.cuda.init()
    device = torch.device("cuda:0")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    dataset_hashes = {
        "train_csv_sha256": compute_sha256(train_csv),
        "val_csv_sha256": compute_sha256(val_csv),
    }

    train_df = pd.read_csv(train_csv, keep_default_na=False)
    val_df = pd.read_csv(val_csv, keep_default_na=False)
    train_raw_labels = train_df[label_column].tolist()
    val_raw_labels = val_df[label_column].tolist()

    class_weight_tensor, class_weight_map = compute_class_weights(
        train_raw_labels, mode=exp_config.weighted_loss_mode
    )

    exp_dir = (checkpoints_root / exp_config.experiment_name).resolve()
    latest_dir = exp_dir / "latest"
    best_dir = exp_dir / "best"

    base_dir = (PROJECT_ROOT / exp_config.base_model_dir).resolve()
    tokenizer_src = latest_dir if (resume and latest_dir.is_dir()) else base_dir
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_src), local_files_only=True, use_fast=True)

    train_proc = [normalize_for_arabert_twitter(t) for t in train_df[text_column].tolist()]
    val_proc = [normalize_for_arabert_twitter(t) for t in val_df[text_column].tolist()]

    train_enc = tokenizer(train_proc, truncation=True, max_length=exp_config.max_length, padding=False)
    val_enc = tokenizer(val_proc, truncation=True, max_length=exp_config.max_length, padding=False)

    train_ds = _EncodedSentimentDataset(
        train_enc["input_ids"],
        train_enc["attention_mask"],
        [LABEL2ID[lbl] for lbl in train_raw_labels],
    )
    val_ds = _EncodedSentimentDataset(
        val_enc["input_ids"],
        val_enc["attention_mask"],
        [LABEL2ID[lbl] for lbl in val_raw_labels],
    )
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collator)

    batches_per_epoch = math.ceil(len(train_ds) / exp_config.micro_batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / exp_config.gradient_accumulation_steps)
    total_optimizer_steps = steps_per_epoch * exp_config.max_epochs
    warmup_steps = int(round(total_optimizer_steps * exp_config.warmup_ratio))

    if resume:
        if not (latest_dir / "training_state.pt").is_file() or not (latest_dir / "model.safetensors").is_file():
            raise FileNotFoundError(f"Cannot resume: missing checkpoint artifacts in {latest_dir}")
        # Validate checkpoint path is strictly inside local trusted checkpoints root
        latest_dir.resolve().relative_to(TRUSTED_CHECKPOINTS_ROOT.resolve())
        # Locally produced optimizer/scheduler/RNG state paired with safetensors model weights
        state = torch.load(latest_dir / "training_state.pt", map_location="cpu", weights_only=False)
        if state.get("dataset_hashes") != dataset_hashes:
            raise ValueError(
                f"Dataset hash mismatch on resume! Checkpoint={state.get('dataset_hashes')}, current={dataset_hashes}"
            )
        if state.get("config_signature") != exp_config.compatibility_signature():
            raise ValueError(
                f"Training config mismatch on resume! Checkpoint={state.get('config_signature')}, current={exp_config.compatibility_signature()}"
            )
        model = AutoModelForSequenceClassification.from_pretrained(
            str(latest_dir),
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
        ).to(device)
    else:
        state = None
        model = AutoModelForSequenceClassification.from_pretrained(
            str(base_dir),
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            num_labels=len(CANONICAL_LABELS),
            label2id=LABEL2ID,
            id2label={str(k): v for k, v in ID2LABEL.items()},
        ).to(device)

    if exp_config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    grouped_params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": exp_config.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=exp_config.learning_rate)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_optimizer_steps
    )
    scaler = torch.amp.GradScaler("cuda") if exp_config.fp16 else None

    if class_weight_tensor is not None:
        train_criterion = nn.CrossEntropyLoss(weight=class_weight_tensor.to(device))
    else:
        train_criterion = nn.CrossEntropyLoss()
    # Never apply weighting to validation evaluation loss comparison across experiments
    unweighted_val_criterion = nn.CrossEntropyLoss()

    if state is not None:
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if scaler is not None and state.get("scaler_state_dict") is not None:
            scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch = int(state["epoch"])
        resume_batch_idx = int(state["next_batch_idx"])
        global_step = int(state["global_step"])
        best_val_macro_f1 = float(state["best_val_macro_f1"])
        best_epoch = int(state["best_epoch"])
        epochs_without_improvement = int(state["epochs_without_improvement"])
        history: List[Dict[str, Any]] = list(state["history"])
        carry_epoch_loss_sum = float(state.get("epoch_loss_sum", 0.0))
        carry_epoch_sample_count = int(state.get("epoch_sample_count", 0))
        prior_elapsed_s = float(state.get("prior_elapsed_s", 0.0))
        _restore_rng_states(state["rng_states"])
        resumed_from_checkpoint = True
        resume_start_step = global_step
    else:
        start_epoch = 1
        resume_batch_idx = 0
        global_step = 0
        best_val_macro_f1 = -1.0
        best_epoch = 0
        epochs_without_improvement = 0
        history = []
        carry_epoch_loss_sum = 0.0
        carry_epoch_sample_count = 0
        prior_elapsed_s = 0.0
        resumed_from_checkpoint = False
        resume_start_step = 0

    train_wall_start = time.perf_counter()
    stopped_early = False
    paused_at_step_cap = False

    for epoch in range(start_epoch, exp_config.max_epochs + 1):
        # Build deterministic permutation solely from (seed, epoch) so resumes match identically
        epoch_rng = np.random.Generator(np.random.PCG64(exp_config.seed + epoch))
        perm = epoch_rng.permutation(len(train_ds)).tolist()
        skip_samples = (resume_batch_idx * exp_config.micro_batch_size) if (epoch == start_epoch) else 0
        active_indices = perm[skip_samples:]
        initial_batch_idx = resume_batch_idx if (epoch == start_epoch) else 0
        resume_batch_idx = 0

        if not active_indices:
            # Already completed all batches in this epoch; proceed to next epoch
            continue

        epoch_loader = DataLoader(
            Subset(train_ds, active_indices),
            batch_size=exp_config.micro_batch_size,
            shuffle=False,
            collate_fn=collator,
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss_sum = carry_epoch_loss_sum
        epoch_sample_count = carry_epoch_sample_count
        carry_epoch_loss_sum = 0.0
        carry_epoch_sample_count = 0
        epoch_t0 = time.perf_counter()

        accum_window = exp_config.gradient_accumulation_steps
        pending_in_window = 0

        for offset_idx, batch in enumerate(epoch_loader):
            cur_batch_idx = initial_batch_idx + offset_idx
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            is_last_batch = (cur_batch_idx + 1) == batches_per_epoch
            remaining_batches = batches_per_epoch - (cur_batch_idx - pending_in_window)
            cur_accum_target = min(accum_window, remaining_batches)

            if exp_config.fp16 and scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(**inputs).logits
                    raw_loss = train_criterion(logits, labels)
                loss = raw_loss / cur_accum_target
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss at epoch {epoch}, batch {cur_batch_idx}: {raw_loss.item()}")
                scaler.scale(loss).backward()
            else:
                logits = model(**inputs).logits
                raw_loss = train_criterion(logits, labels)
                loss = raw_loss / cur_accum_target
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss at epoch {epoch}, batch {cur_batch_idx}: {raw_loss.item()}")
                loss.backward()

            bs = int(labels.size(0))
            epoch_loss_sum += float(raw_loss.item()) * bs
            epoch_sample_count += bs
            pending_in_window += 1

            if pending_in_window == cur_accum_target or is_last_batch:
                if exp_config.fp16 and scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), exp_config.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), exp_config.max_grad_norm)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                pending_in_window = 0

                if max_optimizer_steps is not None and global_step >= max_optimizer_steps:
                    next_epoch = epoch + 1 if is_last_batch else epoch
                    next_b = 0 if is_last_batch else (cur_batch_idx + 1)
                    _atomic_save_checkpoint(
                        latest_dir,
                        model,
                        tokenizer,
                        optimizer,
                        scheduler,
                        scaler,
                        epoch=next_epoch,
                        next_batch_idx=next_b,
                        global_step=global_step,
                        best_val_macro_f1=best_val_macro_f1,
                        best_epoch=best_epoch,
                        epochs_without_improvement=epochs_without_improvement,
                        history=history,
                        dataset_hashes=dataset_hashes,
                        exp_config=exp_config,
                        epoch_loss_sum=epoch_loss_sum,
                        epoch_sample_count=epoch_sample_count,
                        prior_elapsed_s=prior_elapsed_s + (time.perf_counter() - train_wall_start),
                    )
                    paused_at_step_cap = True
                    break

        if paused_at_step_cap:
            break

        epoch_duration_s = time.perf_counter() - epoch_t0
        train_loss_epoch = epoch_loss_sum / max(epoch_sample_count, 1)

        val_res = evaluate_sequence_classifier(
            model, val_loader, device, unweighted_val_criterion, use_amp=exp_config.fp16
        )
        # Compact metrics for history (omit raw prediction arrays)
        val_summary = {k: v for k, v in val_res.items() if not k.startswith("_")}
        epoch_record = {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "train_loss": round(float(train_loss_epoch), 6),
            "val_loss": val_summary["loss"],
            "val_accuracy": val_summary["accuracy"],
            "val_balanced_accuracy": val_summary["balanced_accuracy"],
            "val_macro_f1": val_summary["macro_f1"],
            "val_weighted_f1": val_summary["weighted_f1"],
            "val_pos_f1": val_summary["per_class"]["POSITIVE"]["f1"],
            "val_neg_f1": val_summary["per_class"]["NEGATIVE"]["f1"],
            "val_mixed_f1": val_summary["per_class"]["MIXED"]["f1"],
            "val_obj_f1": val_summary["per_class"]["OBJECTIVE"]["f1"],
            "val_mixed_recall": val_summary["per_class"]["MIXED"]["recall"],
            "epoch_duration_s": round(float(epoch_duration_s), 2),
            "lr_end": float(scheduler.get_last_lr()[0]),
        }
        history.append(epoch_record)

        is_best = val_summary["macro_f1"] > best_val_macro_f1 + 1e-6
        if is_best:
            best_val_macro_f1 = float(val_summary["macro_f1"])
            best_epoch = int(epoch)
            epochs_without_improvement = 0
            _atomic_save_checkpoint(
                best_dir,
                model,
                tokenizer,
                optimizer,
                scheduler,
                scaler,
                epoch=epoch + 1,
                next_batch_idx=0,
                global_step=global_step,
                best_val_macro_f1=best_val_macro_f1,
                best_epoch=best_epoch,
                epochs_without_improvement=epochs_without_improvement,
                history=history,
                dataset_hashes=dataset_hashes,
                exp_config=exp_config,
                val_metrics=val_summary,
                prior_elapsed_s=prior_elapsed_s + (time.perf_counter() - train_wall_start),
            )
        else:
            epochs_without_improvement += 1

        _atomic_save_checkpoint(
            latest_dir,
            model,
            tokenizer,
            optimizer,
            scheduler,
            scaler,
            epoch=epoch + 1,
            next_batch_idx=0,
            global_step=global_step,
            best_val_macro_f1=best_val_macro_f1,
            best_epoch=best_epoch,
            epochs_without_improvement=epochs_without_improvement,
            history=history,
            dataset_hashes=dataset_hashes,
            exp_config=exp_config,
            val_metrics=val_summary,
            prior_elapsed_s=prior_elapsed_s + (time.perf_counter() - train_wall_start),
        )

        print(
            f"[{exp_config.experiment_name}] Epoch {epoch}/{exp_config.max_epochs} | step={global_step} | "
            f"train_loss={train_loss_epoch:.4f} | val_loss={val_summary['loss']:.4f} | "
            f"acc={val_summary['accuracy']:.4f} | macro_f1={val_summary['macro_f1']:.4f} | "
            f"mixed_f1={val_summary['per_class']['MIXED']['f1']:.4f} | best={best_val_macro_f1:.4f}@ep{best_epoch} | "
            f"{epoch_duration_s:.1f}s",
            flush=True,
        )

        if epochs_without_improvement >= exp_config.early_stopping_patience:
            stopped_early = True
            print(
                f"[{exp_config.experiment_name}] Early stopping triggered after {epoch} epochs (patience={exp_config.early_stopping_patience}).",
                flush=True,
            )
            break

    total_duration_s = prior_elapsed_s + (time.perf_counter() - train_wall_start)
    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
    peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024**2)

    # Free GPU memory cleanly
    logits = raw_loss = loss = labels = inputs = batch = None
    del model, optimizer, scheduler, scaler, train_criterion, unweighted_val_criterion
    gc.collect()
    torch.cuda.empty_cache()

    best_meta = {}
    if (best_dir / "checkpoint_meta.json").is_file():
        best_meta = json.loads((best_dir / "checkpoint_meta.json").read_text(encoding="utf-8"))

    summary = {
        "experiment_name": exp_config.experiment_name,
        "status": "paused_at_step_cap" if paused_at_step_cap else "completed",
        "resumed_from_checkpoint": resumed_from_checkpoint,
        "resume_start_step": resume_start_step,
        "final_global_step": global_step,
        "stopped_early": stopped_early,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_macro_f1, 6),
        "best_val_metrics": best_meta.get("val_metrics"),
        "class_weight_mode": exp_config.weighted_loss_mode,
        "class_weights_train_only": class_weight_map,
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "train_duration_s": round(total_duration_s, 2),
        "peak_gpu_allocated_mib": round(peak_alloc_mib, 2),
        "peak_gpu_reserved_mib": round(peak_res_mib, 2),
        "dataset_hashes": dataset_hashes,
        "config": exp_config.__dict__,
        "history": history,
        "latest_checkpoint_dir": str(latest_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "best_checkpoint_dir": str(best_dir.relative_to(PROJECT_ROOT)).replace("\\", "/") if best_dir.exists() else None,
        "test_split_accessed": False,
    }
    return summary
