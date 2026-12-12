"""Resumable GPU mixed-precision trainer for 60-class AraBERTv02-Twitter MASSIVE intent classification."""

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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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

from src.intent.preprocessing import normalize_for_intent_arabert
from src.intent.taxonomy import (
    ID_TO_INTENT,
    INTENT_TO_ID,
    MASSIVE_INTENTS,
    MASSIVE_SCENARIOS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRUSTED_CHECKPOINTS_ROOT = PROJECT_ROOT / "checkpoints" / "intent"
MIN_REQUIRED_FREE_BYTES = 2 * 1024**3  # 2 GiB headroom check before checkpoint writes


def compute_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a local file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, CPU PyTorch, and CUDA RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_intent_class_weights(
    intent_ids: Sequence[int],
    mode: str = "none",
    max_weight_cap: float = 4.0,
) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
    """Compute class weights over 60 intents strictly from training split counts."""
    num_classes = len(MASSIVE_INTENTS)
    counts = Counter(int(i) for i in intent_ids)
    total = sum(counts.values())
    if mode == "none":
        return None, {MASSIVE_INTENTS[i]: 1.0 for i in range(num_classes)}

    raw: List[float] = []
    for i in range(num_classes):
        cnt = max(counts.get(i, 1), 1)
        inv = total / (num_classes * cnt)
        if mode == "sqrt_inverse_freq":
            w = min(math.sqrt(inv), max_weight_cap)
        elif mode == "inverse_freq":
            w = min(inv, max_weight_cap)
        else:
            raise ValueError(f"Unsupported weighted_loss_mode: {mode!r}")
        raw.append(w)

    mean_w = sum(raw) / len(raw)
    norm_weights = [w / mean_w for w in raw]
    w_map = {MASSIVE_INTENTS[i]: round(float(w), 6) for i, w in enumerate(norm_weights)}
    return torch.tensor(norm_weights, dtype=torch.float32), w_map


class _EncodedIntentDataset(Dataset):
    """Pre-tokenized train/val utterances without dynamic validation leakage."""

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
class IntentTrainingConfig:
    """Reproducible training configuration verified on resume."""

    experiment_name: str
    weighted_loss_mode: str = "none"
    max_epochs: int = 5
    max_length: int = 96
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
            f"Insufficient disk space at {target_dir}: free={usage.free / (1024**3):.2f} GiB < {min_bytes / (1024**3):.2f} GiB."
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
    exp_config: IntentTrainingConfig,
    val_metrics: Optional[Dict[str, Any]] = None,
    epoch_loss_sum: float = 0.0,
    epoch_sample_count: int = 0,
    prior_elapsed_s: float = 0.0,
) -> Path:
    """Atomically write safetensors model weights and local optimizer/scheduler/RNG checkpoint."""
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

        saved_at = datetime.now(timezone.utc).isoformat()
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
            "saved_at_utc": saved_at,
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
            "saved_at_utc": saved_at,
            "model_safetensors_sha256": compute_sha256(staging / "model.safetensors"),
        }
        (staging / "checkpoint_meta.json").write_text(
            json.dumps(meta_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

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


def evaluate_intent_classifier(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    val_scenarios: Sequence[str],
    use_amp: bool = True,
) -> Dict[str, Any]:
    """Run deterministic 60-intent validation returning full per-intent, per-scenario, and Top-3 metrics."""
    model.eval()
    total_loss = 0.0
    total_count = 0
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    batch_latencies_ms: List[float] = []

    with torch.no_grad():
        for batch in dataloader:
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            t0 = time.perf_counter()
            if use_amp and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(**inputs).logits
                    loss = criterion(logits.float(), labels)
            else:
                logits = model(**inputs).logits
                loss = criterion(logits.float(), labels)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            batch_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            bs = int(labels.size(0))
            total_loss += float(loss.item()) * bs
            total_count += bs
            all_probs.append(probs)
            all_labels.append(labels.cpu().numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    y_pred = np.argmax(probs_arr, axis=1)

    all_ids = list(range(len(MASSIVE_INTENTS)))
    present_ids = sorted(np.unique(y_true).tolist())

    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, labels=present_ids, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, labels=present_ids, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=present_ids, average="macro", zero_division=0))
    macro_f1_all60 = float(f1_score(y_true, y_pred, labels=all_ids, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=all_ids, average="weighted", zero_division=0))

    top3 = np.argsort(-probs_arr, axis=1)[:, :3]
    top3_acc = float(np.mean([yt in row for yt, row in zip(y_true, top3)]))

    rep = classification_report(
        y_true,
        y_pred,
        labels=all_ids,
        target_names=list(MASSIVE_INTENTS),
        output_dict=True,
        zero_division=0,
    )
    per_intent = {
        intent: {
            "precision": round(float(rep[intent]["precision"]), 6),
            "recall": round(float(rep[intent]["recall"]), 6),
            "f1": round(float(rep[intent]["f1-score"]), 6),
            "support": int(rep[intent]["support"]),
        }
        for intent in MASSIVE_INTENTS
    }

    scen_arr = np.asarray(list(val_scenarios))
    per_scenario: Dict[str, Dict[str, Any]] = {}
    for scen in MASSIVE_SCENARIOS:
        mask = scen_arr == scen
        if int(mask.sum()) == 0:
            continue
        sy_t = y_true[mask]
        sy_p = y_pred[mask]
        per_scenario[scen] = {
            "support": int(mask.sum()),
            "intent_accuracy": round(float(accuracy_score(sy_t, sy_p)), 6),
            "macro_f1_within_scenario": round(float(f1_score(sy_t, sy_p, average="macro", zero_division=0)), 6),
        }

    cm = confusion_matrix(y_true, y_pred, labels=all_ids)
    confused_pairs: List[Dict[str, Any]] = []
    for i in range(len(all_ids)):
        for j in range(len(all_ids)):
            if i != j and cm[i, j] > 0:
                confused_pairs.append(
                    {
                        "true_intent": ID_TO_INTENT[i],
                        "pred_intent": ID_TO_INTENT[j],
                        "count": int(cm[i, j]),
                    }
                )
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)

    return {
        "loss": round(total_loss / max(total_count, 1), 6),
        "num_samples": int(total_count),
        "present_val_classes": int(len(present_ids)),
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bacc, 6),
        "macro_precision": round(macro_p, 6),
        "macro_recall": round(macro_r, 6),
        "macro_f1": round(macro_f1, 6),
        "macro_f1_all_60": round(macro_f1_all60, 6),
        "weighted_f1": round(weighted_f1, 6),
        "top3_accuracy": round(top3_acc, 6),
        "per_intent": per_intent,
        "per_scenario": per_scenario,
        "top_confused_pairs": confused_pairs[:15],
        "confusion_matrix": cm.tolist(),
        "eval_batch_mean_latency_ms": round(float(np.mean(batch_latencies_ms)), 3),
        "eval_per_sample_mean_latency_ms": round(float(np.sum(batch_latencies_ms)) / max(total_count, 1), 4),
        "probs": probs_arr,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def _strip_eval_arrays(metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in metrics.items() if k not in {"probs", "y_true", "y_pred"}}


def run_intent_training_experiment(
    exp_config: IntentTrainingConfig,
    *,
    train_csv: Path,
    val_csv: Path,
    checkpoints_root: Path = TRUSTED_CHECKPOINTS_ROOT,
    resume: bool = False,
    max_optimizer_steps_stop: Optional[int] = None,
    checkpoint_every_steps: int = 175,
    on_checkpoint_saved: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Train or atomically resume an AraBERT 60-class intent classification experiment."""
    set_deterministic_seed(exp_config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GPU CUDA device required for AraBERT intent training.")

    base_dir = (PROJECT_ROOT / exp_config.base_model_dir).resolve()
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True, use_fast=True)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    dataset_hashes = {
        "train_csv_sha256": compute_sha256(train_csv),
        "val_csv_sha256": compute_sha256(val_csv),
    }

    train_texts = [normalize_for_intent_arabert(str(t)) for t in train_df["original_text"].tolist()]
    val_texts = [normalize_for_intent_arabert(str(t)) for t in val_df["original_text"].tolist()]
    train_labels = [int(i) for i in train_df["intent_id"].tolist()]
    val_labels = [int(i) for i in val_df["intent_id"].tolist()]
    val_scenarios = val_df["scenario"].astype(str).tolist()

    train_enc = tokenizer(train_texts, truncation=True, max_length=exp_config.max_length)
    val_enc = tokenizer(val_texts, truncation=True, max_length=exp_config.max_length)

    train_ds = _EncodedIntentDataset(train_enc["input_ids"], train_enc["attention_mask"], train_labels)
    val_ds = _EncodedIntentDataset(val_enc["input_ids"], val_enc["attention_mask"], val_labels)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collator, num_workers=0)

    class_weight_tensor, class_weights_map = compute_intent_class_weights(train_labels, exp_config.weighted_loss_mode)
    val_criterion = nn.CrossEntropyLoss(
        weight=class_weight_tensor.to(device) if class_weight_tensor is not None else None
    )

    exp_dir = checkpoints_root / exp_config.experiment_name
    latest_dir = exp_dir / "latest"
    best_dir = exp_dir / "best"

    id2label = {i: name for i, name in enumerate(MASSIVE_INTENTS)}
    label2id = dict(INTENT_TO_ID)

    # Fresh init vs verified resume
    resumed_from_checkpoint = False
    resume_start_step = 0
    if resume and (latest_dir / "training_state.pt").is_file():
        meta = json.loads((latest_dir / "checkpoint_meta.json").read_text(encoding="utf-8"))
        if meta["dataset_hashes"] != dataset_hashes:
            raise RuntimeError("Dataset SHA-256 mismatch on resume! Refusing stale checkpoint.")
        if meta["config_signature"] != exp_config.compatibility_signature():
            raise RuntimeError("Config signature mismatch on resume! Refusing incompatible checkpoint.")

        state = torch.load(latest_dir / "training_state.pt", map_location="cpu", weights_only=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(latest_dir),
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
        ).to(device)
        resumed_from_checkpoint = True
        start_epoch = int(state["epoch"])
        start_batch_idx = int(state["next_batch_idx"])
        global_step = int(state["global_step"])
        resume_start_step = global_step
        best_val_macro_f1 = float(state["best_val_macro_f1"])
        best_epoch = int(state["best_epoch"])
        epochs_without_improvement = int(state["epochs_without_improvement"])
        history: List[Dict[str, Any]] = list(state["history"])
        epoch_loss_sum = float(state["epoch_loss_sum"])
        epoch_sample_count = int(state["epoch_sample_count"])
        prior_elapsed_s = float(state["prior_elapsed_s"])
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            str(base_dir),
            num_labels=len(MASSIVE_INTENTS),
            id2label=id2label,
            label2id=label2id,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
        ).to(device)
        state = None
        start_epoch = 1
        start_batch_idx = 0
        global_step = 0
        best_val_macro_f1 = -1.0
        best_epoch = 0
        epochs_without_improvement = 0
        history = []
        epoch_loss_sum = 0.0
        epoch_sample_count = 0
        prior_elapsed_s = 0.0

    if exp_config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Exact optimizer steps matching epoch count
    micro_batches_per_epoch = math.ceil(len(train_ds) / exp_config.micro_batch_size)
    steps_per_epoch = math.ceil(micro_batches_per_epoch / exp_config.gradient_accumulation_steps)
    total_steps = steps_per_epoch * exp_config.max_epochs
    warmup_steps = int(total_steps * exp_config.warmup_ratio)

    no_decay = {"bias", "LayerNorm.weight", "LayerNorm.bias"}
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
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda") if exp_config.fp16 else None

    if resumed_from_checkpoint and state is not None:
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if scaler is not None and state.get("scaler_state_dict") is not None:
            scaler.load_state_dict(state["scaler_state_dict"])
        _restore_rng_states(state["rng_states"])

    torch.cuda.reset_peak_memory_stats(device)
    t_run_start = time.perf_counter()
    stopped_early = False
    interrupted_at_step = False
    best_val_metrics: Optional[Dict[str, Any]] = None
    if (best_dir / "checkpoint_meta.json").is_file():
        best_val_metrics = json.loads((best_dir / "checkpoint_meta.json").read_text(encoding="utf-8")).get("val_metrics")

    for epoch in range(start_epoch, exp_config.max_epochs + 1):
        # Skip already-completed epochs if resumed after final epoch
        if epoch > exp_config.max_epochs:
            break
        t_ep0 = time.perf_counter()
        perm_rng = np.random.default_rng(exp_config.seed + epoch)
        perm_indices = perm_rng.permutation(len(train_ds)).tolist()
        ep_batches_total = math.ceil(len(train_ds) / exp_config.micro_batch_size)

        batch_start = start_batch_idx if (resumed_from_checkpoint and epoch == start_epoch) else 0
        start_batch_idx = 0  # Reset for subsequent epochs

        if batch_start == 0:
            epoch_loss_sum = 0.0
            epoch_sample_count = 0

        model.train()
        optimizer.zero_grad(set_to_none=True)

        for b_idx in range(batch_start, ep_batches_total):
            s_idx = b_idx * exp_config.micro_batch_size
            e_idx = min(s_idx + exp_config.micro_batch_size, len(perm_indices))
            sub = Subset(train_ds, perm_indices[s_idx:e_idx])
            batch = collator([sub[i] for i in range(len(sub))])
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}

            if exp_config.fp16 and scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(**inputs).logits
                    loss = val_criterion(logits.float(), labels)
            else:
                logits = model(**inputs).logits
                loss = val_criterion(logits.float(), labels)

            bs = int(labels.size(0))
            epoch_loss_sum += float(loss.item()) * bs
            epoch_sample_count += bs

            is_last_batch_of_epoch = (b_idx + 1) == ep_batches_total
            accum_denom = exp_config.gradient_accumulation_steps if not is_last_batch_of_epoch else (
                ((b_idx % exp_config.gradient_accumulation_steps) + 1)
            )
            scaled_loss = loss / accum_denom

            if exp_config.fp16 and scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            should_step = ((b_idx + 1) % exp_config.gradient_accumulation_steps == 0) or is_last_batch_of_epoch
            if should_step:
                if exp_config.fp16 and scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), exp_config.max_grad_norm)
                if exp_config.fp16 and scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                # Bounded interruption hook OR periodic intra-epoch atomic checkpoint
                elapsed_so_far = prior_elapsed_s + (time.perf_counter() - t_run_start)
                if max_optimizer_steps_stop is not None and global_step >= max_optimizer_steps_stop:
                    saved_ckpt = _atomic_save_checkpoint(
                        dest_dir=latest_dir,
                        model=model,
                        tokenizer=tokenizer,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        epoch=epoch if not is_last_batch_of_epoch else epoch + 1,
                        next_batch_idx=0 if is_last_batch_of_epoch else (b_idx + 1),
                        global_step=global_step,
                        best_val_macro_f1=best_val_macro_f1,
                        best_epoch=best_epoch,
                        epochs_without_improvement=epochs_without_improvement,
                        history=history,
                        dataset_hashes=dataset_hashes,
                        exp_config=exp_config,
                        val_metrics=best_val_metrics,
                        epoch_loss_sum=0.0 if is_last_batch_of_epoch else epoch_loss_sum,
                        epoch_sample_count=0 if is_last_batch_of_epoch else epoch_sample_count,
                        prior_elapsed_s=elapsed_so_far,
                    )
                    if on_checkpoint_saved is not None:
                        on_checkpoint_saved(
                            {
                                "event": "paused_at_step",
                                "experiment": exp_config.experiment_name,
                                "epoch": epoch,
                                "global_step": global_step,
                                "checkpoint_dir": str(saved_ckpt.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                                "best_val_macro_f1": best_val_macro_f1,
                            }
                        )
                    interrupted_at_step = True
                    break

                if checkpoint_every_steps > 0 and (global_step % checkpoint_every_steps == 0) and not is_last_batch_of_epoch:
                    saved_ckpt = _atomic_save_checkpoint(
                        dest_dir=latest_dir,
                        model=model,
                        tokenizer=tokenizer,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        epoch=epoch,
                        next_batch_idx=b_idx + 1,
                        global_step=global_step,
                        best_val_macro_f1=best_val_macro_f1,
                        best_epoch=best_epoch,
                        epochs_without_improvement=epochs_without_improvement,
                        history=history,
                        dataset_hashes=dataset_hashes,
                        exp_config=exp_config,
                        val_metrics=best_val_metrics,
                        epoch_loss_sum=epoch_loss_sum,
                        epoch_sample_count=epoch_sample_count,
                        prior_elapsed_s=elapsed_so_far,
                    )
                    if on_checkpoint_saved is not None:
                        on_checkpoint_saved(
                            {
                                "event": "intra_epoch_checkpoint",
                                "experiment": exp_config.experiment_name,
                                "epoch": epoch,
                                "global_step": global_step,
                                "checkpoint_dir": str(saved_ckpt.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                                "best_val_macro_f1": best_val_macro_f1,
                            }
                        )

        if interrupted_at_step:
            break

        # End-of-epoch validation
        eval_res = evaluate_intent_classifier(model, val_loader, device, val_criterion, val_scenarios, use_amp=exp_config.fp16)
        clean_val = _strip_eval_arrays(eval_res)
        train_loss_avg = epoch_loss_sum / max(epoch_sample_count, 1)
        ep_dur = time.perf_counter() - t_ep0
        lr_end = float(scheduler.get_last_lr()[0])

        ep_rec = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": round(train_loss_avg, 6),
            "val_loss": clean_val["loss"],
            "val_accuracy": clean_val["accuracy"],
            "val_balanced_accuracy": clean_val["balanced_accuracy"],
            "val_macro_f1": clean_val["macro_f1"],
            "val_macro_f1_all_60": clean_val["macro_f1_all_60"],
            "val_weighted_f1": clean_val["weighted_f1"],
            "val_top3_accuracy": clean_val["top3_accuracy"],
            "epoch_duration_s": round(ep_dur, 2),
            "lr_end": lr_end,
        }
        history.append(ep_rec)

        val_f1 = float(clean_val["macro_f1"])
        if val_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            best_val_metrics = clean_val
            _atomic_save_checkpoint(
                dest_dir=best_dir,
                model=model,
                tokenizer=tokenizer,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch + 1,
                next_batch_idx=0,
                global_step=global_step,
                best_val_macro_f1=best_val_macro_f1,
                best_epoch=best_epoch,
                epochs_without_improvement=epochs_without_improvement,
                history=history,
                dataset_hashes=dataset_hashes,
                exp_config=exp_config,
                val_metrics=clean_val,
                epoch_loss_sum=0.0,
                epoch_sample_count=0,
                prior_elapsed_s=prior_elapsed_s + (time.perf_counter() - t_run_start),
            )
        else:
            epochs_without_improvement += 1

        saved_latest = _atomic_save_checkpoint(
            dest_dir=latest_dir,
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch + 1,
            next_batch_idx=0,
            global_step=global_step,
            best_val_macro_f1=best_val_macro_f1,
            best_epoch=best_epoch,
            epochs_without_improvement=epochs_without_improvement,
            history=history,
            dataset_hashes=dataset_hashes,
            exp_config=exp_config,
            val_metrics=clean_val,
            epoch_loss_sum=0.0,
            epoch_sample_count=0,
            prior_elapsed_s=prior_elapsed_s + (time.perf_counter() - t_run_start),
        )
        print(
            f"[{exp_config.experiment_name}] Ep {epoch}/{exp_config.max_epochs} step={global_step} "
            f"train_loss={train_loss_avg:.4f} val_loss={clean_val['loss']:.4f} "
            f"val_acc={clean_val['accuracy']:.4f} val_macro_f1={val_f1:.4f} top3={clean_val['top3_accuracy']:.4f} "
            f"(best={best_val_macro_f1:.4f} @ Ep {best_epoch}) [{ep_dur:.1f}s]",
            flush=True,
        )
        if on_checkpoint_saved is not None:
            on_checkpoint_saved(
                {
                    "event": "epoch_complete",
                    "experiment": exp_config.experiment_name,
                    "epoch": epoch,
                    "global_step": global_step,
                    "checkpoint_dir": str(saved_latest.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "best_val_macro_f1": best_val_macro_f1,
                    "best_epoch": best_epoch,
                    "val_accuracy": clean_val["accuracy"],
                    "val_macro_f1": val_f1,
                }
            )

        if epochs_without_improvement >= exp_config.early_stopping_patience:
            stopped_early = True
            print(f"[{exp_config.experiment_name}] Early stopping triggered at epoch {epoch} (patience={exp_config.early_stopping_patience}).", flush=True)
            break

    total_duration_s = round(prior_elapsed_s + (time.perf_counter() - t_run_start), 2)
    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
    peak_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    status = "interrupted_paused" if interrupted_at_step else "completed"
    summary = {
        "experiment_name": exp_config.experiment_name,
        "status": status,
        "resumed_from_checkpoint": resumed_from_checkpoint,
        "resume_start_step": resume_start_step,
        "final_global_step": global_step,
        "stopped_early": stopped_early,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "best_val_metrics": best_val_metrics,
        "class_weight_mode": exp_config.weighted_loss_mode,
        "class_weights_train_only": class_weights_map,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "train_duration_s": total_duration_s,
        "peak_gpu_allocated_mib": peak_alloc_mib,
        "peak_gpu_reserved_mib": peak_res_mib,
        "dataset_hashes": dataset_hashes,
        "config": exp_config.__dict__,
        "history": history,
        "latest_checkpoint_dir": str(latest_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "best_checkpoint_dir": str(best_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "test_split_accessed": False,
    }

    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return summary
