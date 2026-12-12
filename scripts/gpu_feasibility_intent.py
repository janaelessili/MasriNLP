"""Verify local RTX 3060 FP16 GPU training feasibility for 60-class AraBERT intent classifier."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time

import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.intent.preprocessing import normalize_for_intent_arabert
from src.intent.progress import update_phase05_progress
from src.intent.taxonomy import INTENT_TO_ID, MASSIVE_INTENTS

BASE_MODEL_DIR = PROJECT_ROOT / "models" / "pretrained" / "arabertv02_twitter"
TRAIN_CSV = PROJECT_ROOT / "data" / "splits" / "intent" / "train.csv"
REPORT_PATH = PROJECT_ROOT / "results" / "intent" / "gpu_feasibility_report.json"


def main() -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available on local GPU.")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    free_before_b, total_b = torch.cuda.mem_get_info(device)
    alloc_before_b = torch.cuda.memory_allocated(device)

    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL_DIR), local_files_only=True, use_fast=True)
    id2label = {i: name for i, name in enumerate(MASSIVE_INTENTS)}
    label2id = dict(INTENT_TO_ID)

    model = AutoModelForSequenceClassification.from_pretrained(
        str(BASE_MODEL_DIR),
        num_labels=len(MASSIVE_INTENTS),
        id2label=id2label,
        label2id=label2id,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
    ).to(device)
    model.train()

    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    criterion = nn.CrossEntropyLoss()

    # 1. Real MASSIVE train micro-batch check (8 rows, padded dynamically)
    train_df = pd.read_csv(TRAIN_CSV)
    batch_rows = train_df.head(8)
    texts = [normalize_for_intent_arabert(str(t)) for t in batch_rows["original_text"].tolist()]
    labels = torch.tensor(batch_rows["intent_id"].tolist(), dtype=torch.long, device=device)
    enc = tokenizer(texts, padding=True, truncation=True, max_length=96, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in enc.items()}

    torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        logits = model(**inputs).logits
        loss = criterion(logits.float(), labels)
    loss_val = float(loss.item())
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss on real MASSIVE batch: {loss_val}")

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    total_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    enc_grad_sum = float(
        sum(p.grad.detach().abs().sum().item() for n, p in model.named_parameters() if n.startswith("bert.") and p.grad is not None)
    )
    head_grad_sum = float(
        sum(p.grad.detach().abs().sum().item() for n, p in model.named_parameters() if n.startswith("classifier.") and p.grad is not None)
    )
    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize(device)

    real_batch_stats = {
        "batch_shape": [int(inputs["input_ids"].shape[0]), int(inputs["input_ids"].shape[1])],
        "loss": round(loss_val, 6),
        "total_grad_norm": round(total_norm, 4),
        "encoder_grad_norm_sum": round(enc_grad_sum, 4),
        "classifier_head_grad_norm_sum": round(head_grad_sum, 4),
        "encoder_nonzero_finite_grads": bool(enc_grad_sum > 0.0 and torch.isfinite(torch.tensor(enc_grad_sum))),
        "head_nonzero_finite_grads": bool(head_grad_sum > 0.0 and torch.isfinite(torch.tensor(head_grad_sum))),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024**2), 2),
    }

    # 2. Worst-case 4x[8, 96] effective-batch=32 stress check
    torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    t0 = time.perf_counter()
    micro_losses = []
    for i in range(4):
        syn_ids = torch.randint(10, 5000, (8, 96), dtype=torch.long, device=device)
        syn_mask = torch.ones((8, 96), dtype=torch.long, device=device)
        syn_lbls = torch.randint(0, 60, (8,), dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(input_ids=syn_ids, attention_mask=syn_mask).logits
            ml = criterion(out.float(), syn_lbls)
        micro_losses.append(round(float(ml.item()), 6))
        scaler.scale(ml / 4.0).backward()

    scaler.unscale_(optimizer)
    worst_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    all_grads_finite = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
    scaler.step(optimizer)
    scaler.update()
    all_params_finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
    torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0
    peak_alloc_w = torch.cuda.max_memory_allocated(device) / (1024**2)
    peak_res_w = torch.cuda.max_memory_reserved(device) / (1024**2)

    del model, optimizer, scaler
    gc.collect()
    torch.cuda.empty_cache()
    alloc_after = torch.cuda.memory_allocated(device) / (1024**2)
    reserved_after = torch.cuda.memory_reserved(device) / (1024**2)

    report = {
        "device_name": props.name,
        "total_vram_mib": round(total_b / (1024**2), 2),
        "free_vram_before_mib": round(free_before_b / (1024**2), 2),
        "allocated_before_mib": round(alloc_before_b / (1024**2), 2),
        "base_model_dir": "models/pretrained/arabertv02_twitter",
        "num_labels": len(MASSIVE_INTENTS),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "config": {
            "max_length": 96,
            "micro_batch_size": 8,
            "gradient_accumulation_steps": 4,
            "effective_batch_size": 32,
            "precision": "fp16",
            "optimizer": "AdamW",
            "learning_rate": 2e-5,
            "gradient_checkpointing": False,
        },
        "real_massive_batch_check": real_batch_stats,
        "worst_case_eff32_seq96_check": {
            "losses_per_microbatch": micro_losses,
            "total_grad_norm": round(worst_norm, 4),
            "all_grads_finite": all_grads_finite,
            "all_params_finite": all_params_finite,
            "elapsed_s": round(elapsed_s, 3),
            "peak_allocated_mib": round(peak_alloc_w, 2),
            "peak_reserved_mib": round(peak_res_w, 2),
            "headroom_mib": round((free_before_b / (1024**2)) - peak_res_w, 2),
        },
        "cleanup": {
            "allocated_after_mib": round(alloc_after, 2),
            "reserved_after_mib": round(reserved_after, 2),
        },
        "feasible_without_checkpointing": bool(
            all_grads_finite and all_params_finite and real_batch_stats["encoder_nonzero_finite_grads"]
        ),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
