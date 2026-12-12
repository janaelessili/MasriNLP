"""Local GPU feasibility check for AraBERTv02-Twitter 4-class fine-tuning on RTX 3060 (6 GiB)."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sentiment.arabert_preprocessing import ID2LABEL, LABEL2ID, normalize_for_arabert_twitter


def main() -> int:
    cfg = json.loads((PROJECT_ROOT / "configs" / "sentiment_transformer.json").read_text(encoding="utf-8"))
    results_dir = PROJECT_ROOT / cfg["artifacts"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    model_dir = PROJECT_ROOT / cfg["base_model"]["local_dir"]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for local GPU feasibility test.")

    torch.cuda.init()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    free_before_b, total_b = torch.cuda.mem_get_info(0)
    allocated_before_mib = torch.cuda.memory_allocated(0) / (1024**2)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir),
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        num_labels=len(LABEL2ID),
        label2id=LABEL2ID,
        id2label={str(k): v for k, v in ID2LABEL.items()},
    ).cuda()
    model.train()

    if dict(model.config.label2id) != LABEL2ID:
        raise AssertionError(f"Label2id mismatch: {model.config.label2id} != {LABEL2ID}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    criterion = nn.CrossEntropyLoss()

    # Check 1: Real ASTD training batch (micro_batch_size=8, dynamic length)
    train_df = pd.read_csv(PROJECT_ROOT / cfg["data"]["train_split"], nrows=8, keep_default_na=False)
    sample_texts = [normalize_for_arabert_twitter(t) for t in train_df[cfg["data"]["text_column"]].tolist()]
    sample_labels = torch.tensor(
        [LABEL2ID[lbl] for lbl in train_df[cfg["data"]["label_column"]].tolist()],
        dtype=torch.long,
        device="cuda",
    )
    real_enc = tokenizer(
        sample_texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )
    real_shape = [int(x) for x in real_enc["input_ids"].shape]
    real_enc = {k: v.cuda() for k, v in real_enc.items()}

    torch.cuda.reset_peak_memory_stats(0)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = model(**real_enc)
        loss_real = criterion(out.logits, sample_labels)
    loss_real_val = float(loss_real.item())
    if not torch.isfinite(loss_real):
        raise RuntimeError(f"Non-finite real batch loss: {loss_real_val}")

    scaler.scale(loss_real).backward()
    scaler.unscale_(optimizer)
    grad_norm_real = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())

    enc_grad_norm = sum(
        p.grad.detach().float().norm().item()
        for n, p in model.named_parameters()
        if n.startswith("bert.") and p.grad is not None
    )
    head_grad_norm = sum(
        p.grad.detach().float().norm().item()
        for n, p in model.named_parameters()
        if n.startswith("classifier.") and p.grad is not None
    )
    real_grads_finite = all(
        (p.grad is None or torch.isfinite(p.grad).all().item()) for p in model.parameters()
    )
    scaler.step(optimizer)
    scaler.update()

    real_peak_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024**2)
    real_peak_res_mib = torch.cuda.max_memory_reserved(0) / (1024**2)

    # Check 2: Worst-case stress test (max_length=128, micro_batch=8, grad_accum=4 -> eff_batch=32)
    torch.cuda.reset_peak_memory_stats(0)
    optimizer.zero_grad(set_to_none=True)
    worst_losses = []
    t0 = time.perf_counter()
    for step in range(4):
        input_ids = torch.randint(10, tokenizer.vocab_size, (8, 128), device="cuda", dtype=torch.long)
        attention_mask = torch.ones((8, 128), device="cuda", dtype=torch.long)
        labels = torch.tensor([(step * 8 + i) % 4 for i in range(8)], device="cuda", dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits, labels) / 4.0
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss in worst-case FP16 check at step {step}: {loss.item()}")
        worst_losses.append(float(loss.item() * 4.0))
        scaler.scale(loss).backward()

    scaler.unscale_(optimizer)
    grad_norm_worst = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    all_params_finite = all(torch.isfinite(p).all().item() for p in model.parameters())
    all_grads_finite = all(
        (p.grad is None or torch.isfinite(p.grad).all().item()) for p in model.parameters()
    )
    scaler.step(optimizer)
    scaler.update()
    worst_elapsed_s = time.perf_counter() - t0

    worst_peak_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024**2)
    worst_peak_res_mib = torch.cuda.max_memory_reserved(0) / (1024**2)

    # Release all GPU memory cleanly
    del model, optimizer, scaler, real_enc, out, loss_real, loss
    gc.collect()
    torch.cuda.empty_cache()
    allocated_after_mib = torch.cuda.memory_allocated(0) / (1024**2)
    reserved_after_mib = torch.cuda.memory_reserved(0) / (1024**2)

    feasible = bool(
        torch.isfinite(torch.tensor(loss_real_val))
        and real_grads_finite
        and all_grads_finite
        and all_params_finite
        and enc_grad_norm > 0.0
        and head_grad_norm > 0.0
        and worst_peak_res_mib < 0.85 * (free_before_b / (1024**2))
    )

    report: Dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(0),
        "total_vram_mib": round(total_b / (1024**2), 2),
        "free_vram_before_mib": round(free_before_b / (1024**2), 2),
        "allocated_before_mib": round(allocated_before_mib, 2),
        "base_model_dir": str(model_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "label2id_verified": LABEL2ID,
        "config": {
            "max_length": 128,
            "micro_batch_size": 8,
            "gradient_accumulation_steps": 4,
            "effective_batch_size": 32,
            "precision": "fp16",
            "optimizer": "AdamW",
            "learning_rate": 2e-5,
            "gradient_checkpointing": False,
        },
        "real_astd_batch_check": {
            "batch_shape": real_shape,
            "loss": round(loss_real_val, 6),
            "total_grad_norm": round(grad_norm_real, 4),
            "encoder_grad_norm_sum": round(float(enc_grad_norm), 4),
            "classifier_head_grad_norm_sum": round(float(head_grad_norm), 4),
            "encoder_nonzero_finite_grads": bool(enc_grad_norm > 0.0 and real_grads_finite),
            "head_nonzero_finite_grads": bool(head_grad_norm > 0.0 and real_grads_finite),
            "peak_allocated_mib": round(real_peak_alloc_mib, 2),
            "peak_reserved_mib": round(real_peak_res_mib, 2),
        },
        "worst_case_eff32_seq128_check": {
            "losses_per_microbatch": [round(x, 6) for x in worst_losses],
            "total_grad_norm": round(grad_norm_worst, 4),
            "all_grads_finite": bool(all_grads_finite),
            "all_params_finite": bool(all_params_finite),
            "elapsed_s": round(worst_elapsed_s, 3),
            "peak_allocated_mib": round(worst_peak_alloc_mib, 2),
            "peak_reserved_mib": round(worst_peak_res_mib, 2),
            "headroom_mib": round((free_before_b / (1024**2)) - worst_peak_res_mib, 2),
        },
        "cleanup": {
            "allocated_after_mib": round(allocated_after_mib, 2),
            "reserved_after_mib": round(reserved_after_mib, 2),
        },
        "feasible_without_checkpointing": feasible,
    }

    out_path = results_dir / "gpu_feasibility_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== GPU FEASIBILITY CHECK COMPLETE ===")
    print(f"Device: {report['device_name']} | Params: {total_params:,} (trainable={trainable_params:,})")
    print(f"Real batch {real_shape}: loss={loss_real_val:.4f}, peak_alloc={real_peak_alloc_mib:.1f} MiB, peak_res={real_peak_res_mib:.1f} MiB")
    print(f"Worst-case (8x128 x4 accum): elapsed={worst_elapsed_s:.2f}s, peak_alloc={worst_peak_alloc_mib:.1f} MiB, peak_res={worst_peak_res_mib:.1f} MiB, headroom={report['worst_case_eff32_seq128_check']['headroom_mib']:.1f} MiB")
    print(f"Feasible without gradient checkpointing: {feasible} | VRAM allocated after cleanup: {allocated_after_mib:.2f} MiB")
    return 0 if feasible else 1


if __name__ == "__main__":
    raise SystemExit(main())
