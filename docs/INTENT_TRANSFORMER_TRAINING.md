# MasriNLP — Transformer Intent Training Report (Phase 05)

## 1. Base Pretrained Model Provenance & Architecture Isolation

- **Pretrained Checkpoint Reused:** `aubmindlab/bert-base-arabertv02-twitter` stored locally at `models/pretrained/arabertv02_twitter/` (pinned Hugging Face commit `0decc2e761667f0aea7aa94546ada5a32a6e5bb8`, `AraBERT Software License Agreement`).
- **Safetensors & Provenance Verification:** Confirmed exact local `model.safetensors` SHA-256 match against `PROVENANCE.json` (`17ef69f6e9186c214208a1f4187e1d10e6fa097b40bb33adb0bf85315cd7ee15`) using `local_files_only=True`, `use_safetensors=True`, `trust_remote_code=False`.
- **Task Head Isolation:** Initialized `AutoModelForSequenceClassification` with a newly created `60`-class head (`num_labels=60`, `135,239,484` parameters total; `'bert.pooler.dense.*'` and `'classifier.*'` freshly initialized), strictly decoupled from the Phase 04B sentiment weights.

---

## 2. RTX 3060 GPU Feasibility Check

Verified via [gpu_feasibility_intent.py](../scripts/gpu_feasibility_intent.py) into [gpu_feasibility_report.json](../results/intent/gpu_feasibility_report.json) with ByT5 and Sentiment models unloaded (`0.0 MiB` allocated before load, `4,649.0 MiB` free VRAM):
- **Configuration Tested:** `max_length=96`, `micro_batch_size=8`, `gradient_accumulation_steps=4` (`effective_batch_size=32`), FP16 mixed precision + `AdamW(lr=2e-5, weight_decay=0.01)`, `gradient_checkpointing=False`.
- **Real MASSIVE Micro-Batch (`[8, 10]`):** Finite loss `4.1220`, nonzero finite gradients (`encoder_grad_norm_sum=1637.3649`, `head_grad_norm_sum=41.2947`), peak allocated `2,605.50 MiB` (`2,814.0 MiB` reserved).
- **Worst-Case Full Effective-Batch Check (`4 × [8, 96]`):** All grads and parameters finite, elapsed `0.393s`, peak allocated **`2,619.53 MiB`**, peak reserved **`2,958.0 MiB`**, leaving **`1,691.0 MiB` VRAM headroom**. Gradient checkpointing was not needed.

---

## 3. Bounded 1-Epoch Class-Imbalance Pilot

Given the `200.5 : 1` train imbalance, [train_arabert_intent.py](../scripts/train_arabert_intent.py) ran a bounded 1-epoch pilot (`seed=42`, `lr=2e-5`, [pilot_weighting_comparison.json](../results/intent/pilot_weighting_comparison.json)) comparing standard unweighted Cross Entropy (`none`) vs. capped square-root inverse-frequency weights (`sqrt_inverse_freq`, capped at `4.0` to prevent extreme noise amplification on 4-sample `cooking_query`):

| Pilot Run | Train Loss | Val Loss | Val Accuracy | Val Macro F1 (59 Classes) | Val Top-3 Acc | Duration |
|---|---:|---:|---:|---:|---:|---:|
| `pilot_none` | `2.6014` | **`1.7802`** | `0.6080` | `0.3692` | `0.8249` | `55.7s` |
| **`pilot_sqrt_inverse_freq`** *(selected)* | `2.8827` | `2.0332` | **`0.6478`** | **`0.4742`** | **`0.8603`** | `52.4s` |

Moderated `sqrt_inverse_freq` weighting boosted 1-epoch Macro F1 by **`+0.1050`** and overall accuracy by **`+3.98%`**, and was selected for the single full 5-epoch training run (`arabert_intent_sqrt_inverse_freq`).

---

## 4. Full Training Progression & Atomic Checkpoint Recovery

Trained for `5` epochs (`1,745` optimizer steps total; warmup `10%`, linear decay, `max_grad_norm=1.0`, `early_stopping_patience=2`, `642.87s` total runtime; peak VRAM **`2,603.40 MiB` allocated / `2,868.00 MiB` reserved**, [arabert_intent_sqrt_inverse_freq_summary.json](../results/intent/arabert_intent_sqrt_inverse_freq_summary.json)):

| Epoch | Global Step | Train Loss | Val Loss | Val Accuracy | Balanced Acc | Macro F1 (59) | Macro F1 (60) | Weighted F1 | Top-3 Acc | Duration |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `349` | `3.0142` | `1.5415` | `0.7177` | `0.5974` | `0.5806` | `0.5709` | `0.6950` | `0.8849` | `78.0s` |
| `2` | `698` | `1.1752` | `0.9482` | `0.7973` | `0.7132` | `0.7082` | `0.6964` | `0.7902` | `0.9223` | `92.7s` |
| `3` | `1,047` | `0.7417` | `0.7993` | `0.8151` | `0.7712` | `0.7608` | `0.7481` | `0.8122` | `0.9316` | `93.0s` |
| `4` | `1,396` | `0.5574` | `0.7632` | `0.8210` | `0.7814` | `0.7679` | `0.7551` | `0.8180` | `0.9336` | `94.9s` |
| **`5`** *(Best)* | **`1,745`** | `0.4664` | **`0.7544`** | **`0.8219`** | **`0.7826`** | **`0.7687`** | **`0.7559`** | **`0.8184`** | **`0.9341`** | `92.9s` |

- **Atomic Checkpointing & Recovery Design:** [transformer_trainer.py](../src/intent/transformer_trainer.py) saved separate `latest` and `best` directories under `checkpoints/intent/arabert_intent_sqrt_inverse_freq/` every `175` intra-epoch steps and at every epoch end, containing `model.safetensors`, tokenizer files, `checkpoint_meta.json` (with SHA-256 checksum & dataset hashes), and `training_state.pt` (optimizer, scheduler, GradScaler, RNG states, batch cursor `next_batch_idx`, and history), while updating [PHASE_05_PROGRESS.md](PHASE_05_PROGRESS.md) and checking `>= 2 GiB` free disk headroom on `F:\`.
- **Exported Production Artifacts:** Copied the Epoch 5 best checkpoint into `models/intent/arabert_intent/` (`518.40 MB` total, `model.safetensors` `516.05 MB` approx) with provenance, `label_mapping.json`, `preprocessing_config.json`, `training_manifest.json`, and verified [validation_metrics.json](../models/intent/arabert_intent/validation_metrics.json).
- **Plot:** [training_curves_arabert_intent.png](../reports/intent/training_curves_arabert_intent.png).
