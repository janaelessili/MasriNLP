# MasriNLP — Transformer Sentiment Training Report (Phase 04B)

This report documents base model acquisition, preprocessing alignment, tokenization analysis, RTX 3060 GPU feasibility testing, bounded class-weighting pilot results, atomic resumable checkpointing, and supervised fine-tuning of **`aubmindlab/bert-base-arabertv02-twitter`** on ASTD.

---

## 1. Base Pretrained Model Provenance & Licensing

- **Model ID:** `aubmindlab/bert-base-arabertv02-twitter` ([Hugging Face](https://huggingface.co/aubmindlab/bert-base-arabertv02-twitter))
- **Pinned Revision SHA:** `0decc2e761667f0aea7aa94546ada5a32a6e5bb8` (`2023-03-23T16:26:59Z`)
- **Upstream Pretraining Nature:** Pretrained BERT-base Masked Language Model (`BertForMaskedLM`, `135,196,420` parameters when paired with a freshly initialized 4-class classification head). **Not** a sentiment-fine-tuned model; loading confirmed newly initialized `['bert.pooler.dense.bias', 'bert.pooler.dense.weight', 'classifier.bias', 'classifier.weight']`.
- **Storage Separation:** Pretrained base artifacts were downloaded cleanly into gitignored [models/pretrained/arabertv02_twitter/](../models/pretrained/arabertv02_twitter/) with `use_safetensors=True` and `trust_remote_code=False`, separate from fine-tuned checkpoints (`checkpoints/sentiment/`) and exported model artifacts (`models/sentiment/arabert_twitter/`).
- **License & Citation:** Governed by the **AraBERT Software License Agreement** (*Copyright 2020 American University of Beirut*; share-alike + attribution + copyright preservation required; saved locally as `models/pretrained/arabertv02_twitter/LICENSE.arabert` from `aub-mind/arabert` commit `6fcebaebc97844d4b498900daa6314257f22c042`). Upstream citation: Antoun et al. (LREC 2020), *AraBERT: Transformer-based Model for Arabic Language Understanding*.

| Downloaded File | Size (bytes) | SHA-256 (prefix / verification) |
| --- | ---: | --- |
| `model.safetensors` | 541,063,424 | `17ef69f6e9186c21...` (**matches HF LFS SHA-256**) |
| `tokenizer.json` | 1,252,935 | `298884445b55e431` (verified) |
| `vocab.txt` | 750,551 | `4bfd294e0cf3fde4` (verified) |
| `config.json` | 667 | `cef16d7a41ed843b` (verified) |
| `tokenizer_config.json` | 476 | `9084650c1f39466c` (verified) |
| `special_tokens_map.json` | 112 | `303df45a03609e4e` (verified) |
| `README.md` | 4,580 | `5e968b47c15a1213` (verified) |
| `LICENSE.arabert` | 3,643 | copied & hashed in `PROVENANCE.json` |

TensorFlow checkpoints, `.bin` weights, and `tfevents` training logs were omitted.

---

## 2. AraBERT Preprocessing Alignment & Tokenization Analysis (`train` & `validation` Only)

Inspection of `tokenizer_config.json` (`"do_lower_case": false`, `"never_split": ["[بريد]", "[مستخدم]", "[رابط]"]`) and upstream `aub-mind/arabert/preprocess.py` revealed three critical requirements for `normalize_for_arabert_twitter()` ([arabert_preprocessing.py](../src/sentiment/arabert_preprocessing.py)):
1. Stripping emoji variation selector `\uFE0F` and isolating adjacent emojis (`"❤️👏"` -> `"❤ 👏"`): `'❤️'` produces `[UNK]` (`id=1`) in `vocab.txt`, whereas `'❤'` maps to token ID `63150`.
2. Replacing URLs, emails, and `@mentions` with `[رابط]`, `[بريد]`, `[مستخدم]`, stripping diacritics/tatweel (which otherwise caused `'الـ'` before English words like `'الـ camera'` to map to `[UNK]`), mapping Hindi digits `٠-٩ -> 0-9`, expanding underscored hashtags, and collapsing `3+` repeated non-digits to `2`.
3. Preserving original Latin casing (`do_lower_case: false`), negation, contrast words, and Egyptian dialect forms (`أ/إ/آ`, `ة`, `ي/ى`).

Measured over `train.csv` (`7,979`) and `validation.csv` (`997`) only (`test_split_accessed: false`, [tokenization_analysis.json](../results/sentiment_transformer/tokenization_analysis.json)):

| Split / Variant | Mean Len | P95 Len | Max Len | Truncated @ 64 | Truncated @ 128 | `[UNK]` Token % | Rows With Any `[UNK]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train (Raw) | 22.86 | 38.0 | 81 | 4 (0.05%) | 0 (0.0%) | 1.3910% | 15.43% (`1,231`) |
| **Train (Preprocessed)** | **20.89** | **34.0** | **56** | **0 (0.0%)** | **0 (0.0%)** | **0.2082%** | **2.41% (`192`)** |
| Validation (Raw) | 23.42 | 37.0 | 73 | 1 (0.10%) | 0 (0.0%) | 1.5077% | 17.85% (`178`) |
| **Validation (Preprocessed)** | **21.36** | **34.0** | **42** | **0 (0.0%)** | **0 (0.0%)** | **0.2395%** | **2.81% (`28`)** |

Token length plot: [token_length_distribution.png](../reports/sentiment_transformer/token_length_distribution.png). Setting `max_length=128` alongside dynamic batch padding yields **`0.0%` truncation** on ASTD while keeping every ASTD batch inside AraBERTv02-Twitter's pretrained 64-token position range (`<= 56` tokens) and safely handling longer code-switched dev inputs.

---

## 3. Local RTX 3060 GPU Feasibility Verification

Executed [gpu_feasibility_arabert.py](../scripts/gpu_feasibility_arabert.py) with `0 MiB` initial GPU allocation (ByT5 unloaded) on `NVIDIA GeForce RTX 3060 Laptop GPU` (`6,143.5 MiB` total, `4,649.0 MiB` free under desktop WDDM):
- **Configuration Tested:** `max_length=128`, `micro_batch_size=8`, `gradient_accumulation_steps=4` (`effective_batch_size=32`), FP16 mixed precision (`torch.amp.GradScaler("cuda")`), `AdamW(lr=2e-5, weight_decay=0.01)`, `gradient_checkpointing=False`.
- **Real Batch Check (`[8, 33]`):** finite loss `1.3174`, `encoder_nonzero_finite_grads=True` (`norm sum 6.6245`), `head_nonzero_finite_grads=True` (`0.5351`), peak allocated `2,603.44 MiB` (`2,834.0 MiB` reserved).
- **Worst-Case Full Effective-Batch Check (`4 × [8, 128]`):** `elapsed=0.665s`, `all_grads_finite=True`, `all_params_finite=True`, peak allocated **`2,718.23 MiB`**, peak reserved **`2,978.0 MiB`** (**`1,671.0 MiB` headroom**). Verdict: `feasible_without_checkpointing=True` ([gpu_feasibility_report.json](../results/sentiment_transformer/gpu_feasibility_report.json)).

---

## 4. Bounded Class-Weighting Pilot (1 Epoch)

Because ASTD `train.csv` exhibits an `8.408 : 1` imbalance (`POSITIVE=635`, `NEGATIVE=1,342`, `MIXED=663`, `OBJECTIVE=5,339`), [train_arabert_sentiment.py](../scripts/train_arabert_sentiment.py) ran a bounded 1-epoch pilot (`seed=42`, `lr=2e-5`) comparing unweighted CE against full inverse-frequency (`w_c = N / (K * n_c)`) and normalized square-root inverse-frequency (`w_c ∝ sqrt(N / (K * n_c))`, mean = `1.0`) weights ([pilot_weighting_comparison.json](../results/sentiment_transformer/pilot_weighting_comparison.json)):

| Pilot Run | Train Weights (`POS, NEG, MIXED, OBJ`) | Acc | Bal Acc | Macro F1 | `POS` F1 | `MIXED` F1 | `OBJ` Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pilot_a_none` | `1.000, 1.000, 1.000, 1.000` | **0.7392** | 0.4614 | 0.4658 | 0.3684 | 0.0460 | **0.9070** |
| **`pilot_b1_sqrt_inverse_freq`** | **`1.328, 0.914, 1.300, 0.458`** | 0.7182 | 0.5513 | **0.5405** | **0.4524** | 0.2807 | 0.8111 |
| `pilot_b2_inverse_freq` | `3.141, 1.486, 3.009, 0.374` | 0.6429 | **0.6006** | 0.5327 | 0.4206 | **0.3846** | 0.6492 |

Full `inverse_freq` over-predicted minority classes on `234 / 667` `OBJECTIVE` tweets (`OBJ` recall dropped to `64.92%`), whereas `sqrt_inverse_freq` achieved higher 1-epoch Macro F1 (`0.5405`) and was selected for Experiment B.

---

## 5. Full Training Runs, Checkpointing & Resume Verification

Both full experiments (`max_epochs=5`, `early_stopping_patience=2`, `effective_batch_size=32`, linear warmup `0.1`, weight decay `0.01`, grad clip `1.0`, `seed=42`, selection metric validation Macro F1) ran on RTX 3060 ([transformer_trainer.py](../src/sentiment/transformer_trainer.py)):
- **Atomic Resume Proof (`exp_a_standard_ce`):** Paused mid-Epoch 1 via `--max-optimizer-steps 100` (`next_batch_idx=400`, `dataset_hashes` & `model.safetensors` SHA-256 `55783376...` verified in `checkpoint_meta.json`), then resumed via `--resume` from step `100` (`resumed_from_checkpoint=true`, `resume_start_step=100`, `final_global_step=1250`), finishing remaining Epoch 1 batches `400..997` without repeating updates in `25.11s`.
- **Experiment A (`exp_a_standard_ce`) Epoch Progression** (`363.03s` total across pause+resume, peak VRAM `2,606.34 MiB` alloc / `2,890.0 MiB` res):
  - Ep 1: train `0.8369`, val `0.6875`, acc `0.7402`, Macro F1 `0.4955`, `MIXED` F1 `0.1386`
  - Ep 2: train `0.5855`, val `0.6722`, acc **`0.7533`**, Macro F1 `0.5908`, `MIXED` F1 `0.4225`
  - Ep 3: train `0.4482`, val `0.7207`, acc `0.7402`, Macro F1 `0.5807`, `MIXED` F1 `0.3924`
  - **Ep 4 (Best A):** train `0.3445`, val `0.7763`, acc `0.7412`, Macro F1 **`0.5941`**, `MIXED` F1 `0.4000`
  - Ep 5: train `0.2773`, val `0.8034`, acc `0.7442`, Macro F1 `0.5918`, `MIXED` F1 `0.3797`
- **Experiment B (`exp_b_weighted_ce`, `sqrt_inverse_freq`) Epoch Progression** (`284.59s`, peak VRAM `2,604.66 MiB` alloc / `2,890.0 MiB` res, stopped early after Ep 4):
  - Ep 1: train `1.0361`, val `0.7133`, acc `0.7352`, Macro F1 `0.5758`, `MIXED` F1 `0.3796`
  - **Ep 2 (Selected Best):** train `0.7326`, val **`0.7021`**, acc **`0.7372`**, **Macro F1 `0.6059`**, **`MIXED` F1 `0.4581`**
  - Ep 3: train `0.5588`, val `0.7593`, acc `0.7342`, Macro F1 `0.6023`, `MIXED` F1 `0.4300`
  - Ep 4: train `0.4239`, val `0.8262`, acc `0.7131`, Macro F1 `0.5931`, `MIXED` F1 `0.4257` *(early stopping triggered)*

Training curves saved in [training_curves_arabert.png](../reports/sentiment_transformer/training_curves_arabert.png).
