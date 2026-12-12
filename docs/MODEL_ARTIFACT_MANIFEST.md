# MasriNLP — Model Artifact Manifest & Checksum Registry

Trained model weights (`4.854 GiB` across `models/`, plus `24.22 GiB` training state checkpoints under `checkpoints/`) are excluded from the GitHub source repository via `.gitignore`. Place acquired weights in the exact paths below and validate SHA-256 checksums before launching MasriNLP.

Complete machine-readable JSON registry: [model_artifacts_checksums.json](../results/release/model_artifacts_checksums.json).

---

## 1. Required Artifacts for Production Inference (`~2.29 GB` Core Subset)

| Group & Placement Path | File | Size (Bytes) | SHA-256 |
| --- | --- | ---: | --- |
| **ByT5 Expanded** (`models/byt5_short_expanded_v1/`) | `model.safetensors` | `1,198,571,496` | `46321bdf7d7349ce5d6a9ad8735f7a2974058a9e451bc57169b99f989b58868a` |
| `models/byt5_short_expanded_v1/` | `config.json` | `792` | `f55a6780841f94c5a40c11b23bcbfa7f604a6b2d8ad034aab8be42ec9f74cf13` |
| `models/byt5_short_expanded_v1/` | `generation_config.json` | `142` | `f4027a34899341b7fb5f81f1e9134b88d5b616a1a65959f772e2afdb01edbe10` |
| `models/byt5_short_expanded_v1/` | `tokenizer_config.json` | `25,602` | `3be33c710b17ac8686cd2b82ec044b0cd1122ff92c651d7170bfe1af8256ebfb` |
| `models/byt5_short_expanded_v1/` | `special_tokens_map.json` | `3,090` | `3c2572df5f4ec60a476e5d90a1f52a989f9eefbbf381d358924a44a648bf0edb` |
| `models/byt5_short_expanded_v1/` | `added_tokens.json` | `3,018` | `0004781309423057d33b9edf50d2669253d4347873ea33d4e7755cb866f23883` |
| **Sentiment AraBERT** (`models/sentiment/arabert_twitter/`) | `model.safetensors` | `540,809,224` | `2342589a7c69743572e6cf2ff8e27492c92add9bbc9bc801f95f7d1165f19ea9` |
| `models/sentiment/arabert_twitter/` | `config.json` | `865` | `1c280623cfa98c153e563caef474e2169617ea366f6099059d54c91555d67651` |
| `models/sentiment/arabert_twitter/` | `label_mapping.json` | `345` | `7a3d15774a06316dd0e8a587ea162795d270adf3b83599d85077036d5b2cff30` |
| `models/sentiment/arabert_twitter/` | `preprocessing_config.json` | `639` | `dee335d0a2f0041f0fc2a0456aa75c54ce27406ab65b22d3550e1b91ab2e2f6f` |
| `models/sentiment/arabert_twitter/` | `tokenizer.json` / `vocab.txt` / `tokenizer_config.json` / `special_tokens_map.json` | `~2.52 MB` | verified in `model_artifacts_checksums.json` |
| **Intent AraBERT** (`models/intent/arabert_intent/`) | `model.safetensors` | `540,981,480` | `63c54da2415b4a8bcf6c6f1c18c0a27ba5a5cca816898949dbc19c605ec74356` |
| `models/intent/arabert_intent/` | `config.json` | `4,013` | `642a76d793fa950499758825c93c61641e8d87afbc8fe650fcebf6634f77f118` |
| `models/intent/arabert_intent/` | `label_mapping.json` | `16,797` | `aaacd80c3613df8a63242c83e9836fa9fbbba3d8281b72cb4ae63a71397fb40b` |
| `models/intent/arabert_intent/` | `preprocessing_config.json` / tokenizer files | `~2.52 MB` | verified in `model_artifacts_checksums.json` |

---

## 2. Optional Classical & Historical Baseline Artifacts

| Model Directory | Key Weight File | Size | SHA-256 | Role |
| --- | --- | ---: | --- | --- |
| `models/sentiment/logistic_regression/` *(and `selected/`)* | `pipeline.joblib` | `1,751,297 B` | `1990c659bb585a2ecd5670ed7ec03519dd7de27f9eb62231f7409486ead2ecaf` | Fast CPU / UI Compare Mode fallback |
| `models/sentiment/linear_svm/` | `pipeline.joblib` | `1,749,690 B` | `5aa4a2b1270947a5fd2f142ca6906b0f9eff5def6a2f5212d6a66213c8cef524` | Classical SVM benchmark |
| `models/sentiment/naive_bayes/` | `pipeline.joblib` | `3,076,828 B` | `323a74282837b2b3d6925a52269421fce0b1aa5a8f49794b747c0e8bc23ba5fd` | Classical NB benchmark |
| `models/sentiment/majority_baseline/` | `pipeline.joblib` | `577 B` | `796d0e262982b12d5238de8a38c118d314ef17c0c2b125ac504fa3329427f149` | Dummy baseline |
| `models/intent/logistic_regression/` *(and `selected_classical/`)* | `pipeline.joblib` | `13,984,840 B` | `9b642baa7f464df8a917df1ea95a3190c44d2a00afd3497cfeeac718a67ea641` | Classical intent UI fallback & comparison |
| `models/intent/linear_svm/` | `pipeline.joblib` | `6,523,341 B` | `b9193f4bec24f63590fe1f04114f6e90dd50dfd781d17b6cc1ecb2962e116684` | Classical intent SVM benchmark |
| `models/intent/naive_bayes/` | `pipeline.joblib` | `3,222,493 B` | `4b75077bb8267210c0f3d65179a5962885602f1523dfa2db4346f639fcdb12e3` | Classical intent NB benchmark |
| `models/rule_based/` | `config.json` | `2,394 B` | `a2c9cdf9fdfd0cf75ad1f6aa9f9fe3404b8cc8668fc524be49c5037b37b95dfb` | Transliteration baseline |
| `models/seq2seq_lstm/` | `best.pt` (`Ep 13`) | `3,539,121 B` | `9aa3841aa4c3a83029168253284e788f8d074579445e33d6e7d073c051329aa7` | BiLSTM + Attention baseline (`latest.pt`: `10,628,285 B`) |
| `models/byt5_short_pilot_v1/` | `model.safetensors` | `1,198,571,496 B` | `210fab4a0d3371a087cdc6ea4ba9af536710d0449dd35ee716fcf71bc2dfb4fa` | Pilot checkpoint baseline |
| `models/pretrained/arabertv02_twitter/` | `model.safetensors` | `541,063,424 B` | `17ef69f6e9186c214208a1f4187e1d10e6fa097b40bb33adb0bf85315cd7ee15` | Base MLM pretraining origin (`LICENSE.arabert` attached) |

*(Note: local raw Google Drive zip backups under `models/*.zip` are redundant local archives excluded from model redistribution bundles.)*

---

## 3. Verifying Local Checksums After Download

```powershell
python -c "import json, hashlib; from pathlib import Path
data = json.loads(Path('results/release/model_artifacts_checksums.json').read_text())
bad = []
for grp, items in data['groups'].items():
    if grp.endswith('.zip'): continue
    for it in items:
        p = Path(it['path'])
        if not p.is_file(): continue
        if hashlib.sha256(p.read_bytes()).hexdigest() != it['sha256']: bad.append(it['path'])
print('VERIFIED_OK, mismatches:', bad)"
```
