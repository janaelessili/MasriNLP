# MasriNLP — Phase 05 Recovery & Execution Progress

- **Updated (UTC):** `2026-12-11T21:12:33.047979+00:00`
- **Current Execution Stage:** `PHASE 05 COMPLETE`
- **Active Training Process:** `None`
- **Latest Saved Checkpoint Path:** `checkpoints/intent/arabert_intent_sqrt_inverse_freq/best`
- **Latest Saved Optimizer Step:** `1745`

## Completed Tasks
- [x] Acquired pinned AmazonScience/massive (ar-SA) Parquet & CC-BY-4.0 artifacts
- [x] Engineered leakage-free splits (11,165 train after 349 val-overlap removal, 2,033 val, 2,974 locked test)
- [x] Generated 4 EDA charts and zero-[UNK] AraBERT tokenization report
- [x] Trained & evaluated Classical ML baselines (selected: lr_word_char_C3.0_balanced, 78.65% Acc, 0.7698 Macro F1)
- [x] Verified RTX 3060 GPU feasibility, 1-epoch weighting pilot, and 5-epoch AraBERT intent training (82.19% Val Acc, 93.41% Top-3 Acc, 0.7687 Macro F1)
- [x] Implemented & verified atomic pause/resume checkpoints + hash guards
- [x] Calibrated validation uncertainty thresholds and evaluated frozen 136-item Egyptian/Franco/CS/OOD dev benchmark
- [x] Verified simultaneous 3-model CUDA VRAM footprint (2,200.84 MiB peak allocated, 4,269.43 MiB RSS)
- [x] Built unified IntentClassifier, TransformerIntentClassifier, interactive demo_intent.py, 44/44 passing tests, and complete Phase 05 documentation

## Best Recorded Metrics
```json
{
  "selected_model": "arabert_intent (arabert_intent_sqrt_inverse_freq, Epoch 5)",
  "val_accuracy": 0.821938,
  "val_macro_f1": 0.768737,
  "val_weighted_f1": 0.818364,
  "val_top3_accuracy": 0.934088,
  "classical_best_macro_f1": 0.769822,
  "dev_in_scope_accuracy": 0.6591,
  "dev_arabic_accuracy": 0.8667,
  "dev_franco_accuracy": 0.7083,
  "combined_3_model_peak_vram_mib": 2200.84,
  "pytest_passed": "44 / 44"
}
```

## Remaining Tasks
- *(None — Phase 05 complete)*

## Exact Recovery Command
```powershell
None (Phase 05 complete; next planned work is Phase 5 FastAPI backend under backend/ when requested).
```

## Blockers
- None

## Notes
Phase 05 complete with zero regressions. All locked test splits remain untouched.
