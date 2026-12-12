"""Verify original 19 baseline SHA-256 hashes and emit extended Phase 08B artifact integrity manifest."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAP_PATH = ROOT / "results" / "engine" / "baseline_snapshot.json"
OUT_PATH = ROOT / "results" / "refinement" / "phase08b_artifact_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    snap = json.loads(SNAP_PATH.read_text(encoding="utf-8"))
    baseline_diffs = []
    baseline_hashes = {}
    for rel, expected in snap["artifact_sha256"].items():
        p = ROOT / rel
        if not p.is_file():
            baseline_diffs.append({"path": rel, "error": "missing"})
            continue
        actual = sha256_file(p)
        baseline_hashes[rel] = actual
        if actual != expected:
            baseline_diffs.append({"path": rel, "expected": expected, "actual": actual})

    # Extended model & config coverage (non-destructive verification)
    extra_paths = [
        "configs/engine.json",
        "configs/language_detection.json",
        "configs/language_detection_v2.json",
        "configs/code_switching.json",
        "configs/code_switching_v2.json",
        "configs/normalization.json",
        "configs/normalization_v2.json",
        "configs/pipeline.json",
        "configs/pipeline_v2.json",
        "configs/sentiment.json",
        "configs/sentiment_transformer.json",
        "configs/intent.json",
        "configs/byt5_inference.json",
        "models/sentiment/linear_svm/pipeline.joblib",
        "models/sentiment/naive_bayes/pipeline.joblib",
        "checkpoints/sentiment/exp_a_standard_ce/best/model.safetensors",
        "data/custom/phase08b_sentiment_dev_probes.json",
        "data/custom/phase08b_franco_intent_probes.json",
    ]
    extended_hashes = {}
    for rel in extra_paths:
        p = ROOT / rel
        extended_hashes[rel] = sha256_file(p) if p.is_file() else "MISSING"

    manifest = {
        "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "baseline_checked_count": len(snap["artifact_sha256"]),
        "baseline_diffs": baseline_diffs,
        "baseline_hashes": baseline_hashes,
        "extended_checked_count": len(extended_hashes),
        "extended_hashes": extended_hashes,
        "all_baseline_unchanged": len(baseline_diffs) == 0,
    }
    OUT_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"BASELINE_HASH_DIFFS: {baseline_diffs} CHECKED: {len(baseline_hashes)} EXTENDED: {len(extended_hashes)}")
    return 1 if baseline_diffs else 0


if __name__ == "__main__":
    raise SystemExit(main())
