"""Release-readiness, portability, and Phase 09 scientific integrity tests (Phase 10)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys

from fastapi.testclient import TestClient
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import BackendSettings
from backend.app.main import create_app
from scripts.audit_phase10_release import is_ignored, parse_gitignore
from scripts.eval_phase09_intent import mcnemar_test as intent_mcnemar
from scripts.eval_phase09_sentiment import mcnemar_test as sent_mcnemar
from src.engine import create_engine


def test_reproducibility_manifests_and_gitkeep_placeholders_exist() -> None:
    required_files = [
        "requirements.txt",
        "requirements-lock.txt",
        "backend/requirements.txt",
        "backend/.env.example",
        "frontend/package.json",
        "frontend/package-lock.json",
        "frontend/.env.example",
        ".gitignore",
        "README.md",
        "models/.gitkeep",
        "checkpoints/.gitkeep",
        "data/raw/.gitkeep",
        "data/processed/.gitkeep",
        "data/splits/.gitkeep",
        "data/custom/.gitkeep",
    ]
    for rel in required_files:
        assert (PROJECT_ROOT / rel).is_file(), f"Missing required release file: {rel}"


def test_required_phase10_docs_and_seven_mermaid_diagrams() -> None:
    expected_docs = [
        "docs/INSTALLATION_GUIDE.md",
        "docs/PROJECT_ARCHITECTURE.md",
        "docs/MODEL_CARD.md",
        "docs/DATASET_DOCUMENTATION.md",
        "docs/REPRODUCIBILITY_GUIDE.md",
        "docs/MODEL_ARTIFACT_MANIFEST.md",
        "docs/LICENSE_AND_ATTRIBUTION_AUDIT.md",
        "docs/FINAL_PROJECT_AUDIT.md",
        "docs/KNOWN_LIMITATIONS.md",
        "docs/DEMO_GUIDE.md",
        "docs/GITHUB_RELEASE_PLAN.md",
        "docs/PHASE_10_PROGRESS.md",
    ]
    for rel in expected_docs:
        assert (PROJECT_ROOT / rel).is_file(), f"Missing documentation file: {rel}"

    arch_text = (PROJECT_ROOT / "docs" / "PROJECT_ARCHITECTURE.md").read_text(encoding="utf-8")
    mermaid_blocks = re.findall(r"```mermaid\s", arch_text)
    assert len(mermaid_blocks) >= 7


def test_no_hardcoded_local_paths_or_secrets_in_runtime_sources() -> None:
    path_pat = re.compile(r"F:[\\/]MNU|/content/drive|C:[\\/]Users", re.IGNORECASE)
    secret_pat = re.compile(
        r"hf_[A-Za-z0-9]{15,}|ghp_[A-Za-z0-9]{15,}|AIza[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9]{20,}"
    )

    for folder in ("src", "backend", "scripts", "configs", "frontend/src"):
        for f in (PROJECT_ROOT / folder).rglob("*"):
            if not f.is_file() or "__pycache__" in f.parts:
                continue
            if f.name == "finalEvaluationData.json" or f.name == "test_phase10_release.py":
                continue
            txt = f.read_text(encoding="utf-8", errors="ignore")
            assert not path_pat.search(txt), f"Hardcoded path in {f.relative_to(PROJECT_ROOT)}"
            assert not secret_pat.search(txt), f"Potential exposed secret in {f.relative_to(PROJECT_ROOT)}"


def test_gitignore_excludes_weights_datasets_root_duplicate_but_keeps_notebooks() -> None:
    rules = parse_gitignore(PROJECT_ROOT / ".gitignore")
    must_ignore = [
        ".venv/Lib/site-packages/foo.py",
        "models/byt5_short_expanded_v1/model.safetensors",
        "checkpoints/byt5_short_expanded_v1/latest.pt",
        "data/raw/sentiment/astd/Tweets.txt",
        "data/splits/test.csv",
        "frontend/node_modules/react/index.js",
        "MasriNLP_Final_Model.zip",
        "masrinlp-10b-kaggle-resume-extracted.ipynb",
        "backend/.env",
    ]
    for rel in must_ignore:
        assert is_ignored(rel, rules)[0], f"Expected ignored by .gitignore: {rel}"

    must_track = [
        "README.md",
        "requirements.txt",
        "requirements-lock.txt",
        "notebooks/kaggle/masrinlp-10b-kaggle-resume-extracted.ipynb",
        "models/.gitkeep",
        "data/splits/.gitkeep",
        "src/engine/engine.py",
        "backend/app/main.py",
        "frontend/src/App.tsx",
    ]
    for rel in must_track:
        assert not is_ignored(rel, rules)[0], f"Unexpectedly ignored by .gitignore: {rel}"


def test_mcnemar_scientific_precision_and_historical_snapshot() -> None:
    # Verify extreme survival p-value never collapses to 0.0
    yt = np.array([1] * 240)
    pa = np.array([1] * 182 + [0] * 58)
    pb = np.array([0] * 182 + [1] * 58)
    for fn in (sent_mcnemar, intent_mcnemar):
        res = fn(yt, pa, pb)
        assert res["p_value"] > 0.0
        assert res["p_value_scientific"] == "2.0281e-15"
        assert res["log10_p"] < -14.0

    # Verify updated Phase 09 artifacts & preserved historical snapshot
    snap = PROJECT_ROOT / "results" / "release" / "historical_phase09_mcnemar_before_fix.json"
    assert snap.is_file()
    smet = json.loads((PROJECT_ROOT / "results" / "final_evaluation" / "sentiment_test_metrics.json").read_text(encoding="utf-8"))
    imet = json.loads((PROJECT_ROOT / "results" / "final_evaluation" / "intent_test_metrics.json").read_text(encoding="utf-8"))
    for rec in smet["paired_significance_mcnemar"].values():
        assert rec["p_value"] > 0.0 and "p_value_scientific" in rec
    for rec in imet["paired_significance_mcnemar"].values():
        assert rec["p_value"] > 0.0 and "p_value_scientific" in rec


def test_portable_execution_from_external_working_directory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert Path(os.getcwd()) == tmp_path

    # CPU-only engine test outside repo root
    engine = create_engine(pipeline_profile="improved", sentiment_backend="classical", intent_backend="classical", device="cpu")
    res = engine.analyze(
        "الخدمة كويسة جدا النهاردة",
        tasks=["language_detection", "normalization", "sentiment"],
    ).to_dict()
    assert res["sentiment"]["status"] == "completed"
    assert res["is_simulation"] is False

    # FastAPI app initialized outside repo root
    app = create_app(settings=BackendSettings(enable_request_metadata_logging=False, default_device="cpu"))
    with TestClient(app) as client:
        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"
        r_ready = client.get("/api/v1/ready")
        assert r_ready.status_code == 200
        assert r_ready.json()["ready"] is True
