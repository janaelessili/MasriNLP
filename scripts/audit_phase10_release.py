"""Phase 10 release audit: model SHA-256 inventory, .gitignore tracked vs excluded audit, and repo size estimation."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RELEASE_DIR = PROJECT_ROOT / "results" / "release"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_gitignore(gitignore_path: Path) -> List[Tuple[bool, str]]:
    rules: List[Tuple[bool, str]] = []
    for raw in gitignore_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        neg = line.startswith("!")
        pat = line[1:] if neg else line
        rules.append((neg, pat))
    return rules


def matches_pattern(rel_posix: str, pat: str) -> bool:
    anchored = pat.startswith("/")
    p = pat.lstrip("/")
    is_dir_rule = p.endswith("/")
    p_clean = p.rstrip("/")
    parts = rel_posix.split("/")

    if is_dir_rule:
        # Directory match anywhere unless anchored
        if "/" in p_clean or anchored:
            return rel_posix == p_clean or rel_posix.startswith(p_clean + "/")
        return any(seg == p_clean for seg in parts[:-1])

    if "/" in p_clean or anchored:
        # Handle pattern ending with /* matching descendants inside directory
        if p_clean.endswith("/*"):
            prefix = p_clean[:-2]
            if rel_posix.startswith(prefix + "/"):
                return True
        return fnmatch.fnmatch(rel_posix, p_clean) or fnmatch.fnmatch("/".join(parts[: p_clean.count("/") + 1]), p_clean)

    # Unanchored filename/glob matches basename OR any ancestor directory name
    return fnmatch.fnmatch(parts[-1], p_clean) or any(fnmatch.fnmatch(seg, p_clean) for seg in parts[:-1])


def is_ignored(rel_posix: str, rules: List[Tuple[bool, str]]) -> Tuple[bool, str]:
    ignored = False
    matched_rule = ""
    for neg, pat in rules:
        if matches_pattern(rel_posix, pat):
            ignored = not neg
            matched_rule = ("!" if neg else "") + pat
    return ignored, matched_rule


def main() -> None:
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    rules = parse_gitignore(PROJECT_ROOT / ".gitignore")

    # 1. Complete SHA-256 inventory of all files under models/ (or reuse if --reuse-checksums passed & file exists)
    checksums_path = RELEASE_DIR / "model_artifacts_checksums.json"
    if "--reuse-checksums" in sys.argv and checksums_path.is_file():
        models_total_bytes = json.loads(checksums_path.read_text(encoding="utf-8"))["total_models_bytes"]
    else:
        model_manifest: Dict[str, List[Dict[str, Any]]] = {}
        models_total_bytes = 0
        for f in sorted((PROJECT_ROOT / "models").rglob("*")):
            if f.is_file() and f.name != ".gitkeep":
                rel = f.relative_to(PROJECT_ROOT).as_posix()
                parts = rel.split("/")
                group = "/".join(parts[:3]) if parts[1] in {"sentiment", "intent", "pretrained"} and len(parts) > 3 else "/".join(parts[:2])
                sz = f.stat().st_size
                models_total_bytes += sz
                model_manifest.setdefault(group, []).append(
                    {"path": rel, "size_bytes": sz, "size_mb": round(sz / (1024**2), 3), "sha256": sha256_file(f)}
                )
        checksums_path.write_text(
            json.dumps({"total_models_bytes": models_total_bytes, "total_models_gb": round(models_total_bytes / (1024**3), 4), "groups": model_manifest}, indent=2),
            encoding="utf-8",
        )

    # 2. Simulate Git tracked vs excluded inventory with fast os.walk pruning for massive ignored cache/venv trees
    tracked_by_top: Dict[str, Dict[str, Any]] = {}
    excluded_by_top: Dict[str, Dict[str, Any]] = {}
    tracked_files: List[Dict[str, Any]] = []
    large_tracked: List[Dict[str, Any]] = []
    tracked_bytes = 0
    excluded_bytes = 0
    prune_dir_names = {".venv", "node_modules", ".cache", ".tmp", ".pytest_cache", "__pycache__", ".ipynb_checkpoints"}

    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dir_rel = Path(dirpath).relative_to(PROJECT_ROOT).as_posix()
        # Fast aggregate bulk-pruned directories without evaluating .gitignore per nested wheel file
        kept_dirs: List[str] = []
        for d in sorted(dirnames):
            if d == ".git":
                continue
            if d in prune_dir_names:
                sub_path = Path(dirpath) / d
                sub_rel = d if dir_rel == "." else f"{dir_rel}/{d}"
                top = sub_rel.split("/")[0]
                ign, rule = is_ignored(sub_rel + "/dummy", rules)
                if ign:
                    sub_files, sub_bytes = 0, 0
                    for r, _, fs in os.walk(sub_path):
                        for fn in fs:
                            sub_files += 1
                            sub_bytes += (Path(r) / fn).stat().st_size
                    excluded_bytes += sub_bytes
                    b = excluded_by_top.setdefault(top, {"files": 0, "bytes": 0, "rules": set()})
                    b["files"] += sub_files
                    b["bytes"] += sub_bytes
                    b["rules"].add(rule)
                    continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames):
            f = Path(dirpath) / fn
            rel = f.relative_to(PROJECT_ROOT).as_posix()
            top = rel.split("/")[0] if "/" in rel else "(root)"
            sz = f.stat().st_size
            ign, rule = is_ignored(rel, rules)
            if ign:
                excluded_bytes += sz
                b = excluded_by_top.setdefault(top, {"files": 0, "bytes": 0, "rules": set()})
                b["files"] += 1
                b["bytes"] += sz
                b["rules"].add(rule)
            else:
                tracked_bytes += sz
                b = tracked_by_top.setdefault(top, {"files": 0, "bytes": 0})
                b["files"] += 1
                b["bytes"] += sz
                tracked_files.append({"path": rel, "bytes": sz})
                if sz >= 1024 * 1024:
                    large_tracked.append({"path": rel, "size_mb": round(sz / (1024**2), 3)})

    excl_clean = {k: {"files": v["files"], "bytes": v["bytes"], "mb": round(v["bytes"] / (1024**2), 2), "matched_rules": sorted(v["rules"])} for k, v in sorted(excluded_by_top.items())}
    track_clean = {k: {"files": v["files"], "bytes": v["bytes"], "mb": round(v["bytes"] / (1024**2), 3)} for k, v in sorted(tracked_by_top.items())}

    # 3. Inspect local data/custom files and HF cache readme snippets
    data_custom = sorted([(p.name, p.stat().st_size) for p in (PROJECT_ROOT / "data" / "custom").iterdir() if p.is_file()])
    hf_hub = PROJECT_ROOT / ".cache" / "huggingface" / "hub"
    hf_readmes: List[Dict[str, str]] = []
    if hf_hub.is_dir():
        for readme in sorted(hf_hub.glob("**/README.md")):
            hf_readmes.append({"path": str(readme.relative_to(PROJECT_ROOT)), "head": readme.read_text(encoding="utf-8", errors="ignore")[:700]})

    payload = {
        "tracked_total_files": len(tracked_files),
        "tracked_total_bytes": tracked_bytes,
        "tracked_total_mb": round(tracked_bytes / (1024**2), 3),
        "excluded_total_bytes": excluded_bytes,
        "excluded_total_gb": round(excluded_bytes / (1024**3), 3),
        "tracked_by_directory": track_clean,
        "excluded_by_directory": excl_clean,
        "large_tracked_ge_1mb": sorted(large_tracked, key=lambda x: -x["size_mb"]),
        "data_custom_files": [{"name": n, "bytes": s} for n, s in data_custom],
        "hf_cached_readmes_head": hf_readmes,
        "tracked_files_list": [x["path"] for x in tracked_files],
    }
    (RELEASE_DIR / "github_file_inventory.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"RELEASE_AUDIT_OK tracked_files={len(tracked_files)} tracked_mb={payload['tracked_total_mb']} "
        f"excluded_gb={payload['excluded_total_gb']} models_gb={round(models_total_bytes/(1024**3),3)} large_tracked={len(large_tracked)}"
    )


if __name__ == "__main__":
    main()
