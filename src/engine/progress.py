"""Atomic Phase 06 recovery and execution progress tracker."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROGRESS_JSON = PROJECT_ROOT / "results" / "engine" / "phase06_progress.json"
DEFAULT_PROGRESS_MD = PROJECT_ROOT / "docs" / "PHASE_06_PROGRESS.md"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def update_phase06_progress(
    *,
    current_stage: str,
    files_created_or_modified: List[str],
    completed_verification_steps: List[str],
    pending_tasks: List[str],
    evaluation_results: Optional[Dict[str, Any]] = None,
    blockers: Optional[List[str]] = None,
    recovery_instructions: str,
    json_path: Path = DEFAULT_PROGRESS_JSON,
    md_path: Path = DEFAULT_PROGRESS_MD,
) -> Dict[str, Any]:
    """Persist Phase 06 progress atomically in JSON and Markdown."""
    payload: Dict[str, Any] = {
        "phase": "06",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "current_stage": current_stage,
        "files_created_or_modified": list(files_created_or_modified),
        "completed_verification_steps": list(completed_verification_steps),
        "pending_tasks": list(pending_tasks),
        "evaluation_results": evaluation_results or {},
        "blockers": list(blockers or []),
        "recovery_instructions": recovery_instructions,
    }
    _atomic_write_text(json_path, json.dumps(payload, indent=2, ensure_ascii=False))

    lines: List[str] = [
        "# MasriNLP — Phase 06 Recovery & Execution Progress",
        "",
        f"- **Updated (UTC):** `{payload['updated_at_utc']}`",
        f"- **Current Stage:** `{payload['current_stage']}`",
        "",
        "## Completed Verification Steps",
    ]
    for s in payload["completed_verification_steps"]:
        lines.append(f"- [x] {s}")
    if not payload["completed_verification_steps"]:
        lines.append("- *(None yet)*")

    lines.extend(["", "## Files Created or Modified"])
    for f in payload["files_created_or_modified"]:
        lines.append(f"- `{f}`")
    if not payload["files_created_or_modified"]:
        lines.append("- *(None yet)*")

    lines.extend(["", "## Pending Tasks"])
    for t in payload["pending_tasks"]:
        lines.append(f"- [ ] {t}")
    if not payload["pending_tasks"]:
        lines.append("- *(None — Phase 06 complete)*")

    lines.extend(["", "## Evaluation Results"])
    if payload["evaluation_results"]:
        lines.append("```json")
        lines.append(json.dumps(payload["evaluation_results"], indent=2, ensure_ascii=False))
        lines.append("```")
    else:
        lines.append("- *(Pending)*")

    lines.extend(["", "## Blockers"])
    if payload["blockers"]:
        for b in payload["blockers"]:
            lines.append(f"- {b}")
    else:
        lines.append("- None")

    lines.extend([
        "",
        "## Recovery Instructions",
        "```powershell",
        payload["recovery_instructions"],
        "```",
    ])
    _atomic_write_text(md_path, "\n".join(lines) + "\n")
    return payload
