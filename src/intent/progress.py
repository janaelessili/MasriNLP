"""Atomic Phase 05 progress tracking in JSON and Markdown for interruption recovery."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROGRESS_JSON = PROJECT_ROOT / "results" / "intent" / "phase05_progress.json"
DEFAULT_PROGRESS_MD = PROJECT_ROOT / "docs" / "PHASE_05_PROGRESS.md"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def update_phase05_progress(
    *,
    completed_tasks: List[str],
    current_stage: str,
    remaining_tasks: List[str],
    recovery_command: str,
    active_training_process: Optional[str] = None,
    latest_checkpoint_path: Optional[str] = None,
    latest_optimizer_step: Optional[int] = None,
    best_metrics: Optional[Dict[str, Any]] = None,
    blockers: Optional[List[str]] = None,
    notes: Optional[str] = None,
    json_path: Path = DEFAULT_PROGRESS_JSON,
    md_path: Path = DEFAULT_PROGRESS_MD,
) -> Dict[str, Any]:
    """Atomically persist machine-readable and human-readable Phase 05 recovery state."""
    payload: Dict[str, Any] = {
        "phase": "05",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "current_stage": current_stage,
        "completed_tasks": list(completed_tasks),
        "remaining_tasks": list(remaining_tasks),
        "active_training_process": active_training_process or "None",
        "latest_checkpoint_path": latest_checkpoint_path or "None",
        "latest_optimizer_step": latest_optimizer_step,
        "best_recorded_metrics": best_metrics or {},
        "exact_recovery_command": recovery_command,
        "blockers": list(blockers or []),
        "notes": notes or "",
    }
    _atomic_write_text(json_path, json.dumps(payload, indent=2, ensure_ascii=False))

    lines: List[str] = [
        "# MasriNLP — Phase 05 Recovery & Execution Progress",
        "",
        f"- **Updated (UTC):** `{payload['updated_at_utc']}`",
        f"- **Current Execution Stage:** `{payload['current_stage']}`",
        f"- **Active Training Process:** `{payload['active_training_process']}`",
        f"- **Latest Saved Checkpoint Path:** `{payload['latest_checkpoint_path']}`",
        f"- **Latest Saved Optimizer Step:** `{payload['latest_optimizer_step']}`",
        "",
        "## Completed Tasks",
    ]
    for item in payload["completed_tasks"]:
        lines.append(f"- [x] {item}")
    if not payload["completed_tasks"]:
        lines.append("- *(None yet)*")

    lines.extend(["", "## Best Recorded Metrics"])
    if payload["best_recorded_metrics"]:
        lines.append("```json")
        lines.append(json.dumps(payload["best_recorded_metrics"], indent=2, ensure_ascii=False))
        lines.append("```")
    else:
        lines.append("- *(No training or evaluation metrics recorded yet)*")

    lines.extend(["", "## Remaining Tasks"])
    for item in payload["remaining_tasks"]:
        lines.append(f"- [ ] {item}")
    if not payload["remaining_tasks"]:
        lines.append("- *(None — Phase 05 complete)*")

    lines.extend([
        "",
        "## Exact Recovery Command",
        "```powershell",
        payload["exact_recovery_command"],
        "```",
        "",
        "## Blockers",
    ])
    if payload["blockers"]:
        for b in payload["blockers"]:
            lines.append(f"- {b}")
    else:
        lines.append("- None")

    if payload["notes"]:
        lines.extend(["", "## Notes", payload["notes"]])

    _atomic_write_text(md_path, "\n".join(lines) + "\n")
    return payload
