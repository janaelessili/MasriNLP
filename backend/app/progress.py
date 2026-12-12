"""Atomic Phase 07 recovery and execution progress tracker."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROGRESS_JSON = PROJECT_ROOT / "results" / "backend" / "phase07_progress.json"
DEFAULT_PROGRESS_MD = PROJECT_ROOT / "docs" / "PHASE_07_PROGRESS.md"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def update_phase07_progress(
    *,
    current_task: str,
    completed_work: List[str],
    files_changed: List[str],
    running_server_state: str,
    server_pid: Optional[int],
    server_port: Optional[int],
    test_status: str,
    remaining_tasks: List[str],
    recovery_instructions: str,
    blockers: Optional[List[str]] = None,
    json_path: Path = DEFAULT_PROGRESS_JSON,
    md_path: Path = DEFAULT_PROGRESS_MD,
) -> Dict[str, Any]:
    """Persist Phase 07 progress atomically in JSON and Markdown."""
    payload: Dict[str, Any] = {
        "phase": "07",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "current_task": current_task,
        "completed_work": list(completed_work),
        "files_changed": list(files_changed),
        "running_server_state": running_server_state,
        "server_pid": server_pid,
        "server_port": server_port,
        "test_status": test_status,
        "remaining_tasks": list(remaining_tasks),
        "recovery_instructions": recovery_instructions,
        "blockers": list(blockers or []),
    }
    _atomic_write_text(json_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    lines: List[str] = [
        "# MasriNLP — Phase 07 Recovery & Execution Progress",
        "",
        f"- **Updated (UTC):** `{payload['updated_at_utc']}`",
        f"- **Current Task:** `{payload['current_task']}`",
        f"- **Running Server State:** `{payload['running_server_state']}` (PID: `{payload['server_pid']}`, Port: `{payload['server_port']}`)",
        f"- **Test Status:** `{payload['test_status']}`",
        "",
        "## Completed Work",
    ]
    for item in payload["completed_work"]:
        lines.append(f"- [x] {item}")
    if not payload["completed_work"]:
        lines.append("- *(None yet)*")

    lines.extend(["", "## Files Created or Modified"])
    for f in payload["files_changed"]:
        lines.append(f"- `{f}`")
    if not payload["files_changed"]:
        lines.append("- *(None yet)*")

    lines.extend(["", "## Remaining Tasks"])
    for t in payload["remaining_tasks"]:
        lines.append(f"- [ ] {t}")
    if not payload["remaining_tasks"]:
        lines.append("- *(None — Phase 07 complete)*")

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
