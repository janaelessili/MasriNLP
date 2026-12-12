"""Versioned response dataclasses and schema helpers for the Unified MasriNLP Engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

ENGINE_SCHEMA_VERSION = "1.0.0"

TASK_LANGUAGE_DETECTION = "language_detection"
TASK_TRANSLITERATION = "transliteration"
TASK_NORMALIZATION = "normalization"
TASK_SENTIMENT = "sentiment"
TASK_INTENT = "intent"
TASK_FULL = "full"

SUPPORTED_ENGINE_TASKS: Tuple[str, ...] = (
    TASK_LANGUAGE_DETECTION,
    TASK_TRANSLITERATION,
    TASK_NORMALIZATION,
    TASK_SENTIMENT,
    TASK_INTENT,
    TASK_FULL,
)


def skipped_task_payload(reason: str = "Task not requested") -> Dict[str, Any]:
    """Standard explicit marker for skipped downstream tasks."""
    return {"status": "skipped", "reason": reason}


@dataclass(frozen=True)
class UnifiedAnalysisResult:
    """Complete JSON-serializable Phase 06 unified NLP engine output."""

    request_id: str
    schema_version: str
    original_text: str
    detected_language: str
    language_spans: Tuple[Dict[str, Any], ...]
    raw_transliteration: str
    code_switching_output: str
    normalized_text: str
    protected_tokens: Tuple[Dict[str, Any], ...]
    sentiment: Dict[str, Any]
    intent: Dict[str, Any]
    scenario: str
    top_intents: Tuple[Dict[str, Any], ...]
    prediction_status: Dict[str, Any]
    warnings: Tuple[str, ...]
    models_used: Dict[str, Optional[str]]
    devices_used: Dict[str, Optional[str]]
    fallback_events: Tuple[Dict[str, str], ...]
    timing_breakdown_ms: Dict[str, float]
    total_processing_time_ms: float
    is_simulation: bool = False
    task_statuses: Optional[Dict[str, str]] = None
    pipeline_profile: str = "improved"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize unified response strictly as JSON-safe primitives."""
        payload: Dict[str, Any] = {
            "request_id": self.request_id,
            "schema_version": self.schema_version,
            "pipeline_profile": self.pipeline_profile,
            "original_text": self.original_text,
            "detected_language": self.detected_language,
            "language_spans": list(self.language_spans),
            "raw_transliteration": self.raw_transliteration,
            "code_switching_output": self.code_switching_output,
            "normalized_text": self.normalized_text,
            "protected_tokens": list(self.protected_tokens),
            "sentiment": dict(self.sentiment),
            "intent": dict(self.intent),
            "scenario": self.scenario,
            "top_intents": list(self.top_intents),
            "prediction_status": dict(self.prediction_status),
            "warnings": list(self.warnings),
            "models_used": dict(self.models_used),
            "devices_used": dict(self.devices_used),
            "fallback_events": [dict(e) for e in self.fallback_events],
            "timing_breakdown_ms": dict(self.timing_breakdown_ms),
            "total_processing_time_ms": round(self.total_processing_time_ms, 2),
            "is_simulation": self.is_simulation,
        }
        if self.task_statuses is not None:
            payload["task_statuses"] = dict(self.task_statuses)
        return payload
