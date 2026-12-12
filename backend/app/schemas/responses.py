"""Pydantic response schemas matching MasriEngine v1.0.0 and public system endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class ErrorResponse(BaseModel):
    """Sanitized uniform JSON error envelope (never exposes Python tracebacks or disk paths)."""

    model_config = ConfigDict(extra="ignore")

    error: str = Field(..., description="Machine-readable sanitized error code.")
    message: str = Field(..., description="Human-readable error description.")
    status_code: int = Field(..., description="HTTP status code.")
    request_id: Optional[str] = Field(default=None, description="Request identifier for correlation.")
    details: Optional[List[Dict[str, Any]]] = Field(default=None, description="Optional validation field errors.")


class HealthResponse(BaseModel):
    """Lightweight liveness check (never loads ML weights)."""

    status: str = Field(..., examples=["ok"])
    service: str = Field(..., examples=["masrinlp-api"])
    version: str = Field(..., examples=["1.0.0"])
    schema_version: str = Field(..., examples=["1.0.0"])
    uptime_s: float = Field(..., ge=0.0)


class ComponentState(BaseModel):
    """Public-safe status for an individual NLP model/pipeline component."""

    name: str
    task: str
    state: str = Field(..., description="One of: `unloaded_lazy`, `loaded`, `missing`, `failed`.")
    artifacts_present: bool
    device: Optional[str] = None
    load_count: int = 0
    error: Optional[str] = None


class ReadyResponse(BaseModel):
    """Readiness check validating initialization state and artifact availability without loading weights."""

    ready: bool
    initialization_state: str = Field(..., description="One of: `ready`, `initializing`, `degraded`, `failed`.")
    cuda_available: bool
    active_requests: int
    max_concurrent_requests: int
    queued_requests: int
    max_queued_requests: int
    components: Dict[str, ComponentState]
    warnings: List[str] = Field(default_factory=list)


class ModelMetadataItem(BaseModel):
    """Public-safe metadata entry without exposing local filesystem paths."""

    model_key: str
    task: str
    architecture: str
    backend: str
    state: str = Field(..., description="One of: `unloaded_lazy`, `loaded`, `missing`, `failed`.")
    artifacts_present: bool
    device: Optional[str] = None
    load_count: int = 0
    validated_metrics: Dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class ModelsInventoryResponse(BaseModel):
    """Inventory of available models and live process reuse statistics."""

    schema_version: str
    engine_initialized: bool
    models: List[ModelMetadataItem]
    resources: Dict[str, Any] = Field(default_factory=dict)


class CapabilitiesResponse(BaseModel):
    """Public discovery document describing supported tasks, backends, limits, and caveats."""

    schema_version: str
    supported_tasks: List[str]
    supported_pipeline_profiles: List[str]
    supported_devices: List[str]
    supported_sentiment_backends: List[str]
    supported_intent_backends: List[str]
    max_input_chars: int
    max_request_bytes: int
    max_concurrent_requests: int
    sentiment_labels: List[str]
    intent_count: int
    scenario_count: int
    prediction_statuses: List[str]
    actionability_statuses: List[str]
    execute_external_actions: bool
    scores_calibrated: bool
    caveats: List[str]


class ScenarioItemResponse(BaseModel):
    scenario_id: int
    scenario: str
    english_label: str
    arabic_label: str


class IntentItemResponse(BaseModel):
    intent_id: int
    intent: str
    scenario_id: int
    scenario: str
    intent_english: str
    intent_arabic: str


class IntentsTaxonomyResponse(BaseModel):
    """Official MASSIVE taxonomy plus separate confidence & Phase 06 actionability statuses."""

    total_intents: int
    total_scenarios: int
    scenarios: List[ScenarioItemResponse]
    intents: List[IntentItemResponse]
    prediction_statuses: List[str]
    actionability_statuses: List[str]


class UnifiedAnalysisResponse(BaseModel):
    """Complete Phase 06 `MasriEngine` JSON response envelope (`v1.0.0`)."""

    model_config = ConfigDict(extra="allow")

    request_id: str
    schema_version: str
    pipeline_profile: str
    original_text: str
    detected_language: str
    language_spans: List[Dict[str, Any]]
    raw_transliteration: str
    code_switching_output: str
    normalized_text: str
    protected_tokens: List[Dict[str, Any]]
    sentiment: Dict[str, Any]
    intent: Dict[str, Any]
    scenario: str
    top_intents: List[Dict[str, Any]]
    prediction_status: Dict[str, Any]
    task_statuses: Dict[str, str]
    warnings: List[str]
    models_used: Dict[str, Optional[str]]
    devices_used: Dict[str, Optional[str]]
    fallback_events: List[Dict[str, str]]
    timing_breakdown_ms: Dict[str, float]
    total_processing_time_ms: float
    is_simulation: bool
