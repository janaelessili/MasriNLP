"""Pydantic v2 request and response schemas for MasriNLP FastAPI."""

from backend.app.schemas.requests import AnalysisRequest, SingleTaskRequest
from backend.app.schemas.responses import (
    CapabilitiesResponse,
    ErrorResponse,
    HealthResponse,
    IntentItemResponse,
    IntentsTaxonomyResponse,
    ModelMetadataItem,
    ModelsInventoryResponse,
    ReadyResponse,
    ScenarioItemResponse,
    UnifiedAnalysisResponse,
)

__all__ = [
    "AnalysisRequest",
    "CapabilitiesResponse",
    "ErrorResponse",
    "HealthResponse",
    "IntentItemResponse",
    "IntentsTaxonomyResponse",
    "ModelMetadataItem",
    "ModelsInventoryResponse",
    "ReadyResponse",
    "ScenarioItemResponse",
    "SingleTaskRequest",
    "UnifiedAnalysisResponse",
]
