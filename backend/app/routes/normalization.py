"""Egyptian Arabic normalization endpoint (`POST /api/v1/normalize`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.app.dependencies import get_inference_service
from backend.app.schemas.requests import SingleTaskRequest
from backend.app.schemas.responses import ErrorResponse, UnifiedAnalysisResponse
from backend.app.services.inference_service import InferenceService
from src.engine import TASK_NORMALIZATION

router = APIRouter(tags=["Single-Task NLP Endpoints"])


@router.post(
    "/normalize",
    response_model=UnifiedAnalysisResponse,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Conservative Egyptian Arabic Display Normalization",
    description="Applies conservative Unicode, orthography, negation-preserving, and proclitic-preserving display normalization without loading neural weights.",
)
async def normalize_text(
    request: Request,
    body: SingleTaskRequest,
    service: InferenceService = Depends(get_inference_service),
) -> UnifiedAnalysisResponse:
    result = await service.run_analysis(body, tasks=[TASK_NORMALIZATION])
    request.state.devices_used = result.get("devices_used")
    request.state.fallback_count = len(result.get("fallback_events", []))
    return UnifiedAnalysisResponse(**result)
