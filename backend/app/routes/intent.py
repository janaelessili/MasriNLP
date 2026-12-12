"""Intent classification & scope assessment endpoint (`POST /api/v1/intent`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.app.dependencies import get_inference_service
from backend.app.schemas.requests import SingleTaskRequest
from backend.app.schemas.responses import ErrorResponse, UnifiedAnalysisResponse
from backend.app.services.inference_service import InferenceService
from src.engine import TASK_INTENT

router = APIRouter(tags=["Single-Task NLP Endpoints"])


@router.post(
    "/intent",
    response_model=UnifiedAnalysisResponse,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="MASSIVE 60-Class Intent Classification & Scope Assessment",
    description=(
        "Predicts bilingual MASSIVE intent & top-3 candidates alongside decoupled Phase 06 actionability/scope statuses "
        "(`in_scope_candidate`, `uncertain`, `ambiguous`, `possible_out_of_scope`, `possible_multi_intent`, `non_actionable_candidate`). "
        "Never executes external user actions."
    ),
)
async def classify_intent(
    request: Request,
    body: SingleTaskRequest,
    service: InferenceService = Depends(get_inference_service),
) -> UnifiedAnalysisResponse:
    result = await service.run_analysis(body, tasks=[TASK_INTENT])
    request.state.devices_used = result.get("devices_used")
    request.state.fallback_count = len(result.get("fallback_events", []))
    return UnifiedAnalysisResponse(**result)
