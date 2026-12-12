"""Language and script detection endpoint (`POST /api/v1/detect-language`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.app.dependencies import get_inference_service
from backend.app.schemas.requests import SingleTaskRequest
from backend.app.schemas.responses import ErrorResponse, UnifiedAnalysisResponse
from backend.app.services.inference_service import InferenceService
from src.engine import TASK_LANGUAGE_DETECTION

router = APIRouter(tags=["Single-Task NLP Endpoints"])


@router.post(
    "/detect-language",
    response_model=UnifiedAnalysisResponse,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Token & Sentence Script/Language Detection",
    description="Deterministic script & token classification (Arabic, Franco, English, URL, email, number, ambiguity) without loading neural models.",
)
async def detect_language(
    request: Request,
    body: SingleTaskRequest,
    service: InferenceService = Depends(get_inference_service),
) -> UnifiedAnalysisResponse:
    result = await service.run_analysis(body, tasks=[TASK_LANGUAGE_DETECTION])
    request.state.devices_used = result.get("devices_used")
    request.state.fallback_count = len(result.get("fallback_events", []))
    return UnifiedAnalysisResponse(**result)
