"""Franco-to-Egyptian-Arabic transliteration & code-switching endpoint (`POST /api/v1/transliterate`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.app.dependencies import get_inference_service
from backend.app.schemas.requests import SingleTaskRequest
from backend.app.schemas.responses import ErrorResponse, UnifiedAnalysisResponse
from backend.app.services.inference_service import InferenceService
from src.engine import TASK_TRANSLITERATION

router = APIRouter(tags=["Single-Task NLP Endpoints"])


@router.post(
    "/transliterate",
    response_model=UnifiedAnalysisResponse,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Franco-Arabic Code-Switched Transliteration",
    description="Invokes fine-tuned `byt5_short_expanded_v1` solely on Franco spans while preserving English, URLs, emails, and numbers in order.",
)
async def transliterate_text(
    request: Request,
    body: SingleTaskRequest,
    service: InferenceService = Depends(get_inference_service),
) -> UnifiedAnalysisResponse:
    result = await service.run_analysis(body, tasks=[TASK_TRANSLITERATION])
    request.state.devices_used = result.get("devices_used")
    request.state.fallback_count = len(result.get("fallback_events", []))
    return UnifiedAnalysisResponse(**result)
