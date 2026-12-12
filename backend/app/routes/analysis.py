"""Unified single-pass NLP analysis endpoint (`POST /api/v1/analyze`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.app.dependencies import get_inference_service
from backend.app.schemas.requests import AnalysisRequest
from backend.app.schemas.responses import ErrorResponse, UnifiedAnalysisResponse
from backend.app.services.inference_service import InferenceService

router = APIRouter(tags=["NLP Analysis"])


@router.post(
    "/analyze",
    response_model=UnifiedAnalysisResponse,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Unified Single-Pass MasriNLP Analysis",
    description=(
        "Executes shared single-pass language detection, code-switching protection, conditional ByT5 Franco transliteration, "
        "Egyptian Arabic display normalization, sentiment classification, and MASSIVE 60-class intent + scope evaluation. "
        "Requested subsets skip unused stages cleanly without loading unneeded model weights."
    ),
)
async def analyze_text(
    request: Request,
    body: AnalysisRequest,
    service: InferenceService = Depends(get_inference_service),
) -> UnifiedAnalysisResponse:
    result = await service.run_analysis(body, tasks=body.tasks)
    request.state.devices_used = result.get("devices_used")
    request.state.fallback_count = len(result.get("fallback_events", []))
    return UnifiedAnalysisResponse(**result)
