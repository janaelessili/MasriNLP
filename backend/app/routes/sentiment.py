"""Sentiment analysis endpoint (`POST /api/v1/sentiment`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.app.dependencies import get_inference_service
from backend.app.schemas.requests import SingleTaskRequest
from backend.app.schemas.responses import ErrorResponse, UnifiedAnalysisResponse
from backend.app.services.inference_service import InferenceService
from src.engine import TASK_SENTIMENT

router = APIRouter(tags=["Single-Task NLP Endpoints"])


@router.post(
    "/sentiment",
    response_model=UnifiedAnalysisResponse,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Egyptian Arabic & Franco Sentiment Analysis",
    description=(
        "Classifies text into `POSITIVE`, `NEGATIVE`, `MIXED`, or `OBJECTIVE` via fine-tuned AraBERTv02-Twitter or Logistic Regression. "
        "Skips ByT5 on pure Arabic/English text."
    ),
)
async def analyze_sentiment(
    request: Request,
    body: SingleTaskRequest,
    service: InferenceService = Depends(get_inference_service),
) -> UnifiedAnalysisResponse:
    result = await service.run_analysis(body, tasks=[TASK_SENTIMENT])
    request.state.devices_used = result.get("devices_used")
    request.state.fallback_count = len(result.get("fallback_events", []))
    return UnifiedAnalysisResponse(**result)
