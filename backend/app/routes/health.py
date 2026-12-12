"""Health and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from backend.app.dependencies import get_inference_service
from backend.app.schemas.responses import HealthResponse, ReadyResponse
from backend.app.services.inference_service import InferenceService

router = APIRouter(tags=["System & Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness Check",
    description="Lightweight server health probe. Never triggers lazy model loading.",
)
async def health_check(
    service: InferenceService = Depends(get_inference_service),
) -> HealthResponse:
    return service.get_health()


@router.get(
    "/ready",
    response_model=ReadyResponse,
    responses={503: {"model": ReadyResponse, "description": "Engine uninitialized or required local artifacts missing/failed."}},
    summary="Readiness & Artifact Verification",
    description=(
        "Reports engine initialization status and local model file availability without loading lazy weights. "
        "Explicitly distinguishes `unloaded_lazy`, `loaded`, `missing`, and `failed` states."
    ),
)
async def readiness_check(
    response: Response,
    service: InferenceService = Depends(get_inference_service),
) -> ReadyResponse:
    ready_payload = service.get_readiness()
    if not ready_payload.ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ready_payload
