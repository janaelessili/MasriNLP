"""FastAPI dependencies retrieving shared InferenceService cleanly."""

from __future__ import annotations

from fastapi import Request

from backend.app.exceptions.handlers import BackendAPIError
from backend.app.services.inference_service import InferenceService


def get_inference_service(request: Request) -> InferenceService:
    """Return the lifespan-initialized InferenceService singleton from app.state."""
    svc = getattr(request.app.state, "inference_service", None)
    if svc is None:
        raise BackendAPIError(
            error="engine_uninitialized",
            message="MasriNLP inference service is not initialized.",
            status_code=503,
        )
    return svc
