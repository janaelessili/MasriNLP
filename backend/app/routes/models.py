"""Public model metadata, capabilities, and MASSIVE intent taxonomy endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.dependencies import get_inference_service
from backend.app.schemas.responses import (
    CapabilitiesResponse,
    IntentsTaxonomyResponse,
    ModelsInventoryResponse,
)
from backend.app.services.inference_service import InferenceService

router = APIRouter(tags=["Discovery & Metadata"])


@router.get(
    "/models",
    response_model=ModelsInventoryResponse,
    summary="Loaded & Available Models",
    description="Returns public-safe model architectures, lazy/loaded/missing states, reuse load counts, and validation metrics without local disk paths.",
)
async def list_models(
    service: InferenceService = Depends(get_inference_service),
) -> ModelsInventoryResponse:
    return service.get_models_inventory()


@router.get(
    "/capabilities",
    response_model=CapabilitiesResponse,
    summary="Server Capabilities & Limitations",
    description="Returns allowlisted tasks, pipeline profiles, device/backend selectors, input limits, and documented model caveats.",
)
async def get_capabilities(
    service: InferenceService = Depends(get_inference_service),
) -> CapabilitiesResponse:
    return service.get_capabilities()


@router.get(
    "/intents",
    response_model=IntentsTaxonomyResponse,
    summary="Official MASSIVE Intent Taxonomy & Scope Statuses",
    description="Returns all 60 official MASSIVE intents and 18 scenarios in English and Arabic alongside separate confidence & Phase 06 actionability statuses.",
)
async def get_intents(
    service: InferenceService = Depends(get_inference_service),
) -> IntentsTaxonomyResponse:
    return service.get_intents_taxonomy()
