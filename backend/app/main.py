"""FastAPI application factory with lifespan engine management, CORS, and OpenAPI docs."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import BackendSettings, get_settings
from backend.app.exceptions.handlers import register_exception_handlers
from backend.app.middleware.observability import ObservabilityMiddleware
from backend.app.routes import (
    analysis_router,
    health_router,
    intent_router,
    language_router,
    models_router,
    normalization_router,
    sentiment_router,
    transliteration_router,
)
from backend.app.services.inference_service import InferenceService

OPENAPI_TAGS = [
    {"name": "System & Health", "description": "Server liveness, readiness, and local artifact checks without eager weight loading."},
    {"name": "Discovery & Metadata", "description": "Model registry metadata, capability limits, and bilingual MASSIVE taxonomy."},
    {"name": "NLP Analysis", "description": "Unified single-pass NLP orchestration sharing detection & conditional ByT5 execution."},
    {"name": "Single-Task NLP Endpoints", "description": "Task-focused endpoints executing strictly needed MasriEngine stages."},
]


def create_app(
    *,
    settings: Optional[BackendSettings] = None,
    inference_service: Optional[InferenceService] = None,
) -> FastAPI:
    """Construct the MasriNLP FastAPI application with single-process lifespan lifecycle."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = inference_service or InferenceService(cfg)
        svc.startup()
        app.state.inference_service = svc
        try:
            yield
        finally:
            svc.shutdown()

    app = FastAPI(
        title=cfg.app_name,
        description=cfg.app_description,
        version=cfg.app_version,
        openapi_tags=OPENAPI_TAGS,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # Explicit localhost CORS allowlist for the upcoming React frontend
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )

    app.add_middleware(
        ObservabilityMiddleware,
        max_request_bytes=cfg.max_request_bytes,
        log_file=cfg.log_file,
        enable_logging=cfg.enable_request_metadata_logging,
    )

    register_exception_handlers(app)

    prefix = cfg.api_prefix
    for r in (
        health_router,
        models_router,
        analysis_router,
        language_router,
        transliteration_router,
        normalization_router,
        sentiment_router,
        intent_router,
    ):
        app.include_router(r, prefix=prefix)

    return app


app = create_app()
