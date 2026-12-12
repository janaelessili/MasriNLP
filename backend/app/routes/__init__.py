"""API v1 router exports."""

from backend.app.routes.analysis import router as analysis_router
from backend.app.routes.health import router as health_router
from backend.app.routes.intent import router as intent_router
from backend.app.routes.language import router as language_router
from backend.app.routes.models import router as models_router
from backend.app.routes.normalization import router as normalization_router
from backend.app.routes.sentiment import router as sentiment_router
from backend.app.routes.transliteration import router as transliteration_router

__all__ = [
    "analysis_router",
    "health_router",
    "intent_router",
    "language_router",
    "models_router",
    "normalization_router",
    "sentiment_router",
    "transliteration_router",
]
