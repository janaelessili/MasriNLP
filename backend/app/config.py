"""Server configuration and validated allowlists for the MasriNLP FastAPI backend."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Literal, Tuple

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

AllowedDevice = Literal["auto", "cpu", "cuda"]
AllowedBackend = Literal["auto", "transformer", "classical"]
AllowedProfile = Literal["improved", "legacy"]
AllowedTask = Literal[
    "language_detection",
    "transliteration",
    "normalization",
    "sentiment",
    "intent",
    "full",
]


class BackendSettings(BaseSettings):
    """Environment-backed local development API settings bounded safely to localhost."""

    model_config = SettingsConfigDict(
        env_prefix="MASRINLP_API_",
        env_file=str(PROJECT_ROOT / "backend" / ".env"),
        extra="ignore",
    )

    app_name: str = "MasriNLP Local Inference API"
    app_description: str = (
        "Local FastAPI inference server exposing genuine trained Egyptian Arabic & Franco NLP "
        "models through the unified single-pass MasriEngine (ByT5 transliteration, AraBERTv02-Twitter "
        "sentiment, AraBERTv02-Twitter MASSIVE intent, and classical baselines)."
    )
    app_version: str = "1.0.0"
    schema_version: str = "1.0.0"
    api_prefix: str = "/api/v1"

    host: str = "127.0.0.1"
    port: int = 8000

    # Strict explicit CORS origins for the future local frontend (no wildcard with credentials)
    cors_origins: List[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    default_device: AllowedDevice = "auto"
    default_pipeline_profile: AllowedProfile = "improved"
    default_sentiment_backend: AllowedBackend = "auto"
    default_intent_backend: AllowedBackend = "auto"

    max_input_chars: int = 2000
    max_concurrent_requests: int = 4
    max_queued_requests: int = 4
    max_request_bytes: int = 32768
    min_cuda_free_mib: float = 700.0
    queue_wait_timeout_s: float = 5.0

    engine_config_path: Path = PROJECT_ROOT / "configs" / "engine.json"
    log_dir: Path = PROJECT_ROOT / "logs"
    log_file: Path = PROJECT_ROOT / "logs" / "backend_requests.jsonl"
    enable_request_metadata_logging: bool = True

    execute_external_actions: bool = False
    allow_auto_download: bool = False


ALLOWED_DEVICES: Tuple[str, ...] = ("auto", "cpu", "cuda")
ALLOWED_BACKENDS: Tuple[str, ...] = ("auto", "transformer", "classical")
ALLOWED_PROFILES: Tuple[str, ...] = ("improved", "legacy")


@lru_cache(maxsize=1)
def get_settings() -> BackendSettings:
    """Return cached BackendSettings instance."""
    return BackendSettings()
