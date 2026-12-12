"""Validated Pydantic request models with server-enforced allowlists and limits."""

from __future__ import annotations

import unicodedata
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.app.config import AllowedBackend, AllowedDevice, AllowedProfile, AllowedTask


def _validate_nlp_text(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Input text must be a UTF-8 string.")
    nfc = unicodedata.normalize("NFC", value)
    if not nfc.strip():
        raise ValueError("Input text must be a non-empty string after trimming whitespace.")
    if len(nfc) > 2000:
        raise ValueError(f"Input text exceeds maximum length of 2000 characters (got {len(nfc)}).")
    return value


class SingleTaskRequest(BaseModel):
    """Request body shared by single-purpose endpoints (`/detect-language`, `/transliterate`, `/normalize`, `/sentiment`, `/intent`)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "text": "ana 3ayza aroo7 el gam3a bokra",
                    "device": "auto",
                    "pipeline_profile": "improved",
                    "sentiment_backend": "auto",
                    "intent_backend": "auto",
                },
                {
                    "text": "الموبايل حلو بس البطارية ضعيفة",
                    "device": "auto",
                    "pipeline_profile": "improved",
                    "sentiment_backend": "transformer",
                    "intent_backend": "transformer",
                },
            ]
        },
    )

    text: str = Field(
        ...,
        min_length=1,
        description="Input text in Egyptian Arabic, Franco-Arabic (Arabizi), English, or code-switched form (max 2,000 NFC chars).",
    )
    device: AllowedDevice = Field(
        default="auto",
        description="Execution device allowlist (`auto`, `cpu`, `cuda`). Defaults to `auto` with explicit GPU-to-CPU fallback.",
    )
    pipeline_profile: AllowedProfile = Field(
        default="improved",
        description="Linguistic detection/code-switching/normalization profile (`improved` Phase 06 v2 or `legacy` Phase 03 v1).",
    )
    sentiment_backend: AllowedBackend = Field(
        default="auto",
        description="Sentiment classifier selector (`auto`, `transformer`, `classical`).",
    )
    intent_backend: AllowedBackend = Field(
        default="auto",
        description="Intent classifier selector (`auto`, `transformer`, `classical`).",
    )
    include_raw_transliteration: bool = Field(
        default=False,
        description="Optional research diagnostic flag: force an extra whole-sentence unprotected ByT5 pass when code-switching splits the text (slower).",
    )

    @field_validator("text")
    @classmethod
    def check_text_non_empty_and_length(cls, value: str) -> str:
        return _validate_nlp_text(value)


class AnalysisRequest(SingleTaskRequest):
    """Request body for `POST /api/v1/analyze` with explicit task routing."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "text": "ana 3andy meeting bokra el sa3a 8",
                    "tasks": [
                        "language_detection",
                        "transliteration",
                        "normalization",
                        "sentiment",
                        "intent",
                    ],
                    "device": "auto",
                    "sentiment_backend": "auto",
                    "intent_backend": "auto",
                    "pipeline_profile": "improved",
                },
                {
                    "text": "انا مبسوطة أوي بالنتيجة",
                    "tasks": ["full"],
                    "device": "auto",
                    "sentiment_backend": "auto",
                    "intent_backend": "auto",
                    "pipeline_profile": "improved",
                },
            ]
        },
    )

    tasks: Optional[List[AllowedTask]] = Field(
        default=None,
        min_length=1,
        description=(
            "Explicit list of engine tasks (`language_detection`, `transliteration`, `normalization`, "
            "`sentiment`, `intent`, or `full`). Defaults to full analysis when omitted."
        ),
    )

    @field_validator("tasks")
    @classmethod
    def check_unique_non_empty_tasks(cls, value: Optional[List[AllowedTask]]) -> Optional[List[AllowedTask]]:
        if value is not None and len(value) == 0:
            raise ValueError("`tasks` must contain at least one task name when provided.")
        return value
