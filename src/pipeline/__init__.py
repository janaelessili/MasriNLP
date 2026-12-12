"""End-to-end Egyptian Arabic and Franco language processing pipeline."""

from src.pipeline.processor import (
    DEFAULT_CONFIG_PATH,
    MasriNLPPipeline,
    PipelineResult,
    resolve_downstream_text_context,
)

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "MasriNLPPipeline",
    "PipelineResult",
    "resolve_downstream_text_context",
]
