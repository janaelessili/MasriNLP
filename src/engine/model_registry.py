"""Thread-safe shared lazy model registry reusing single instances across MasriEngine requests."""

from __future__ import annotations

import gc
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from src.intent import IntentClassifier
from src.pipeline import MasriNLPPipeline
from src.sentiment import SentimentClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ModelRegistry:
    """Thread-safe singleton holder for MasriNLPPipeline (lazy ByT5), SentimentClassifier, and IntentClassifier."""

    def __init__(
        self,
        *,
        pipeline_profile: str = "improved",
        sentiment_backend: str = "auto",
        intent_backend: str = "auto",
        device: str = "auto",
        sentiment_model_dir: Optional[Path | str] = None,
        intent_model_dir: Optional[Path | str] = None,
        min_cuda_free_mib: float = 700.0,
    ) -> None:
        if pipeline_profile not in {"legacy", "improved"}:
            raise ValueError(f"Unsupported pipeline_profile: {pipeline_profile!r}")
        self.pipeline_profile = pipeline_profile
        self.sentiment_backend = sentiment_backend
        self.intent_backend = intent_backend
        self.requested_device = device
        self.sentiment_model_dir = sentiment_model_dir
        self.intent_model_dir = intent_model_dir
        self.min_cuda_free_mib = float(min_cuda_free_mib)

        self._lock = threading.RLock()
        self._pipelines: Dict[str, MasriNLPPipeline] = {}
        self._sentiment: Optional[SentimentClassifier] = None
        self._intent: Optional[IntentClassifier] = None
        self._init_fallbacks: List[Dict[str, str]] = []
        self._load_counts: Dict[str, int] = {
            "pipeline_legacy": 0,
            "pipeline_improved": 0,
            "sentiment": 0,
            "intent": 0,
        }

    def get_pipeline(self, profile: Optional[str] = None) -> MasriNLPPipeline:
        """Lazily create/return the single shared MasriNLPPipeline for a profile (`lazy_load_model=True`)."""
        target = profile or self.pipeline_profile
        if target not in {"legacy", "improved"}:
            raise ValueError(f"Unsupported pipeline profile: {target!r}")
        with self._lock:
            if target not in self._pipelines:
                pipe = MasriNLPPipeline.from_profile(
                    profile=target,
                    device=self.requested_device,
                    lazy_load_model=True,
                )
                self._pipelines[target] = pipe
                self._load_counts[f"pipeline_{target}"] += 1
            return self._pipelines[target]

    def _resolve_component_device(self, component_name: str, resource_manager: Any) -> str:
        dev, fb = resource_manager.resolve_device(self.requested_device, component_name)
        if fb is not None:
            self._init_fallbacks.append(fb)
        return dev

    def get_sentiment(self, resource_manager: Any, profile: Optional[str] = None) -> SentimentClassifier:
        """Lazily load and share a single SentimentClassifier wired to the shared pipeline."""
        with self._lock:
            if self._sentiment is None:
                shared_pipe = self.get_pipeline(profile)
                dev = self._resolve_component_device("sentiment", resource_manager)
                clf = SentimentClassifier(
                    model_dir=self.sentiment_model_dir,
                    device=dev,
                    pipeline=shared_pipe,
                    backend=self.sentiment_backend,
                )
                # Forward explicit downstream auto-fallback warning if backend=="auto" downgraded cleanly
                for w in clf.active_warnings:
                    if "falling back" in w.lower():
                        self._init_fallbacks.append(
                            {"component": "sentiment", "from": "transformer", "to": "classical", "reason": w}
                        )
                self._sentiment = clf
                self._load_counts["sentiment"] += 1
            return self._sentiment

    def get_intent(self, resource_manager: Any, profile: Optional[str] = None) -> IntentClassifier:
        """Lazily load and share a single IntentClassifier wired to the shared pipeline."""
        with self._lock:
            if self._intent is None:
                shared_pipe = self.get_pipeline(profile)
                dev = self._resolve_component_device("intent", resource_manager)
                clf = IntentClassifier(
                    model_dir=self.intent_model_dir,
                    device=dev,
                    pipeline=shared_pipe,
                    backend=self.intent_backend,
                )
                for w in clf.active_warnings:
                    if "falling back" in w.lower():
                        self._init_fallbacks.append(
                            {"component": "intent", "from": "transformer", "to": "classical", "reason": w}
                        )
                self._intent = clf
                self._load_counts["intent"] += 1
            return self._intent

    def loaded_components(self) -> Dict[str, Any]:
        """Inspect which heavy models are currently loaded in memory without triggering loads."""
        with self._lock:
            byt5_loaded = any(p._transliterator is not None for p in self._pipelines.values())
            return {
                "pipeline_profiles_initialized": sorted(self._pipelines.keys()),
                "byt5_loaded": byt5_loaded,
                "sentiment_loaded": self._sentiment is not None,
                "intent_loaded": self._intent is not None,
                "load_counts": dict(self._load_counts),
            }

    def fallback_history(self) -> List[Dict[str, str]]:
        """Return observed device or policy fallback events."""
        with self._lock:
            return [dict(e) for e in self._init_fallbacks]

    def unload(self, components: Optional[Sequence[str]] = None) -> List[str]:
        """Safely unload requested model instances and reclaim RAM + CUDA cache."""
        targets = set(components or ("byt5", "sentiment", "intent", "pipelines"))
        unloaded: List[str] = []
        with self._lock:
            if "sentiment" in targets and self._sentiment is not None:
                del self._sentiment
                self._sentiment = None
                unloaded.append("sentiment")
            if "intent" in targets and self._intent is not None:
                del self._intent
                self._intent = None
                unloaded.append("intent")
            if "byt5" in targets:
                for p in self._pipelines.values():
                    if p._transliterator is not None:
                        del p._transliterator
                        p._transliterator = None
                        if "byt5" not in unloaded:
                            unloaded.append("byt5")
            if "pipelines" in targets and self._pipelines:
                self._pipelines.clear()
                unloaded.append("pipelines")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return unloaded
