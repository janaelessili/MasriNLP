"""Unified Phase 06 MasriNLP Engine orchestrating single-pass detection, code-switching, sentiment, and intent."""

from __future__ import annotations

import json
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import torch

from src.engine.model_registry import ModelRegistry
from src.engine.resource_manager import ResourceManager
from src.engine.schemas import (
    ENGINE_SCHEMA_VERSION,
    SUPPORTED_ENGINE_TASKS,
    TASK_FULL,
    TASK_INTENT,
    TASK_LANGUAGE_DETECTION,
    TASK_NORMALIZATION,
    TASK_SENTIMENT,
    TASK_TRANSLITERATION,
    UnifiedAnalysisResult,
    skipped_task_payload,
)
from src.pipeline import PipelineResult

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENGINE_CONFIG_PATH = PROJECT_ROOT / "configs" / "engine.json"


class MasriEngine:
    """Thread-safe unified NLP engine with shared single-pass processing and lazy model loading."""

    def __init__(
        self,
        *,
        pipeline_profile: str = "improved",
        sentiment_backend: str = "auto",
        intent_backend: str = "auto",
        device: str = "auto",
        max_input_chars: int = 2000,
        max_concurrent_requests: int = 4,
        min_cuda_free_mib: float = 700.0,
        sentiment_model_dir: Optional[Union[Path, str]] = None,
        intent_model_dir: Optional[Union[Path, str]] = None,
        allow_silent_transformer_downgrade: bool = False,
        include_raw_transliteration_by_default: bool = False,
    ) -> None:
        if pipeline_profile not in {"legacy", "improved"}:
            raise ValueError(f"Unsupported pipeline_profile: {pipeline_profile!r}")
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"Unsupported device: {device!r}")
        if max_input_chars < 1:
            raise ValueError("max_input_chars must be >= 1")

        self.schema_version = ENGINE_SCHEMA_VERSION
        self.default_pipeline_profile = pipeline_profile
        self.max_input_chars = int(max_input_chars)
        self.allow_silent_transformer_downgrade = bool(allow_silent_transformer_downgrade)
        self.include_raw_transliteration_by_default = bool(include_raw_transliteration_by_default)

        self.resource_manager = ResourceManager(
            max_concurrent_requests=max_concurrent_requests,
            min_cuda_free_mib=min_cuda_free_mib,
        )
        self.registry = ModelRegistry(
            pipeline_profile=pipeline_profile,
            sentiment_backend=sentiment_backend,
            intent_backend=intent_backend,
            device=device,
            sentiment_model_dir=sentiment_model_dir,
            intent_model_dir=intent_model_dir,
            min_cuda_free_mib=min_cuda_free_mib,
        )

    @classmethod
    def from_config(
        cls,
        config_path: Union[Path, str] = DEFAULT_ENGINE_CONFIG_PATH,
        **overrides: Any,
    ) -> MasriEngine:
        """Instantiate MasriEngine from JSON config plus explicit overrides."""
        cfg_file = Path(config_path)
        cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
        kwargs: Dict[str, Any] = {
            "pipeline_profile": cfg.get("default_pipeline_profile", "improved"),
            "sentiment_backend": cfg.get("default_sentiment_backend", "auto"),
            "intent_backend": cfg.get("default_intent_backend", "auto"),
            "device": cfg.get("default_device", "auto"),
            "max_input_chars": cfg.get("max_input_chars", 2000),
            "max_concurrent_requests": cfg.get("max_concurrent_requests", 4),
            "min_cuda_free_mib": cfg.get("min_cuda_free_mib", 700.0),
            "allow_silent_transformer_downgrade": cfg.get("allow_silent_transformer_downgrade", False),
            "include_raw_transliteration_by_default": cfg.get("include_raw_transliteration_by_default", False),
        }
        for k, v in overrides.items():
            if v is not None:
                kwargs[k] = v
        return cls(**kwargs)

    def _validate_input(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError(f"Expected str input, got {type(text).__name__}")
        nfc = unicodedata.normalize("NFC", text)
        if not nfc.strip():
            raise ValueError("Input text must be non-empty.")
        if len(nfc) > self.max_input_chars:
            raise ValueError(
                f"Input length ({len(nfc)} chars) exceeds max_input_chars ({self.max_input_chars})."
            )
        return text

    @staticmethod
    def _resolve_tasks(tasks: Optional[Union[Sequence[str], str]]) -> Set[str]:
        if tasks is None:
            requested = [TASK_FULL]
        elif isinstance(tasks, str):
            requested = [tasks]
        else:
            requested = list(tasks)
        if not requested:
            raise ValueError("tasks must contain at least one task name.")
        unknown = [t for t in requested if t not in SUPPORTED_ENGINE_TASKS]
        if unknown:
            raise ValueError(
                f"Unsupported task(s): {unknown}. Supported: {list(SUPPORTED_ENGINE_TASKS)}"
            )
        req_set = set(requested)
        if TASK_FULL in req_set:
            return {
                TASK_LANGUAGE_DETECTION,
                TASK_TRANSLITERATION,
                TASK_NORMALIZATION,
                TASK_SENTIMENT,
                TASK_INTENT,
            }
        return req_set

    @staticmethod
    def _sentiment_device_name(clf: Any) -> str:
        if getattr(clf, "active_backend", "classical") == "transformer":
            delegate = getattr(clf, "_transformer_delegate", None)
            if delegate is not None:
                return str(getattr(delegate, "device_str", "cpu"))
        return "cpu"

    @staticmethod
    def _intent_device_name(clf: Any) -> str:
        if getattr(clf, "active_backend", "classical") == "transformer":
            delegate = getattr(clf, "_transformer_delegate", None)
            if delegate is not None:
                return str(getattr(delegate, "device_str", "cpu"))
        return "cpu"

    def analyze(
        self,
        text: str,
        *,
        tasks: Optional[Union[Sequence[str], str]] = None,
        pipeline_profile: Optional[str] = None,
        allow_partial_failure: bool = True,
        include_raw_transliteration: Optional[bool] = None,
    ) -> UnifiedAnalysisResult:
        """Execute shared single-pass NLP preprocessing and requested downstream analyses."""
        self._validate_input(text)
        active_tasks = self._resolve_tasks(tasks)

        want_translit = TASK_TRANSLITERATION in active_tasks
        want_norm = TASK_NORMALIZATION in active_tasks
        want_sentiment = TASK_SENTIMENT in active_tasks
        want_intent = TASK_INTENT in active_tasks
        need_shared_pipeline = want_translit or want_sentiment or want_intent

        t_total0 = time.perf_counter()
        request_id = str(uuid.uuid4())
        profile = pipeline_profile or self.default_pipeline_profile

        with self.resource_manager.acquire_request_slot():
            timing: Dict[str, float] = {
                "language_detection": 0.0,
                "transliteration_and_code_switching": 0.0,
                "normalization": 0.0,
                "sentiment": 0.0,
                "intent": 0.0,
            }
            task_statuses: Dict[str, str] = {}
            warnings: List[str] = []
            relevant_components: Set[str] = set()
            local_fallbacks: List[Dict[str, str]] = []

            pipe = self.registry.get_pipeline(profile)

            # 1. Single-pass deterministic Language & Script detection (runs at most ONCE)
            t_det0 = time.perf_counter()
            detection = pipe.detector.detect(text)
            timing["language_detection"] = round((time.perf_counter() - t_det0) * 1000.0, 2)
            task_statuses[TASK_LANGUAGE_DETECTION] = "completed"

            has_franco = any(s.category.value == "FRANCO" for s in detection.token_spans)
            language_spans = tuple(s.to_dict() for s in detection.token_spans)
            detected_language = detection.detected_language

            raw_translit = ""
            cs_out = ""
            norm_text = ""
            protected_tokens: Tuple[Dict[str, Any], ...] = ()
            pipe_res: Optional[PipelineResult] = None
            byt5_model_name: Optional[str] = None
            byt5_device: Optional[str] = None

            # 2. Shared Code-Switching / Lazy ByT5 / Normalization pipeline (runs at most ONCE)
            if need_shared_pipeline:
                if has_franco:
                    relevant_components.add("byt5")
                    with self.registry._lock:
                        if pipe._transliterator is None:
                            dev, fb = self.resource_manager.resolve_device(
                                self.registry.requested_device, "byt5"
                            )
                            pipe.device = dev
                            if fb is not None:
                                if fb not in self.registry._init_fallbacks:
                                    self.registry._init_fallbacks.append(fb)
                                local_fallbacks.append(fb)
                uses_gpu_pipe = has_franco and (
                    pipe.device == "cuda"
                    or (pipe.device == "auto" and torch.cuda.is_available())
                )
                t_pipe0 = time.perf_counter()
                want_raw_diagnostic = (
                    self.include_raw_transliteration_by_default
                    if include_raw_transliteration is None
                    else bool(include_raw_transliteration)
                )
                with self.resource_manager.inference_execution_guard(uses_gpu_pipe):
                    pipe_res = pipe.process(
                        text,
                        include_raw_transliteration=want_raw_diagnostic and want_translit,
                        precomputed_detection=detection,
                    )
                pipe_ms = round((time.perf_counter() - t_pipe0) * 1000.0, 2)

                raw_translit = pipe_res.raw_transliteration
                cs_out = pipe_res.code_switching_output
                norm_text = pipe_res.normalized_text
                protected_tokens = pipe_res.protected_tokens
                warnings.extend(pipe_res.warnings)

                byt5_model_name = pipe_res.model_used
                if byt5_model_name is not None and pipe._transliterator is not None:
                    byt5_device = str(pipe._transliterator.device)

                timing["transliteration_and_code_switching"] = pipe_ms
                if want_translit:
                    task_statuses[TASK_TRANSLITERATION] = (
                        "completed" if byt5_model_name is not None else "completed (no_franco_input)"
                    )
                else:
                    task_statuses[TASK_TRANSLITERATION] = (
                        "completed (dependency)" if byt5_model_name is not None else "skipped"
                    )
                task_statuses[TASK_NORMALIZATION] = (
                    "completed" if want_norm else "completed (dependency)"
                )

            elif want_norm:
                # Lightweight deterministic normalization (0 neural weights loaded)
                t_n0 = time.perf_counter()
                protected_ranges = [
                    (s.start, s.end)
                    for s in detection.token_spans
                    if s.category.value in {"ENGLISH", "URL", "EMAIL", "MENTION", "HASHTAG", "NUMBER", "EMOJI", "AMBIGUOUS"}
                ]
                norm_out = pipe.normalizer.normalize_display(
                    detection.text,
                    protected_ranges=protected_ranges,
                )
                timing["normalization"] = round((time.perf_counter() - t_n0) * 1000.0, 2)
                norm_text = norm_out.normalized_text
                cs_out = detection.text
                warnings.extend(detection.warnings)
                if has_franco:
                    warnings.append(
                        "Franco tokens detected, but 'transliteration' was skipped because only 'normalization' was requested."
                    )
                task_statuses[TASK_TRANSLITERATION] = "skipped"
                task_statuses[TASK_NORMALIZATION] = "completed"
            else:
                warnings.extend(detection.warnings)
                task_statuses[TASK_TRANSLITERATION] = "skipped"
                task_statuses[TASK_NORMALIZATION] = "skipped"

            # 3. Sentiment task (reuses precomputed_pipeline; applies sentiment-specific preprocessing)
            sent_payload: Dict[str, Any]
            sent_model_name: Optional[str] = None
            sent_device: Optional[str] = None

            if want_sentiment:
                relevant_components.add("sentiment")
                t_s0 = time.perf_counter()
                try:
                    sent_clf = self.registry.get_sentiment(self.resource_manager, profile)
                    sent_device = self._sentiment_device_name(sent_clf)
                    uses_gpu_s = sent_device == "cuda"
                    with self.resource_manager.inference_execution_guard(uses_gpu_s):
                        sent_res = sent_clf.predict(text, precomputed_pipeline=pipe_res)
                    timing["sentiment"] = round((time.perf_counter() - t_s0) * 1000.0, 2)
                    sent_payload = (
                        sent_res.to_extended_dict()
                        if hasattr(sent_res, "to_extended_dict")
                        else sent_res.to_dict()
                    )
                    sent_payload["status"] = "completed"
                    sent_model_name = sent_res.model_name
                    warnings.extend(sent_res.warnings)
                    task_statuses[TASK_SENTIMENT] = "completed"
                except Exception as exc:
                    timing["sentiment"] = round((time.perf_counter() - t_s0) * 1000.0, 2)
                    if not allow_partial_failure:
                        raise
                    sent_payload = {"status": "failed", "error": str(exc)}
                    task_statuses[TASK_SENTIMENT] = "failed"
                    warnings.append(f"Sentiment task failed explicitly: {exc}")
            else:
                sent_payload = skipped_task_payload("Task 'sentiment' not requested")
                task_statuses[TASK_SENTIMENT] = "skipped"

            # 4. Intent task (reuses precomputed_pipeline; applies intent-specific preprocessing + scope assessment)
            intent_payload: Dict[str, Any]
            scenario = "skipped"
            top_intents: Tuple[Dict[str, Any], ...] = ()
            prediction_status: Dict[str, Any]
            intent_model_name: Optional[str] = None
            intent_device: Optional[str] = None

            if want_intent:
                relevant_components.add("intent")
                t_i0 = time.perf_counter()
                try:
                    intent_clf = self.registry.get_intent(self.resource_manager, profile)
                    intent_device = self._intent_device_name(intent_clf)
                    uses_gpu_i = intent_device == "cuda"
                    with self.resource_manager.inference_execution_guard(uses_gpu_i):
                        intent_res = intent_clf.predict(text, precomputed_pipeline=pipe_res)
                    timing["intent"] = round((time.perf_counter() - t_i0) * 1000.0, 2)
                    intent_payload = {
                        "status": "completed",
                        "intent": intent_res.intent,
                        "intent_arabic": intent_res.intent_arabic,
                        "intent_english": intent_res.intent_english,
                        "scenario": intent_res.scenario,
                        "processed_text": intent_res.processed_text,
                        "class_scores": dict(intent_res.class_scores),
                        "score_type": intent_res.score_type,
                        "model_name": intent_res.model_name,
                        "is_simulation": False,
                    }
                    scenario = intent_res.scenario
                    top_intents = tuple(intent_res.top_intents)
                    prediction_status = {
                        "status": "completed",
                        "model_prediction_status": intent_res.prediction_status,
                        "scope_status": intent_res.scope_status,
                        "is_actionable_candidate": intent_res.is_actionable_candidate,
                        "scope_evidence": list(intent_res.scope_evidence),
                        "scope_warnings": list(intent_res.scope_warnings),
                    }
                    intent_model_name = intent_res.model_name
                    warnings.extend([*intent_res.warnings, *intent_res.scope_warnings])
                    task_statuses[TASK_INTENT] = "completed"
                except Exception as exc:
                    timing["intent"] = round((time.perf_counter() - t_i0) * 1000.0, 2)
                    if not allow_partial_failure:
                        raise
                    intent_payload = {"status": "failed", "error": str(exc)}
                    scenario = "failed"
                    prediction_status = {"status": "failed", "error": str(exc)}
                    task_statuses[TASK_INTENT] = "failed"
                    warnings.append(f"Intent task failed explicitly: {exc}")
            else:
                intent_payload = skipped_task_payload("Task 'intent' not requested")
                prediction_status = skipped_task_payload("Task 'intent' not requested")
                task_statuses[TASK_INTENT] = "skipped"

            # Surface observable fallback history for components touched by this request
            merged_fallbacks: List[Dict[str, str]] = []
            seen_fb: Set[Tuple[str, str, str, str]] = set()
            for fb in [*self.registry.fallback_history(), *local_fallbacks]:
                if fb.get("component") in relevant_components:
                    key = (
                        fb.get("component", ""),
                        fb.get("from", ""),
                        fb.get("to", ""),
                        fb.get("reason", ""),
                    )
                    if key not in seen_fb:
                        seen_fb.add(key)
                        merged_fallbacks.append(dict(fb))

        total_ms = (time.perf_counter() - t_total0) * 1000.0
        return UnifiedAnalysisResult(
            request_id=request_id,
            schema_version=self.schema_version,
            original_text=text,
            detected_language=detected_language,
            language_spans=language_spans,
            raw_transliteration=raw_translit,
            code_switching_output=cs_out,
            normalized_text=norm_text,
            protected_tokens=protected_tokens,
            sentiment=sent_payload,
            intent=intent_payload,
            scenario=scenario,
            top_intents=top_intents,
            prediction_status=prediction_status,
            warnings=tuple(dict.fromkeys(warnings)),
            models_used={
                "transliteration": byt5_model_name,
                "sentiment": sent_model_name,
                "intent": intent_model_name,
            },
            devices_used={
                "transliteration": byt5_device,
                "sentiment": sent_device,
                "intent": intent_device,
            },
            fallback_events=tuple(merged_fallbacks),
            timing_breakdown_ms=timing,
            total_processing_time_ms=total_ms,
            is_simulation=False,
            task_statuses=task_statuses,
            pipeline_profile=profile,
        )

    def get_status(self) -> Dict[str, Any]:
        """Inspect loaded models, pipeline request/ByT5 counters, fallbacks, and live memory."""
        loaded = self.registry.loaded_components()
        pipe_stats: Dict[str, Dict[str, int]] = {}
        with self.registry._lock:
            for prof, p in self.registry._pipelines.items():
                pipe_stats[prof] = {
                    "total_requests": p.total_requests,
                    "byt5_invocation_count": p.byt5_invocation_count,
                }
        return {
            "schema_version": self.schema_version,
            "default_pipeline_profile": self.default_pipeline_profile,
            "loaded_components": loaded,
            "pipeline_stats": pipe_stats,
            "fallback_history": self.registry.fallback_history(),
            "resources": self.resource_manager.snapshot(),
        }

    def unload(self, components: Optional[Sequence[str]] = None) -> List[str]:
        """Safely unload model instances from RAM/VRAM."""
        return self.registry.unload(components=components)


def create_engine(
    config_path: Union[Path, str] = DEFAULT_ENGINE_CONFIG_PATH,
    **overrides: Any,
) -> MasriEngine:
    """Create a configured MasriEngine from JSON config plus keyword overrides."""
    return MasriEngine.from_config(config_path=config_path, **overrides)
