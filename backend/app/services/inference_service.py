"""Thread-safe FastAPI service orchestrating MasriEngine lifecycle, artifact checks, and bounded execution."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from backend.app.config import PROJECT_ROOT, BackendSettings
from backend.app.exceptions.handlers import BackendAPIError, sanitize_error_message
from backend.app.schemas.requests import AnalysisRequest, SingleTaskRequest
from backend.app.schemas.responses import (
    CapabilitiesResponse,
    ComponentState,
    HealthResponse,
    IntentItemResponse,
    IntentsTaxonomyResponse,
    ModelMetadataItem,
    ModelsInventoryResponse,
    ReadyResponse,
    ScenarioItemResponse,
)
from src.engine import ENGINE_SCHEMA_VERSION, SUPPORTED_ENGINE_TASKS, MasriEngine, create_engine
from src.intent.taxonomy import (
    ACTIONABILITY_STATUSES,
    INTENT_METADATA,
    MASSIVE_INTENTS,
    MASSIVE_SCENARIOS,
    PREDICTION_STATUSES,
    SCENARIO_BILINGUAL_LABELS,
)
from src.sentiment.preprocessing import CANONICAL_LABELS

EngineKey = Tuple[str, str, str]  # (device, sentiment_backend, intent_backend)


def _read_json_safe(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


class InferenceService:
    """Single-process ML inference coordinator over shared MasriEngine instances."""

    def __init__(
        self,
        settings: BackendSettings,
        *,
        primary_engine: Optional[MasriEngine] = None,
        artifact_dirs: Optional[Dict[str, Path]] = None,
    ) -> None:
        self.settings = settings
        self.started_at = time.monotonic()
        self._lock = threading.RLock()
        self._inflight_lock = threading.Lock()
        self._inflight_count = 0
        self._max_inflight = int(settings.max_concurrent_requests) + int(settings.max_queued_requests)

        self._executor: Optional[ThreadPoolExecutor] = None
        self._engines: Dict[EngineKey, MasriEngine] = {}
        self._initialization_state = "initializing"
        self._initialization_error: Optional[str] = None
        self._runtime_errors: Dict[str, str] = {}

        default_dirs = {
            "byt5_transliteration": PROJECT_ROOT / "models" / "byt5_short_expanded_v1",
            "sentiment_transformer": PROJECT_ROOT / "models" / "sentiment" / "arabert_twitter",
            "sentiment_classical": PROJECT_ROOT / "models" / "sentiment" / "selected",
            "intent_transformer": PROJECT_ROOT / "models" / "intent" / "arabert_intent",
            "intent_classical": PROJECT_ROOT / "models" / "intent" / "selected_classical",
        }
        self._artifact_dirs: Dict[str, Path] = dict(artifact_dirs or default_dirs)
        self._injected_primary = primary_engine

    @property
    def default_key(self) -> EngineKey:
        return (
            self.settings.default_device,
            self.settings.default_sentiment_backend,
            self.settings.default_intent_backend,
        )

    @property
    def primary_engine(self) -> Optional[MasriEngine]:
        with self._lock:
            return self._engines.get(self.default_key)

    def startup(self) -> None:
        """Initialize the shared primary MasriEngine and bounded worker thread pool cleanly."""
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=int(self.settings.max_concurrent_requests),
                    thread_name_prefix="masri-infer",
                )
            try:
                if self._injected_primary is not None:
                    self._engines[self.default_key] = self._injected_primary
                elif self.default_key not in self._engines:
                    self._engines[self.default_key] = create_engine(
                        config_path=self.settings.engine_config_path,
                        pipeline_profile=self.settings.default_pipeline_profile,
                        sentiment_backend=self.settings.default_sentiment_backend,
                        intent_backend=self.settings.default_intent_backend,
                        device=self.settings.default_device,
                        max_input_chars=self.settings.max_input_chars,
                        max_concurrent_requests=self.settings.max_concurrent_requests,
                        min_cuda_free_mib=self.settings.min_cuda_free_mib,
                    )
                self._initialization_state = "ready"
                self._initialization_error = None
            except Exception as exc:
                self._initialization_state = "failed"
                self._initialization_error = sanitize_error_message(str(exc))

    def shutdown(self) -> None:
        """Cleanly unload all cached model weights and shut down executor threads."""
        with self._lock:
            for eng in self._engines.values():
                try:
                    eng.unload()
                except Exception:
                    pass
            self._engines.clear()
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=False)
                self._executor = None
            self._initialization_state = "stopped"
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _check_artifacts(self) -> Dict[str, Tuple[bool, Optional[str]]]:
        """Verify required model files exist on disk WITHOUT deserializing weights."""
        req_files = {
            "byt5_transliteration": ("model.safetensors", "config.json", "tokenizer_config.json"),
            "sentiment_transformer": ("model.safetensors", "config.json"),
            "sentiment_classical": ("pipeline.joblib", "model_config.json"),
            "intent_transformer": ("model.safetensors", "config.json"),
            "intent_classical": ("pipeline.joblib", "model_config.json"),
        }
        status_map: Dict[str, Tuple[bool, Optional[str]]] = {}
        for key, files in req_files.items():
            d = self._artifact_dirs[key]
            missing = [f for f in files if not (d / f).is_file()]
            if missing:
                status_map[key] = (False, f"Missing required artifact file(s): {', '.join(missing)}")
            else:
                status_map[key] = (True, None)
        return status_map

    def _get_or_create_engine(
        self,
        device: str,
        sentiment_backend: str,
        intent_backend: str,
    ) -> MasriEngine:
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False.")

        with self._lock:
            cuda_ok = torch.cuda.is_available()
            primary = self._engines.get(self.default_key)
            eff_device = device
            if (
                primary is not None
                and self.settings.default_device == "auto"
                and device == "cuda"
                and cuda_ok
                and not any(fb.get("to") == "cpu" for fb in primary.registry.fallback_history())
            ):
                eff_device = "auto"

            art_map = self._check_artifacts()
            eff_sent = (
                "auto"
                if (
                    primary is not None
                    and self.settings.default_sentiment_backend == "auto"
                    and sentiment_backend == "transformer"
                    and art_map["sentiment_transformer"][0]
                )
                else sentiment_backend
            )
            eff_intent = (
                "auto"
                if (
                    primary is not None
                    and self.settings.default_intent_backend == "auto"
                    and intent_backend == "transformer"
                    and art_map["intent_transformer"][0]
                )
                else intent_backend
            )

            key: EngineKey = (eff_device, eff_sent, eff_intent)
            if key in self._engines:
                return self._engines[key]
            if self._initialization_state == "failed" and key == self.default_key:
                raise BackendAPIError(
                    error="engine_uninitialized",
                    message=self._initialization_error or "MasriEngine failed during startup.",
                    status_code=503,
                )
            eng = create_engine(
                config_path=self.settings.engine_config_path,
                pipeline_profile=self.settings.default_pipeline_profile,
                sentiment_backend=eff_sent,
                intent_backend=eff_intent,
                device=eff_device,
                max_input_chars=self.settings.max_input_chars,
                max_concurrent_requests=self.settings.max_concurrent_requests,
                min_cuda_free_mib=self.settings.min_cuda_free_mib,
                sentiment_model_dir=(
                    self._artifact_dirs["sentiment_classical"]
                    if eff_sent == "classical"
                    else self._artifact_dirs["sentiment_transformer"]
                    if eff_sent == "transformer"
                    else None
                ),
                intent_model_dir=(
                    self._artifact_dirs["intent_classical"]
                    if eff_intent == "classical"
                    else self._artifact_dirs["intent_transformer"]
                    if eff_intent == "transformer"
                    else None
                ),
            )
            # Reuse already-loaded primary ByT5 / pipeline if same device mode avoids extra VRAM copy
            if primary is not None and key != self.default_key:
                with primary.registry._lock:
                    for prof, p_pipe in primary.registry._pipelines.items():
                        if p_pipe._transliterator is not None and str(p_pipe._transliterator.device) == (
                            "cuda" if (eff_device == "cuda" or (eff_device == "auto" and cuda_ok)) else "cpu"
                        ):
                            target_pipe = eng.registry.get_pipeline(prof)
                            target_pipe._transliterator = p_pipe._transliterator
            self._engines[key] = eng
            return eng

    def get_health(self) -> HealthResponse:
        """Liveness response without touching ML weights."""
        return HealthResponse(
            status="ok",
            service="masrinlp-api",
            version=self.settings.app_version,
            schema_version=ENGINE_SCHEMA_VERSION,
            uptime_s=round(time.monotonic() - self.started_at, 2),
        )

    def _component_inventory(self) -> Tuple[Dict[str, ComponentState], bool]:
        art_map = self._check_artifacts()
        primary = self.primary_engine
        loaded_meta = primary.registry.loaded_components() if primary is not None else {}
        load_counts = loaded_meta.get("load_counts", {})
        sent_clf = getattr(primary.registry, "_sentiment", None) if primary is not None else None
        int_clf = getattr(primary.registry, "_intent", None) if primary is not None else None

        def _device_of_pipe() -> Optional[str]:
            if primary is None:
                return None
            for p in primary.registry._pipelines.values():
                if p._transliterator is not None:
                    return str(p._transliterator.device)
            return None

        states: Dict[str, ComponentState] = {}

        # ByT5 Transliteration
        ok_b, err_b = art_map["byt5_transliteration"]
        is_loaded_b = bool(loaded_meta.get("byt5_loaded", False))
        st_b = (
            "failed"
            if ("byt5_transliteration" in self._runtime_errors or self._initialization_state == "failed")
            else ("missing" if not ok_b else ("loaded" if is_loaded_b else "unloaded_lazy"))
        )
        states["byt5_transliteration"] = ComponentState(
            name="byt5_short_expanded_v1",
            task="transliteration",
            state=st_b,
            artifacts_present=ok_b,
            device=_device_of_pipe(),
            load_count=1 if is_loaded_b else 0,
            error=self._runtime_errors.get("byt5_transliteration") or err_b,
        )

        # Sentiment Transformer & Classical
        ok_st, err_st = art_map["sentiment_transformer"]
        sent_t_loaded = bool(sent_clf is not None and getattr(sent_clf, "active_backend", "") == "transformer")
        st_st = (
            "failed"
            if "sentiment_transformer" in self._runtime_errors
            else ("missing" if not ok_st else ("loaded" if sent_t_loaded else "unloaded_lazy"))
        )
        states["sentiment_transformer"] = ComponentState(
            name="arabert_twitter_sentiment",
            task="sentiment",
            state=st_st,
            artifacts_present=ok_st,
            device=(
                str(sent_clf._transformer_delegate.device_str)
                if sent_t_loaded and getattr(sent_clf, "_transformer_delegate", None) is not None
                else None
            ),
            load_count=int(load_counts.get("sentiment", 0)) if sent_t_loaded else 0,
            error=self._runtime_errors.get("sentiment_transformer") or err_st,
        )

        ok_sc, err_sc = art_map["sentiment_classical"]
        sent_c_loaded = bool(sent_clf is not None and getattr(sent_clf, "active_backend", "") == "classical")
        states["sentiment_classical"] = ComponentState(
            name="lr_char_C1.0_cwbalanced",
            task="sentiment",
            state="missing" if not ok_sc else ("loaded" if sent_c_loaded else "unloaded_lazy"),
            artifacts_present=ok_sc,
            device="cpu" if sent_c_loaded else None,
            load_count=1 if sent_c_loaded else 0,
            error=err_sc,
        )

        # Intent Transformer & Classical
        ok_it, err_it = art_map["intent_transformer"]
        int_t_loaded = bool(int_clf is not None and getattr(int_clf, "active_backend", "") == "transformer")
        st_it = (
            "failed"
            if "intent_transformer" in self._runtime_errors
            else ("missing" if not ok_it else ("loaded" if int_t_loaded else "unloaded_lazy"))
        )
        states["intent_transformer"] = ComponentState(
            name="arabert_intent_sqrt_inverse_freq",
            task="intent",
            state=st_it,
            artifacts_present=ok_it,
            device=(
                str(int_clf._transformer_delegate.device_str)
                if int_t_loaded and getattr(int_clf, "_transformer_delegate", None) is not None
                else None
            ),
            load_count=int(load_counts.get("intent", 0)) if int_t_loaded else 0,
            error=self._runtime_errors.get("intent_transformer") or err_it,
        )

        ok_ic, err_ic = art_map["intent_classical"]
        int_c_loaded = bool(int_clf is not None and getattr(int_clf, "active_backend", "") == "classical")
        states["intent_classical"] = ComponentState(
            name="lr_word_char_C3.0_balanced",
            task="intent",
            state="missing" if not ok_ic else ("loaded" if int_c_loaded else "unloaded_lazy"),
            artifacts_present=ok_ic,
            device="cpu" if int_c_loaded else None,
            load_count=1 if int_c_loaded else 0,
            error=err_ic,
        )

        core_ok = all(
            states[k].artifacts_present and states[k].state in {"unloaded_lazy", "loaded"}
            for k in ("byt5_transliteration", "sentiment_transformer", "intent_transformer")
        )
        return states, core_ok

    def get_readiness(self) -> ReadyResponse:
        """Report readiness verifying initialization state and disk artifacts without loading weights."""
        states, core_ok = self._component_inventory()
        with self._inflight_lock:
            inflight = self._inflight_count
        active_reqs = 0
        if self.primary_engine is not None:
            with self.primary_engine.resource_manager._stats_lock:
                active_reqs = self.primary_engine.resource_manager._active_requests
        queued = max(0, inflight - active_reqs)

        ready = (self._initialization_state == "ready") and core_ok
        init_state = self._initialization_state if ready else ("failed" if self._initialization_state == "failed" else "degraded")
        warns: List[str] = []
        if self._initialization_error:
            warns.append(self._initialization_error)
        for comp in states.values():
            if not comp.artifacts_present:
                warns.append(f"Component '{comp.name}' missing required artifact files.")
            elif comp.state == "failed":
                warns.append(f"Component '{comp.name}' failed: {comp.error}")

        return ReadyResponse(
            ready=ready,
            initialization_state=init_state,
            cuda_available=torch.cuda.is_available(),
            active_requests=active_reqs,
            max_concurrent_requests=int(self.settings.max_concurrent_requests),
            queued_requests=queued,
            max_queued_requests=int(self.settings.max_queued_requests),
            components=states,
            warnings=warns,
        )

    def get_models_inventory(self) -> ModelsInventoryResponse:
        """Return public-safe model registry metadata and validation scores (never leaks disk paths)."""
        states, _ = self._component_inventory()
        byt5_summary = _read_json_safe(PROJECT_ROOT / "results" / "byt5_short_expanded_v1" / "summary.json").get("selected", {})
        sent_t_metrics = _read_json_safe(self._artifact_dirs["sentiment_transformer"] / "validation_metrics.json")
        sent_c_metrics = _read_json_safe(self._artifact_dirs["sentiment_classical"] / "metrics.json")
        int_t_metrics = _read_json_safe(self._artifact_dirs["intent_transformer"] / "validation_metrics.json")
        int_c_metrics = _read_json_safe(self._artifact_dirs["intent_classical"] / "metrics.json")

        items = [
            ModelMetadataItem(
                model_key="byt5_transliteration",
                task="transliteration",
                architecture="google/byt5-small (FP32 fine-tuned)",
                backend="transformer",
                state=states["byt5_transliteration"].state,
                artifacts_present=states["byt5_transliteration"].artifacts_present,
                device=states["byt5_transliteration"].device,
                load_count=states["byt5_transliteration"].load_count,
                validated_metrics={
                    k: round(float(byt5_summary[k]), 6)
                    for k in ("CER", "WER", "Exact_Match", "EOS_rate")
                    if k in byt5_summary
                },
                notes="Lazily loaded on first FRANCO span; skipped automatically on pure Arabic/English.",
            ),
            ModelMetadataItem(
                model_key="sentiment_transformer",
                task="sentiment",
                architecture="aubmindlab/bert-base-arabertv02-twitter",
                backend="transformer",
                state=states["sentiment_transformer"].state,
                artifacts_present=states["sentiment_transformer"].artifacts_present,
                device=states["sentiment_transformer"].device,
                load_count=states["sentiment_transformer"].load_count,
                validated_metrics={
                    k: round(float(sent_t_metrics[k]), 6)
                    for k in ("accuracy", "macro_f1", "weighted_f1")
                    if k in sent_t_metrics
                },
                notes="4-class ASTD classifier (`exp_b_weighted_ce`, MIXED preserved separate from OBJECTIVE). Uncalibrated softmax.",
            ),
            ModelMetadataItem(
                model_key="sentiment_classical",
                task="sentiment",
                architecture="Char N-gram TF-IDF + Balanced Logistic Regression",
                backend="classical",
                state=states["sentiment_classical"].state,
                artifacts_present=states["sentiment_classical"].artifacts_present,
                device=states["sentiment_classical"].device,
                load_count=states["sentiment_classical"].load_count,
                validated_metrics={
                    k: round(float(sent_c_metrics[k]), 6)
                    for k in ("accuracy", "macro_f1", "weighted_f1")
                    if k in sent_c_metrics
                },
                notes="Fast CPU classical baseline preserved for comparison.",
            ),
            ModelMetadataItem(
                model_key="intent_transformer",
                task="intent",
                architecture="aubmindlab/bert-base-arabertv02-twitter",
                backend="transformer",
                state=states["intent_transformer"].state,
                artifacts_present=states["intent_transformer"].artifacts_present,
                device=states["intent_transformer"].device,
                load_count=states["intent_transformer"].load_count,
                validated_metrics={
                    k: round(float(int_t_metrics[k]), 6)
                    for k in ("accuracy", "macro_f1", "weighted_f1", "top3_accuracy")
                    if k in int_t_metrics
                },
                notes="MASSIVE ar-SA 60-intent classifier (`arabert_intent_sqrt_inverse_freq`); 0 val support on music_dislikeness.",
            ),
            ModelMetadataItem(
                model_key="intent_classical",
                task="intent",
                architecture="Word+Char TF-IDF + Balanced Logistic Regression",
                backend="classical",
                state=states["intent_classical"].state,
                artifacts_present=states["intent_classical"].artifacts_present,
                device=states["intent_classical"].device,
                load_count=states["intent_classical"].load_count,
                validated_metrics={
                    k: round(float(int_c_metrics[k]), 6)
                    for k in ("accuracy", "macro_f1", "weighted_f1", "top3_accuracy")
                    if k in int_c_metrics
                },
                notes="CPU classical baseline holding slight unweighted Macro F1 margin (0.7698 vs 0.7687).",
            ),
        ]

        res_snap = {}
        if self.primary_engine is not None:
            status_snap = self.primary_engine.get_status()
            res_snap = {
                "pipeline_stats": status_snap["pipeline_stats"],
                "fallback_count": len(status_snap["fallback_history"]),
                "resources": status_snap["resources"],
            }

        return ModelsInventoryResponse(
            schema_version=ENGINE_SCHEMA_VERSION,
            engine_initialized=self.primary_engine is not None,
            models=items,
            resources=res_snap,
        )

    def get_capabilities(self) -> CapabilitiesResponse:
        """Public server capability and constraint descriptor."""
        return CapabilitiesResponse(
            schema_version=ENGINE_SCHEMA_VERSION,
            supported_tasks=list(SUPPORTED_ENGINE_TASKS),
            supported_pipeline_profiles=["improved", "legacy"],
            supported_devices=["auto", "cpu", "cuda"],
            supported_sentiment_backends=["auto", "transformer", "classical"],
            supported_intent_backends=["auto", "transformer", "classical"],
            max_input_chars=self.settings.max_input_chars,
            max_request_bytes=self.settings.max_request_bytes,
            max_concurrent_requests=self.settings.max_concurrent_requests,
            sentiment_labels=list(CANONICAL_LABELS),
            intent_count=len(MASSIVE_INTENTS),
            scenario_count=len(MASSIVE_SCENARIOS),
            prediction_statuses=list(PREDICTION_STATUSES),
            actionability_statuses=list(ACTIONABILITY_STATUSES),
            execute_external_actions=False,
            scores_calibrated=False,
            caveats=[
                "English-only sentiment performance is not validated on the ASTD Arabic training distribution.",
                "Intent scores (`softmax_probability`) are uncalibrated and do not guarantee reliable open-world OOD rejection.",
                "Arabic script detection alone does not prove Egyptian dialect identity.",
                "MASSIVE `ar-SA` training data reflects Saudi localization; descriptive non-actionable statements remain challenging.",
            ],
        )

    def get_intents_taxonomy(self) -> IntentsTaxonomyResponse:
        """Return official bilingual 60-intent / 18-scenario taxonomy plus separate status flags."""
        scenarios = [
            ScenarioItemResponse(
                scenario_id=idx,
                scenario=sc,
                english_label=SCENARIO_BILINGUAL_LABELS[sc][0],
                arabic_label=SCENARIO_BILINGUAL_LABELS[sc][1],
            )
            for idx, sc in enumerate(MASSIVE_SCENARIOS)
        ]
        intents = [
            IntentItemResponse(
                intent_id=spec.intent_id,
                intent=spec.intent,
                scenario_id=spec.scenario_id,
                scenario=spec.scenario,
                intent_english=spec.intent_english,
                intent_arabic=spec.intent_arabic,
            )
            for spec in INTENT_METADATA.values()
        ]
        return IntentsTaxonomyResponse(
            total_intents=len(intents),
            total_scenarios=len(scenarios),
            scenarios=scenarios,
            intents=intents,
            prediction_statuses=list(PREDICTION_STATUSES),
            actionability_statuses=list(ACTIONABILITY_STATUSES),
        )

    def _execute_blocking_analysis(
        self,
        *,
        req: SingleTaskRequest,
        tasks: Optional[Sequence[str]],
    ) -> Dict[str, Any]:
        """Synchronous worker executed in bounded ThreadPoolExecutor preserving GPU lock safety."""
        eng = self._get_or_create_engine(
            req.device,
            req.sentiment_backend,
            req.intent_backend,
        )
        if req.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False.")
        # Validate missing required artifacts upfront when strict transformer or Franco pipeline needs them
        art_map = self._check_artifacts()
        if req.sentiment_backend == "transformer" and not art_map["sentiment_transformer"][0]:
            raise FileNotFoundError(art_map["sentiment_transformer"][1])
        if req.sentiment_backend == "classical" and not art_map["sentiment_classical"][0]:
            raise FileNotFoundError(art_map["sentiment_classical"][1])
        if req.intent_backend == "transformer" and not art_map["intent_transformer"][0]:
            raise FileNotFoundError(art_map["intent_transformer"][1])
        if req.intent_backend == "classical" and not art_map["intent_classical"][0]:
            raise FileNotFoundError(art_map["intent_classical"][1])

        try:
            res = eng.analyze(
                req.text,
                tasks=tasks,
                pipeline_profile=req.pipeline_profile,
                allow_partial_failure=True,
                include_raw_transliteration=req.include_raw_transliteration,
            )
            return res.to_dict()
        except Exception as exc:
            msg_low = str(exc).lower()
            if isinstance(exc, torch.cuda.OutOfMemoryError) or ("out of memory" in msg_low and "cuda" in msg_low):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise RuntimeError("CUDA out of memory during model inference.") from exc
            raise

    async def run_analysis(
        self,
        req: SingleTaskRequest,
        *,
        tasks: Optional[Sequence[str]],
    ) -> Dict[str, Any]:
        """Run bounded async dispatch onto ThreadPoolExecutor with immediate overload protection."""
        if self._executor is None or self._initialization_state == "stopped":
            raise BackendAPIError(
                error="engine_uninitialized",
                message="Inference service is not initialized.",
                status_code=503,
            )

        with self._inflight_lock:
            if self._inflight_count >= self._max_inflight:
                raise BackendAPIError(
                    error="server_overloaded",
                    message=(
                        f"Server inference queue saturated ({self._inflight_count}/{self._max_inflight} requests in flight); retry shortly."
                    ),
                    status_code=503,
                )
            self._inflight_count += 1

        loop = asyncio.get_running_loop()
        try:
            # Execute blocking ML pass inside bounded pool; never cancelled mid-GPU-lock
            payload = await loop.run_in_executor(
                self._executor,
                lambda: self._execute_blocking_analysis(req=req, tasks=tasks),
            )
            return payload
        finally:
            with self._inflight_lock:
                self._inflight_count = max(0, self._inflight_count - 1)
