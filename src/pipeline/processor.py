"""End-to-end Egyptian Arabic & Franco NLP pipeline orchestrating detection, routing, and normalization."""

from __future__ import annotations

import json
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.code_switching import CodeSwitchingHandler
from src.language_detection import LanguageDetector
from src.normalization import EgyptianArabicNormalizer
from src.transliteration import ByT5Transliterator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "pipeline.json"


@dataclass(frozen=True)
class PipelineResult:
    """Structured end-to-end output matching the MasriNLP Phase 03 response schema."""

    original_text: str
    detected_language: str
    detected_scripts: Tuple[str, ...]
    dialect_assessment: str
    language_spans: Tuple[Dict[str, Any], ...]
    raw_transliteration: str
    code_switching_output: str
    normalized_text: str
    protected_tokens: Tuple[Dict[str, Any], ...]
    warnings: Tuple[str, ...]
    processing_time_ms: float
    model_used: Optional[str]
    is_simulation: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Serialize pipeline result to the standard JSON schema."""
        return {
            "original_text": self.original_text,
            "detected_language": self.detected_language,
            "detected_scripts": list(self.detected_scripts),
            "dialect_assessment": self.dialect_assessment,
            "language_spans": list(self.language_spans),
            "raw_transliteration": self.raw_transliteration,
            "code_switching_output": self.code_switching_output,
            "normalized_text": self.normalized_text,
            "protected_tokens": list(self.protected_tokens),
            "warnings": list(self.warnings),
            "processing_time_ms": round(self.processing_time_ms, 2),
            "model_used": self.model_used,
            "is_simulation": self.is_simulation,
        }


class MasriNLPPipeline:
    """Reusable pipeline reusing one ByT5Transliterator instance across requests."""

    def __init__(
        self,
        detector: Optional[LanguageDetector] = None,
        code_switcher: Optional[CodeSwitchingHandler] = None,
        normalizer: Optional[EgyptianArabicNormalizer] = None,
        transliterator: Optional[ByT5Transliterator] = None,
        inference_config_path: Path | str = PROJECT_ROOT / "configs" / "byt5_inference.json",
        model_name: str = "byt5_short_expanded_v1",
        device: str = "auto",
        include_raw_transliteration: bool = True,
        max_input_chars: int = 2000,
        lazy_load_model: bool = False,
        profile: str = "legacy",
    ) -> None:
        self.detector = detector or LanguageDetector()
        self.code_switcher = code_switcher or CodeSwitchingHandler()
        self.normalizer = normalizer or EgyptianArabicNormalizer()
        self.inference_config_path = Path(inference_config_path)
        self.model_name = model_name
        self.device = device
        self.include_raw_transliteration = bool(include_raw_transliteration)
        self.max_input_chars = int(max_input_chars)
        self.profile = str(profile)
        self._transliterator: Optional[ByT5Transliterator] = transliterator
        self.total_requests: int = 0
        self.byt5_invocation_count: int = 0

        if self._transliterator is None and not lazy_load_model:
            self._transliterator = ByT5Transliterator.from_config(
                self.inference_config_path,
                device=self.device,
            )

    @classmethod
    def from_profile(
        cls,
        profile: str = "improved",
        device: str = "auto",
        lazy_load_model: Optional[bool] = None,
    ) -> "MasriNLPPipeline":
        """Instantiate either 'legacy' (Phase 03 v1) or 'improved' (Phase 06 v2) pipeline profile."""
        if profile == "legacy":
            cfg_path = PROJECT_ROOT / "configs" / "pipeline.json"
        elif profile == "improved":
            cfg_path = PROJECT_ROOT / "configs" / "pipeline_v2.json"
        else:
            raise ValueError(f"Unsupported pipeline profile {profile!r}; expected 'legacy' or 'improved'.")
        return cls.from_config(config_path=cfg_path, device=device, lazy_load_model=lazy_load_model)

    @classmethod
    def from_config(
        cls,
        config_path: Path | str = DEFAULT_CONFIG_PATH,
        device: str = "auto",
        lazy_load_model: Optional[bool] = None,
    ) -> "MasriNLPPipeline":
        """Build pipeline components from JSON configuration."""
        cfg_file = Path(config_path)
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

        def _resolve(rel_or_abs: str) -> Path:
            p = Path(rel_or_abs)
            return p if p.is_absolute() else PROJECT_ROOT / p

        detector = LanguageDetector(
            _resolve(cfg.get("language_detection_config_path", "configs/language_detection.json"))
        )
        code_switcher = CodeSwitchingHandler(
            _resolve(cfg.get("code_switching_config_path", "configs/code_switching.json"))
        )
        normalizer = EgyptianArabicNormalizer(
            _resolve(cfg.get("normalization_config_path", "configs/normalization.json"))
        )
        inf_cfg_path = _resolve(cfg.get("inference_config_path", "configs/byt5_inference.json"))
        lazy = bool(cfg.get("lazy_load_model", False)) if lazy_load_model is None else bool(lazy_load_model)

        return cls(
            detector=detector,
            code_switcher=code_switcher,
            normalizer=normalizer,
            inference_config_path=inf_cfg_path,
            model_name=str(cfg.get("model_name", "byt5_short_expanded_v1")),
            device=device,
            include_raw_transliteration=bool(cfg.get("include_raw_transliteration", True)),
            max_input_chars=int(cfg.get("max_input_chars", 2000)),
            lazy_load_model=lazy,
            profile=str(cfg.get("profile", "legacy")),
        )

    @property
    def transliterator(self) -> ByT5Transliterator:
        """Return the singleton ByT5Transliterator instance, initializing lazily if needed."""
        if self._transliterator is None:
            self._transliterator = ByT5Transliterator.from_config(
                self.inference_config_path,
                device=self.device,
            )
        return self._transliterator

    def _validate_input(self, text: str) -> Tuple[str, List[str]]:
        if not isinstance(text, str):
            raise TypeError(f"Expected str input, got {type(text).__name__}")
        warnings: List[str] = []
        nfc = unicodedata.normalize("NFC", text)
        stripped = nfc.strip()
        if not stripped:
            raise ValueError("Input text must be non-empty.")
        if len(nfc) > self.max_input_chars:
            raise ValueError(
                f"Input length ({len(nfc)} chars) exceeds max_input_chars ({self.max_input_chars})."
            )
        if len(nfc) > 220:
            warnings.append(
                f"Long input ({len(nfc)} chars); Franco spans above {self.code_switcher.max_franco_chunk_chars} chars are chunked safely."
            )
        return text, warnings

    def process(
        self,
        text: str,
        include_raw_transliteration: Optional[bool] = None,
        precomputed_detection: Optional[Any] = None,
    ) -> PipelineResult:
        """Run full detection, span-routed transliteration, code-switching, and normalization."""
        raw_input, validation_warnings = self._validate_input(text)
        t0 = time.perf_counter()

        detection = precomputed_detection if precomputed_detection is not None else self.detector.detect(raw_input)
        want_raw = (
            self.include_raw_transliteration
            if include_raw_transliteration is None
            else bool(include_raw_transliteration)
        )

        def _transliterate_chunks(chunks: List[str]) -> List[Any]:
            return self.transliterator.transliterate_batch(chunks, batch_size=8)

        def _norm_franco(seg: str) -> str:
            return self.normalizer.normalize_franco_input(seg).normalized_text

        cs_result = self.code_switcher.process(
            text=detection.text,
            token_spans=detection.token_spans,
            transliterate_fn=_transliterate_chunks,
            franco_input_normalizer=_norm_franco,
        )

        raw_translit = ""
        if cs_result.model_invoked:
            # Always reuse single-segment ByT5 output at zero extra GPU cost; run a separate whole-sentence
            # unprotected ByT5 pass only when explicitly requested (`want_raw=True`) to avoid 2x latency.
            if (
                len(cs_result.routed_segments) == 1
                and cs_result.routed_segments[0]["segment_type"] == "franco"
                and _norm_franco(detection.text) == detection.text.strip()
            ):
                raw_translit = cs_result.code_switching_output
            elif want_raw:
                raw_res = self.transliterator.transliterate(detection.text)
                raw_translit = raw_res.prediction

        norm_res = self.normalizer.normalize_display(
            cs_result.code_switching_output,
            protected_ranges=cs_result.output_protected_ranges,
        )

        all_warnings = tuple(
            dict.fromkeys([*validation_warnings, *detection.warnings, *cs_result.warnings])
        )
        self.total_requests += 1
        if cs_result.model_invoked:
            self.byt5_invocation_count += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        model_used = self.model_name if cs_result.model_invoked else None

        return PipelineResult(
            original_text=raw_input,
            detected_language=detection.detected_language,
            detected_scripts=detection.detected_scripts,
            dialect_assessment=detection.dialect_assessment,
            language_spans=tuple(s.to_dict() for s in detection.token_spans),
            raw_transliteration=raw_translit,
            code_switching_output=cs_result.code_switching_output,
            normalized_text=norm_res.normalized_text,
            protected_tokens=cs_result.protected_tokens,
            warnings=all_warnings,
            processing_time_ms=elapsed_ms,
            model_used=model_used,
            is_simulation=False,
        )

    def process_batch(
        self,
        texts: Iterable[str],
        include_raw_transliteration: Optional[bool] = None,
    ) -> List[PipelineResult]:
        """Process multiple inputs sequentially reusing the loaded model."""
        return [
            self.process(item, include_raw_transliteration=include_raw_transliteration)
            for item in texts
        ]


def resolve_downstream_text_context(
    text: str,
    detector: LanguageDetector,
    nlp_pipeline: MasriNLPPipeline,
    precomputed_pipeline: Optional[PipelineResult] = None,
) -> Tuple[str, str, Tuple[Any, ...], List[str]]:
    """Return `(working_text, detected_language, spans, warnings)` without duplicate ByT5 calls."""
    extra_warnings: List[str] = []
    if precomputed_pipeline is not None:
        working_text = precomputed_pipeline.normalized_text
        detected_language = precomputed_pipeline.detected_language
        spans = precomputed_pipeline.language_spans
        for w in precomputed_pipeline.warnings:
            if "dialect cannot be reliably inferred" not in w and "script alone does not prove dialect" not in w:
                extra_warnings.append(w)
        return working_text, detected_language, spans, extra_warnings

    detection = detector.detect(text)
    has_franco = any(getattr(getattr(s, "category", None), "value", None) == "FRANCO" for s in detection.token_spans)
    if has_franco:
        pipe_res = nlp_pipeline.process(text, include_raw_transliteration=False)
        working_text = pipe_res.normalized_text
        for w in pipe_res.warnings:
            if "dialect cannot be reliably inferred" not in w and "script alone does not prove dialect" not in w:
                extra_warnings.append(w)
    else:
        working_text = text
    return working_text, detection.detected_language, detection.token_spans, extra_warnings
