"""Unified Egyptian Arabic, Franco, and mixed-language sentiment classifier interface."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import joblib

from src.language_detection import LanguageDetector, TokenCategory
from src.pipeline import MasriNLPPipeline, resolve_downstream_text_context
from src.sentiment.preprocessing import CANONICAL_LABELS, normalize_for_sentiment

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "sentiment" / "selected"
DEFAULT_TRANSFORMER_DIR = PROJECT_ROOT / "models" / "sentiment" / "arabert_twitter"
DEFAULT_TRANSFORMER_CFG_PATH = PROJECT_ROOT / "configs" / "sentiment_transformer.json"
TRUSTED_MODELS_ROOT = PROJECT_ROOT / "models" / "sentiment"
VALID_BACKENDS = ("classical", "transformer", "auto")


DEFAULT_MIN_MAX_PROB = 0.50
DEFAULT_MIN_MARGIN = 0.12
DEFAULT_MIN_DECISION_MARGIN = 0.25


def assess_sentiment_uncertainty(
    class_scores: Dict[str, float],
    score_type: str,
    *,
    min_max_prob: float = DEFAULT_MIN_MAX_PROB,
    min_margin: float = DEFAULT_MIN_MARGIN,
    min_decision_margin: float = DEFAULT_MIN_DECISION_MARGIN,
) -> Tuple[str, float, float, Optional[float], Optional[str]]:
    """Evaluate prediction reliability strictly from raw model scores without relabeling classes."""
    if not class_scores:
        return "uncertain", 0.0, 0.0, None, "No class scores available for reliability evaluation."

    ordered = sorted((float(v) for v in class_scores.values()), reverse=True)
    top1 = ordered[0]
    top2 = ordered[1] if len(ordered) > 1 else 0.0
    margin = round(top1 - top2, 6)

    if score_type in {"softmax_probability", "predict_proba"}:
        # Normalized Shannon entropy in [0, 1] across the 4 classes
        denom = math.log(max(len(ordered), 2))
        entropy = round(
            float(-sum(p * math.log(max(p, 1e-12)) for p in ordered if p > 0.0) / denom),
            6,
        )
        reasons: List[str] = []
        if top1 < min_max_prob:
            reasons.append(f"top score {top1:.3f} < {min_max_prob:.2f}")
        if margin < min_margin:
            reasons.append(f"top-1/top-2 margin {margin:.3f} < {min_margin:.2f}")
        if reasons:
            return (
                "uncertain",
                round(top1, 6),
                margin,
                entropy,
                "Competing sentiment class probabilities (" + "; ".join(reasons) + ").",
            )
        return "confident", round(top1, 6), margin, entropy, None

    if score_type == "decision_function":
        # Linear SVM margins are NOT calibrated probabilities; inspect boundary separation only
        if margin < min_decision_margin:
            return (
                "uncertain",
                round(top1, 6),
                margin,
                None,
                f"Narrow SVM decision margin ({margin:.3f} < {min_decision_margin:.2f}); nearby competing classes.",
            )
        return "confident", round(top1, 6), margin, None, None

    return "uncertain", round(top1, 6), margin, None, f"Score type '{score_type}' lacks reliability thresholds."


@dataclass(frozen=True)
class SentimentResult:
    """Structured sentiment prediction matching the Phase 04A/04B schema."""

    original_text: str
    processed_text: str
    sentiment: str
    model_name: str
    class_scores: Dict[str, float]
    score_type: str
    warnings: Tuple[str, ...]
    processing_time_ms: float
    is_simulation: bool = False
    prediction_status: str = "confident"
    top1_score: float = 0.0
    score_margin: float = 0.0
    score_entropy: Optional[float] = None
    uncertainty_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize sentiment prediction to the canonical 9-key Phase 04A/04B JSON dictionary."""
        return {
            "original_text": self.original_text,
            "processed_text": self.processed_text,
            "sentiment": self.sentiment,
            "model_name": self.model_name,
            "class_scores": dict(self.class_scores),
            "score_type": self.score_type,
            "warnings": list(self.warnings),
            "processing_time_ms": round(self.processing_time_ms, 2),
            "is_simulation": self.is_simulation,
        }

    def to_extended_dict(self) -> Dict[str, Any]:
        """Serialize sentiment prediction plus Phase 08B uncertainty diagnostics for MasriEngine."""
        payload = self.to_dict()
        payload.update(
            {
                "prediction_status": self.prediction_status,
                "top1_score": self.top1_score,
                "score_margin": self.score_margin,
                "score_entropy": self.score_entropy,
                "uncertainty_reason": self.uncertainty_reason,
            }
        )
        return payload


def resolve_auto_sentiment_policy(
    transformer_dir: Union[str, Path] = DEFAULT_TRANSFORMER_DIR,
    classical_dir: Union[str, Path] = DEFAULT_MODEL_DIR,
    cfg_path: Union[str, Path] = DEFAULT_TRANSFORMER_CFG_PATH,
) -> Tuple[str, str]:
    """Documented automatic backend selection policy comparing Transformer vs classical validation Macro F1."""
    t_dir = Path(transformer_dir)
    c_dir = Path(classical_dir)
    baseline_f1 = 0.43776
    if Path(cfg_path).is_file():
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        baseline_f1 = float(cfg.get("artifacts", {}).get("classical_baseline_macro_f1", baseline_f1))
    elif (c_dir / "metrics.json").is_file():
        c_metrics = json.loads((c_dir / "metrics.json").read_text(encoding="utf-8"))
        baseline_f1 = float(c_metrics.get("macro_f1", baseline_f1))

    metrics_file = t_dir / "validation_metrics.json"
    weights_file = t_dir / "model.safetensors"
    if t_dir.is_dir() and weights_file.is_file() and metrics_file.is_file():
        t_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        t_f1 = float(t_metrics.get("macro_f1", 0.0))
        if t_f1 > baseline_f1:
            return (
                "transformer",
                f"Auto policy selected AraBERTv02-Twitter (val Macro F1 {t_f1:.4f} > classical baseline {baseline_f1:.4f}).",
            )
        return (
            "classical",
            f"Auto policy selected classical baseline (Transformer val Macro F1 {t_f1:.4f} <= {baseline_f1:.4f}).",
        )
    return (
        "classical",
        f"Auto policy fell back to classical baseline because exported Transformer artifacts were unavailable at {t_dir}.",
    )


class SentimentClassifier:
    """Unified sentiment classifier supporting `classical`, `transformer`, and policy-driven `auto` selection.

    Defaults to `backend="classical"` when omitted so existing Phase 04A callers and
    calibrated/classical contracts remain 100% backward compatible. Pass `backend="auto"`
    (recommended for new integrations) or `backend="transformer"` to select fine-tuned AraBERTv02-Twitter.
    """

    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        device: str = "auto",
        pipeline: Optional[MasriNLPPipeline] = None,
        allow_untrusted_model_dir: bool = False,
        backend: str = "classical",
        max_length: int = 128,
        classical_model_dir: Union[str, Path] = DEFAULT_MODEL_DIR,
    ) -> None:
        if backend not in VALID_BACKENDS:
            raise ValueError(f"Unsupported backend {backend!r}; expected one of {VALID_BACKENDS}.")
        self.requested_backend = backend
        self.active_warnings: List[str] = []
        self._transformer_delegate: Any = None
        self.classifier: Any = None
        self.selection_reason: str = ""

        target_backend = backend
        if backend == "auto":
            t_dir = Path(model_dir) if model_dir is not None else DEFAULT_TRANSFORMER_DIR
            target_backend, self.selection_reason = resolve_auto_sentiment_policy(
                transformer_dir=t_dir,
                classical_dir=classical_model_dir,
            )

        if target_backend == "transformer":
            from src.sentiment.transformer_classifier import (
                DEFAULT_TRANSFORMER_MODEL_DIR,
                TransformerSentimentClassifier,
            )

            resolved_t_dir = Path(model_dir) if model_dir is not None else DEFAULT_TRANSFORMER_MODEL_DIR
            try:
                self._transformer_delegate = TransformerSentimentClassifier(
                    model_dir=resolved_t_dir,
                    device=device,
                    max_length=max_length,
                    pipeline=pipeline,
                    allow_untrusted_model_dir=allow_untrusted_model_dir,
                )
                self.active_backend = "transformer"
                self.model_dir = self._transformer_delegate.model_dir
                self.model_name = self._transformer_delegate.model_name
                self.score_type = "softmax_probability"
                self.nlp_pipeline = self._transformer_delegate.nlp_pipeline
                self.detector = self._transformer_delegate.detector
                self.classes = list(CANONICAL_LABELS)
                if not self.selection_reason:
                    self.selection_reason = "Explicitly selected 'transformer' backend."
                return
            except Exception as exc:
                if backend == "transformer":
                    raise
                # Explicit fallback reporting on auto backend when Transformer load fails
                fallback_warn = (
                    f"Transformer backend failed to load ({type(exc).__name__}: {exc}); "
                    f"explicitly falling back to classical classifier at {classical_model_dir}."
                )
                self.active_warnings.append(fallback_warn)
                self.selection_reason = fallback_warn
                target_backend = "classical"
                model_dir = classical_model_dir

        # Classical backend initialization (default / fallback)
        resolved_c_dir = Path(model_dir if model_dir is not None else classical_model_dir).resolve()
        self.model_dir = resolved_c_dir
        if not allow_untrusted_model_dir:
            try:
                self.model_dir.relative_to(TRUSTED_MODELS_ROOT.resolve())
            except ValueError as exc:
                raise ValueError(
                    f"Refusing to deserialize artifact outside trusted directory {TRUSTED_MODELS_ROOT}: {self.model_dir}"
                ) from exc

        model_file = self.model_dir / "pipeline.joblib"
        cfg_file = self.model_dir / "model_config.json"
        if not model_file.is_file() or not cfg_file.is_file():
            raise FileNotFoundError(
                f"Expected trained sentiment artifacts (pipeline.joblib, model_config.json) in {self.model_dir}"
            )

        self.model_config: Dict[str, Any] = json.loads(cfg_file.read_text(encoding="utf-8"))
        self.model_name: str = str(
            self.model_config.get("config_name") or self.model_config.get("model_name") or "sentiment_model"
        )
        self.classifier = joblib.load(model_file)
        self.classes: List[str] = [str(c) for c in getattr(self.classifier, "classes_", CANONICAL_LABELS)]
        self.score_type = (
            "predict_proba"
            if hasattr(self.classifier, "predict_proba")
            else ("decision_function" if hasattr(self.classifier, "decision_function") else "none")
        )
        self.active_backend = "classical"
        if not self.selection_reason:
            self.selection_reason = "Explicitly selected 'classical' backend."

        # Use lazy_load_model=True so Arabic-only sentiment requests never load ByT5 unnecessarily
        self.nlp_pipeline = pipeline or MasriNLPPipeline.from_config(
            device=device,
            lazy_load_model=True,
        )
        self.detector: LanguageDetector = self.nlp_pipeline.detector

    @staticmethod
    def _has_transliteratable_franco(text: str, detector: LanguageDetector) -> Tuple[bool, Any]:
        """Inspect text with LanguageDetector without invoking ByT5 unless Franco spans exist."""
        detection = detector.detect(text)
        has_franco = any(s.category == TokenCategory.FRANCO for s in detection.token_spans)
        return has_franco, detection

    def _extract_scores(self, text_input: str) -> Tuple[str, Dict[str, float], str]:
        pred = str(self.classifier.predict([text_input])[0])
        if hasattr(self.classifier, "predict_proba"):
            raw = self.classifier.predict_proba([text_input])[0]
            scores = {cls: round(float(val), 6) for cls, val in zip(self.classes, raw)}
            return pred, scores, "predict_proba"
        if hasattr(self.classifier, "decision_function"):
            raw = self.classifier.decision_function([text_input])[0]
            scores_arr = [float(raw)] if len(self.classes) == 2 else [float(x) for x in raw]
            scores = {cls: round(val, 6) for cls, val in zip(self.classes, scores_arr)}
            return pred, scores, "decision_function"
        return pred, {}, "none"

    def predict(self, text: str, precomputed_pipeline: Optional[Any] = None) -> SentimentResult:
        """Predict sentiment (`POSITIVE`, `NEGATIVE`, `MIXED`, `OBJECTIVE`) for a single text."""
        if self._transformer_delegate is not None:
            return self._transformer_delegate.predict(text, precomputed_pipeline=precomputed_pipeline)

        if not isinstance(text, str):
            raise TypeError(f"Expected str input, got {type(text).__name__}")
        nfc = unicodedata.normalize("NFC", text).strip()
        if not nfc:
            raise ValueError("Input text must be non-empty.")

        t0 = time.perf_counter()
        warnings: List[str] = list(self.active_warnings)

        working_text, detected_language, spans, pipe_warns = resolve_downstream_text_context(
            text=text,
            detector=self.detector,
            nlp_pipeline=self.nlp_pipeline,
            precomputed_pipeline=precomputed_pipeline,
        )
        warnings.extend(pipe_warns)

        processed_text = normalize_for_sentiment(working_text)
        if not processed_text:
            raise ValueError("Input text became empty after sentiment normalization.")

        if detected_language == "english":
            warnings.append(
                "Input appears to be English-only; the ASTD classifier is trained on Arabic and English-only sentiment performance is not validated."
            )
        elif detected_language in {"structured_only", "unknown", "ambiguous"}:
            warnings.append(
                f"Input detected as '{detected_language}' without clear Arabic/Franco sentiment words; reliability may be low."
            )

        amb = [
            (s["text"] if isinstance(s, dict) else s.text)
            for s in spans
            if (s.get("category") if isinstance(s, dict) else getattr(s.category, "value", None)) == TokenCategory.AMBIGUOUS.value
        ]
        if amb:
            warnings.append(f"Ambiguous token(s) retained verbatim: {', '.join(amb)}.")

        sentiment, class_scores, score_type = self._extract_scores(processed_text)
        pred_status, top1_sc, margin_sc, entropy_sc, unc_reason = assess_sentiment_uncertainty(
            class_scores, score_type
        )
        if unc_reason:
            warnings.append(
                f"Sentiment reliability uncertainty flagged ({pred_status}): {unc_reason} Inspect all four class scores (including MIXED)."
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return SentimentResult(
            original_text=text,
            processed_text=processed_text,
            sentiment=sentiment,
            model_name=self.model_name,
            class_scores=class_scores,
            score_type=score_type,
            warnings=tuple(dict.fromkeys(warnings)),
            processing_time_ms=elapsed_ms,
            is_simulation=False,
            prediction_status=pred_status,
            top1_score=top1_sc,
            score_margin=margin_sc,
            score_entropy=entropy_sc,
            uncertainty_reason=unc_reason,
        )

    def predict_batch(self, texts: Iterable[str]) -> List[SentimentResult]:
        """Classify multiple texts sequentially reusing loaded models."""
        return [self.predict(t) for t in texts]


def create_sentiment_classifier(
    backend: str = "auto",
    device: str = "auto",
    model_dir: Optional[Union[str, Path]] = None,
    max_length: int = 128,
) -> SentimentClassifier:
    """Create a configured sentiment classifier (`auto`, `transformer`, or `classical`)."""
    return SentimentClassifier(
        model_dir=model_dir,
        device=device,
        backend=backend,
        max_length=max_length,
    )
