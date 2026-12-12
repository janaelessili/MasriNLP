"""Unified Egyptian Arabic, Franco, and mixed-language intent classification interface."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import joblib

from src.intent.preprocessing import normalize_for_intent_classical
from src.intent.scope_evaluator import assess_intent_scope
from src.intent.taxonomy import (
    ID_TO_INTENT,
    INTENT_METADATA,
    PREDICTION_STATUS_AMBIGUOUS,
    PREDICTION_STATUS_CONFIDENT,
    PREDICTION_STATUS_LOW_CONFIDENCE,
    PREDICTION_STATUS_UNSUPPORTED,
)
from src.language_detection import LanguageDetector, TokenCategory
from src.pipeline import MasriNLPPipeline, resolve_downstream_text_context

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLASSICAL_INTENT_DIR = PROJECT_ROOT / "models" / "intent" / "selected_classical"
DEFAULT_TRANSFORMER_INTENT_DIR = PROJECT_ROOT / "models" / "intent" / "arabert_intent"
DEFAULT_INTENT_CFG_PATH = PROJECT_ROOT / "configs" / "intent.json"
TRUSTED_MODELS_ROOT = PROJECT_ROOT / "models" / "intent"
VALID_BACKENDS = ("classical", "transformer", "auto")


@dataclass(frozen=True)
class IntentResult:
    """Structured intent prediction separate from sentiment and without external side effects."""

    original_text: str
    processed_text: str
    intent: str
    intent_arabic: str
    intent_english: str
    scenario: str
    top_intents: Tuple[Dict[str, Any], ...]
    class_scores: Dict[str, float]
    score_type: str
    model_name: str
    prediction_status: str
    warnings: Tuple[str, ...]
    processing_time_ms: float
    is_simulation: bool = False
    scope_status: str = ""
    is_actionable_candidate: bool = True
    scope_evidence: Tuple[str, ...] = ()
    scope_warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize intent prediction cleanly matching the Phase 05 schema."""
        return {
            "original_text": self.original_text,
            "processed_text": self.processed_text,
            "intent": self.intent,
            "intent_arabic": self.intent_arabic,
            "intent_english": self.intent_english,
            "scenario": self.scenario,
            "top_intents": list(self.top_intents),
            "class_scores": dict(self.class_scores),
            "score_type": self.score_type,
            "model_name": self.model_name,
            "prediction_status": self.prediction_status,
            "warnings": list(self.warnings),
            "processing_time_ms": round(self.processing_time_ms, 2),
            "is_simulation": self.is_simulation,
        }

    def to_extended_dict(self) -> Dict[str, Any]:
        """Serialize Phase 05 schema plus decoupled Phase 06 actionability & scope assessment."""
        base = self.to_dict()
        base.update(
            {
                "scope_status": self.scope_status,
                "is_actionable_candidate": self.is_actionable_candidate,
                "scope_evidence": list(self.scope_evidence),
                "scope_warnings": list(self.scope_warnings),
            }
        )
        return base


def resolve_auto_intent_policy(
    transformer_dir: Union[str, Path] = DEFAULT_TRANSFORMER_INTENT_DIR,
    classical_dir: Union[str, Path] = DEFAULT_CLASSICAL_INTENT_DIR,
) -> Tuple[str, str]:
    """Select between Transformer and Classical intent models strictly via validation evidence.

    Primary comparison considers validation Macro F1 together with Weighted F1, Accuracy,
    and Balanced Accuracy because rare 2-sample validation classes (e.g., `music_dislikeness`)
    cause sub-0.002 Macro F1 variance while Transformer gains >3.5 points in overall accuracy.
    """
    t_dir = Path(transformer_dir)
    c_dir = Path(classical_dir)

    c_metrics: Dict[str, Any] = {}
    if (c_dir / "metrics.json").is_file():
        c_metrics = json.loads((c_dir / "metrics.json").read_text(encoding="utf-8"))
    c_macro_f1 = float(c_metrics.get("macro_f1", 0.0))
    c_weighted_f1 = float(c_metrics.get("weighted_f1", 0.0))
    c_acc = float(c_metrics.get("accuracy", 0.0))
    c_bacc = float(c_metrics.get("balanced_accuracy", 0.0))

    if (t_dir / "model.safetensors").is_file() and (t_dir / "validation_metrics.json").is_file():
        t_metrics = json.loads((t_dir / "validation_metrics.json").read_text(encoding="utf-8"))
        t_macro_f1 = float(t_metrics.get("macro_f1", 0.0))
        t_weighted_f1 = float(t_metrics.get("weighted_f1", 0.0))
        t_acc = float(t_metrics.get("accuracy", 0.0))
        t_bacc = float(t_metrics.get("balanced_accuracy", 0.0))
        t_top3 = float(t_metrics.get("top3_accuracy", 0.0))

        strict_macro_win = t_macro_f1 >= c_macro_f1
        aggregate_val_win = (
            abs(t_macro_f1 - c_macro_f1) <= 0.005
            and t_weighted_f1 > c_weighted_f1
            and t_acc > c_acc
            and t_bacc > c_bacc
        )
        if strict_macro_win or aggregate_val_win:
            return (
                "transformer",
                f"Auto policy selected AraBERTv02-Twitter intent (val Acc {t_acc:.4f} > {c_acc:.4f}, "
                f"Weighted F1 {t_weighted_f1:.4f} > {c_weighted_f1:.4f}, Balanced Acc {t_bacc:.4f} > {c_bacc:.4f}, "
                f"Top-3 {t_top3:.4f}; Macro F1 {t_macro_f1:.4f} vs classical {c_macro_f1:.4f}).",
            )
        return (
            "classical",
            f"Auto policy selected classical intent classifier (val Macro F1 {c_macro_f1:.4f} > Transformer {t_macro_f1:.4f}).",
        )

    return (
        "classical",
        f"Auto policy selected classical intent classifier because Transformer artifacts were unavailable at {t_dir}.",
    )


class IntentClassifier:
    """Unified intent classifier supporting `classical`, `transformer`, and policy-driven `auto` selection."""

    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        device: str = "auto",
        pipeline: Optional[MasriNLPPipeline] = None,
        allow_untrusted_model_dir: bool = False,
        backend: str = "auto",
        max_length: int = 96,
        top_k: int = 3,
        confidence_threshold: Optional[float] = None,
        margin_threshold: Optional[float] = None,
        classical_model_dir: Union[str, Path] = DEFAULT_CLASSICAL_INTENT_DIR,
    ) -> None:
        if backend not in VALID_BACKENDS:
            raise ValueError(f"Unsupported backend {backend!r}; expected one of {VALID_BACKENDS}.")
        self.requested_backend = backend
        self.active_warnings: List[str] = []
        self._transformer_delegate: Any = None
        self.classifier: Any = None
        self.selection_reason: str = ""
        self.top_k = max(1, int(top_k))

        target_backend = backend
        if backend == "auto":
            t_dir = Path(model_dir) if model_dir is not None else DEFAULT_TRANSFORMER_INTENT_DIR
            target_backend, self.selection_reason = resolve_auto_intent_policy(
                transformer_dir=t_dir,
                classical_dir=classical_model_dir,
            )

        if target_backend == "transformer":
            from src.intent.transformer_classifier import (
                DEFAULT_TRANSFORMER_INTENT_DIR as _DEFAULT_T_DIR,
                TransformerIntentClassifier,
            )

            resolved_t_dir = Path(model_dir) if model_dir is not None else _DEFAULT_T_DIR
            try:
                self._transformer_delegate = TransformerIntentClassifier(
                    model_dir=resolved_t_dir,
                    device=device,
                    max_length=max_length,
                    top_k=top_k,
                    confidence_threshold=confidence_threshold,
                    margin_threshold=margin_threshold,
                    pipeline=pipeline,
                    allow_untrusted_model_dir=allow_untrusted_model_dir,
                )
                self.active_backend = "transformer"
                self.model_dir = self._transformer_delegate.model_dir
                self.model_name = self._transformer_delegate.model_name
                self.score_type = "softmax_probability"
                self.nlp_pipeline = self._transformer_delegate.nlp_pipeline
                self.detector = self._transformer_delegate.detector
                if not self.selection_reason:
                    self.selection_reason = "Explicitly selected 'transformer' intent backend."
                return
            except Exception as exc:
                if backend == "transformer":
                    raise
                fallback_warn = (
                    f"Transformer intent backend failed to load ({type(exc).__name__}: {exc}); "
                    f"explicitly falling back to classical classifier at {classical_model_dir}."
                )
                self.active_warnings.append(fallback_warn)
                self.selection_reason = fallback_warn
                target_backend = "classical"
                model_dir = classical_model_dir

        # Classical backend initialization
        resolved_c_dir = Path(model_dir if model_dir is not None else classical_model_dir).resolve()
        self.model_dir = resolved_c_dir
        if not allow_untrusted_model_dir:
            try:
                self.model_dir.relative_to(TRUSTED_MODELS_ROOT.resolve())
            except ValueError as exc:
                raise ValueError(
                    f"Refusing to deserialize intent artifact outside trusted directory {TRUSTED_MODELS_ROOT}: {self.model_dir}"
                ) from exc

        model_file = self.model_dir / "pipeline.joblib"
        cfg_file = self.model_dir / "model_config.json"
        if not model_file.is_file() or not cfg_file.is_file():
            raise FileNotFoundError(
                f"Expected trained intent artifacts (pipeline.joblib, model_config.json) in {self.model_dir}"
            )

        self.model_config: Dict[str, Any] = json.loads(cfg_file.read_text(encoding="utf-8"))
        self.model_name: str = str(
            self.model_config.get("config_name") or self.model_config.get("model_name") or "classical_intent_model"
        )
        self.classifier = joblib.load(model_file)
        self.class_indices: List[int] = [int(c) for c in getattr(self.classifier, "classes_", list(range(60)))]
        self.score_type = (
            "predict_proba"
            if hasattr(self.classifier, "predict_proba")
            else ("decision_function" if hasattr(self.classifier, "decision_function") else "none")
        )
        self.active_backend = "classical"
        if not self.selection_reason:
            self.selection_reason = "Explicitly selected 'classical' intent backend."

        cfg_data = (
            json.loads(DEFAULT_INTENT_CFG_PATH.read_text(encoding="utf-8"))
            if DEFAULT_INTENT_CFG_PATH.is_file()
            else {}
        )
        unc_cfg = cfg_data.get("uncertainty_policy", {})
        self.confidence_threshold = float(
            confidence_threshold
            if confidence_threshold is not None
            else unc_cfg.get("classical_proba_confidence_threshold", 0.25)
        )
        self.margin_threshold = float(
            margin_threshold
            if margin_threshold is not None
            else (
                unc_cfg.get("classical_decision_margin_threshold", 0.15)
                if self.score_type == "decision_function"
                else 0.08
            )
        )

        self.nlp_pipeline = pipeline or MasriNLPPipeline.from_config(
            device=device,
            lazy_load_model=True,
        )
        self.detector: LanguageDetector = self.nlp_pipeline.detector

    def predict(self, text: str, precomputed_pipeline: Optional[Any] = None) -> IntentResult:
        """Predict intent without executing any external action."""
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

        processed_text = normalize_for_intent_classical(working_text)
        if not processed_text:
            raise ValueError("Input text became empty after intent normalization.")

        unsupported_lang = False
        if detected_language == "english":
            unsupported_lang = True
            warnings.append(
                "Input appears to be English-only; the MASSIVE intent classifier is trained on Arabic (ar-SA) and English-only intent classification is not validated."
            )
        elif detected_language in {"structured_only", "unknown"}:
            unsupported_lang = True
            warnings.append(
                f"Input detected as '{detected_language}' without clear Arabic/Franco request words; intent prediction is unreliable."
            )

        amb = [
            (s["text"] if isinstance(s, dict) else s.text)
            for s in spans
            if (s.get("category") if isinstance(s, dict) else getattr(s.category, "value", None)) == TokenCategory.AMBIGUOUS.value
        ]
        if amb:
            warnings.append(f"Ambiguous token(s) retained verbatim: {', '.join(amb)}.")

        pred_id = int(self.classifier.predict([processed_text])[0])
        if hasattr(self.classifier, "predict_proba"):
            raw = self.classifier.predict_proba([processed_text])[0]
            ranked_pos = sorted(range(len(raw)), key=lambda i: float(raw[i]), reverse=True)
            class_scores = {ID_TO_INTENT[self.class_indices[p]]: round(float(raw[p]), 6) for p in ranked_pos}
            top1_score = float(raw[ranked_pos[0]])
            top2_score = float(raw[ranked_pos[1]]) if len(ranked_pos) > 1 else 0.0
            score_values = [float(raw[p]) for p in ranked_pos]
        elif hasattr(self.classifier, "decision_function"):
            raw = self.classifier.decision_function([processed_text])[0]
            ranked_pos = sorted(range(len(raw)), key=lambda i: float(raw[i]), reverse=True)
            class_scores = {ID_TO_INTENT[self.class_indices[p]]: round(float(raw[p]), 6) for p in ranked_pos}
            top1_score = float(raw[ranked_pos[0]])
            top2_score = float(raw[ranked_pos[1]]) if len(ranked_pos) > 1 else 0.0
            score_values = [float(raw[p]) for p in ranked_pos]
        else:
            ranked_pos = []
            class_scores = {}
            top1_score = 0.0
            top2_score = 0.0
            score_values = []

        top_intents: List[Dict[str, Any]] = []
        if ranked_pos:
            for rank_pos, pos in enumerate(ranked_pos[: self.top_k], start=1):
                cid = self.class_indices[pos]
                spec = INTENT_METADATA[ID_TO_INTENT[cid]]
                top_intents.append(
                    {
                        "rank": rank_pos,
                        "intent": spec.intent,
                        "intent_id": spec.intent_id,
                        "intent_english": spec.intent_english,
                        "intent_arabic": spec.intent_arabic,
                        "scenario": spec.scenario,
                        "score": round(score_values[rank_pos - 1], 6),
                    }
                )
        else:
            spec = INTENT_METADATA[ID_TO_INTENT[pred_id]]
            top_intents.append(
                {
                    "rank": 1,
                    "intent": spec.intent,
                    "intent_id": spec.intent_id,
                    "intent_english": spec.intent_english,
                    "intent_arabic": spec.intent_arabic,
                    "scenario": spec.scenario,
                    "score": 1.0,
                }
            )

        top_intent_name = ID_TO_INTENT[pred_id]
        margin = top1_score - top2_score
        if unsupported_lang:
            prediction_status = PREDICTION_STATUS_UNSUPPORTED
        elif detected_language == "ambiguous":
            prediction_status = PREDICTION_STATUS_AMBIGUOUS
        elif self.score_type == "predict_proba" and top1_score < self.confidence_threshold:
            prediction_status = PREDICTION_STATUS_LOW_CONFIDENCE
            warnings.append(
                f"Low predicted probability ({top1_score:.3f} < {self.confidence_threshold:.2f}); request may be underspecified or out of domain."
            )
        elif self.score_type in {"predict_proba", "decision_function"} and margin < self.margin_threshold:
            prediction_status = PREDICTION_STATUS_AMBIGUOUS
            warnings.append(
                f"Small score margin ({margin:.3f} < {self.margin_threshold:.2f}) between top-2 candidates; intent may be ambiguous."
            )
        else:
            prediction_status = PREDICTION_STATUS_CONFIDENT

        scope_res = assess_intent_scope(
            original_text=text,
            processed_text=processed_text,
            detected_language=detected_language,
            token_spans=spans,
            top_intents=top_intents,
            score_type=self.score_type,
            model_prediction_status=prediction_status,
            conf_threshold=self.confidence_threshold,
            margin_threshold=self.margin_threshold,
        )

        spec_top = INTENT_METADATA[top_intent_name]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return IntentResult(
            original_text=text,
            processed_text=processed_text,
            intent=spec_top.intent,
            intent_arabic=spec_top.intent_arabic,
            intent_english=spec_top.intent_english,
            scenario=spec_top.scenario,
            top_intents=tuple(top_intents),
            class_scores=class_scores,
            score_type=self.score_type,
            model_name=self.model_name,
            prediction_status=prediction_status,
            warnings=tuple(dict.fromkeys(warnings)),
            processing_time_ms=elapsed_ms,
            is_simulation=False,
            scope_status=scope_res.scope_status,
            is_actionable_candidate=scope_res.is_actionable_candidate,
            scope_evidence=scope_res.evidence,
            scope_warnings=scope_res.warnings,
        )

    def predict_batch(self, texts: Iterable[str]) -> List[IntentResult]:
        """Classify multiple texts sequentially reusing loaded models."""
        return [self.predict(t) for t in texts]


def create_intent_classifier(
    backend: str = "auto",
    device: str = "auto",
    model_dir: Optional[Union[str, Path]] = None,
    max_length: int = 96,
    top_k: int = 3,
) -> IntentClassifier:
    """Create a configured intent classifier (`auto`, `transformer`, or `classical`)."""
    return IntentClassifier(
        model_dir=model_dir,
        device=device,
        backend=backend,
        max_length=max_length,
        top_k=top_k,
    )
