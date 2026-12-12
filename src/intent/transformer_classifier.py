"""Local inference wrapper for fine-tuned AraBERTv02-Twitter 60-class intent classification."""

from __future__ import annotations

import json
from pathlib import Path
import time
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.intent.preprocessing import normalize_for_intent_arabert
from src.intent.scope_evaluator import assess_intent_scope
from src.intent.taxonomy import (
    ID_TO_INTENT,
    INTENT_METADATA,
    MASSIVE_INTENTS,
    PREDICTION_STATUS_AMBIGUOUS,
    PREDICTION_STATUS_CONFIDENT,
    PREDICTION_STATUS_LOW_CONFIDENCE,
    PREDICTION_STATUS_UNSUPPORTED,
)
from src.language_detection import LanguageDetector, TokenCategory
from src.pipeline import MasriNLPPipeline, resolve_downstream_text_context

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRANSFORMER_INTENT_DIR = PROJECT_ROOT / "models" / "intent" / "arabert_intent"
DEFAULT_INTENT_CFG_PATH = PROJECT_ROOT / "configs" / "intent.json"
TRUSTED_INTENT_DIRS = (
    PROJECT_ROOT / "models" / "intent",
    PROJECT_ROOT / "checkpoints" / "intent",
)
REQUIRED_INTENT_TRANSFORMER_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer_config.json",
    "vocab.txt",
)
MIN_ARABERT_INTENT_VRAM_MIB = 700.0


class TransformerIntentClassifier:
    """Loads fine-tuned AraBERTv02-Twitter 60-intent safetensors weights for local inference."""

    def __init__(
        self,
        model_dir: Union[str, Path] = DEFAULT_TRANSFORMER_INTENT_DIR,
        device: str = "auto",
        max_length: int = 96,
        top_k: int = 3,
        confidence_threshold: Optional[float] = None,
        margin_threshold: Optional[float] = None,
        pipeline: Optional[MasriNLPPipeline] = None,
        allow_untrusted_model_dir: bool = False,
        min_cuda_free_mib: float = MIN_ARABERT_INTENT_VRAM_MIB,
    ) -> None:
        self.model_dir = Path(model_dir).resolve()
        if not allow_untrusted_model_dir:
            if not any(self._is_within(self.model_dir, root.resolve()) for root in TRUSTED_INTENT_DIRS):
                raise ValueError(
                    f"Refusing to load Transformer intent model outside trusted directories {TRUSTED_INTENT_DIRS}: {self.model_dir}"
                )

        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Transformer intent model directory not found: {self.model_dir}")
        missing = [f for f in REQUIRED_INTENT_TRANSFORMER_FILES if not (self.model_dir / f).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Transformer intent model directory {self.model_dir} is missing required files: {missing}"
            )

        self.max_length = int(max_length)
        if self.max_length < 8 or self.max_length > 512:
            raise ValueError(f"max_length must be between 8 and 512, got {self.max_length}")
        self.top_k = max(1, min(int(top_k), len(MASSIVE_INTENTS)))

        # Load documented uncertainty thresholds from configs/intent.json if not explicitly overridden
        cfg_data = (
            json.loads(DEFAULT_INTENT_CFG_PATH.read_text(encoding="utf-8"))
            if DEFAULT_INTENT_CFG_PATH.is_file()
            else {}
        )
        unc_cfg = cfg_data.get("uncertainty_policy", {})
        self.confidence_threshold = float(
            confidence_threshold
            if confidence_threshold is not None
            else unc_cfg.get("transformer_confidence_threshold", 0.40)
        )
        self.margin_threshold = float(
            margin_threshold
            if margin_threshold is not None
            else unc_cfg.get("transformer_margin_threshold", 0.10)
        )

        self.init_warnings: List[str] = []
        self.device_str, fallback_msg = self._resolve_device(device, float(min_cuda_free_mib))
        if fallback_msg:
            self.init_warnings.append(fallback_msg)
        self.torch_device = torch.device(self.device_str)

        self.provenance: Dict[str, Any] = {}
        prov_file = self.model_dir / "provenance.json"
        if prov_file.is_file():
            self.provenance = json.loads(prov_file.read_text(encoding="utf-8"))

        self.model_name: str = str(
            self.provenance.get("selected_experiment")
            or f"arabert_intent ({self.model_dir.name})"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            use_fast=True,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
        ).to(self.torch_device)
        self.model.eval()

        cfg_id2label = getattr(self.model.config, "id2label", None) or {}
        if cfg_id2label:
            self.id2label: Dict[int, str] = {int(k): str(v) for k, v in cfg_id2label.items()}
        else:
            self.id2label = dict(ID_TO_INTENT)

        # Lazy ByT5 initialization prevents loading ByT5 for Arabic-only or English-only utterances
        self.nlp_pipeline = pipeline or MasriNLPPipeline.from_config(
            device=device,
            lazy_load_model=True,
        )
        self.detector: LanguageDetector = self.nlp_pipeline.detector

    @staticmethod
    def _is_within(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    @staticmethod
    def _resolve_device(device: str, min_cuda_free_mib: float) -> Tuple[str, Optional[str]]:
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"Unsupported device {device!r}; expected 'auto', 'cpu', or 'cuda'.")
        if device == "cpu":
            return "cpu", None
        if not torch.cuda.is_available():
            if device == "cuda":
                raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
            return "cpu", "CUDA unavailable; loaded TransformerIntentClassifier explicitly on CPU."

        free_b, _ = torch.cuda.mem_get_info(0)
        free_mib = free_b / (1024**2)
        if free_mib < min_cuda_free_mib:
            if device == "cuda":
                raise RuntimeError(
                    f"Insufficient free CUDA VRAM ({free_mib:.1f} MiB < {min_cuda_free_mib:.1f} MiB required) for AraBERT intent model."
                )
            return (
                "cpu",
                f"Low free CUDA VRAM ({free_mib:.1f} MiB < {min_cuda_free_mib:.1f} MiB); "
                "loaded TransformerIntentClassifier explicitly on CPU fallback.",
            )
        return "cuda", None

    def predict(self, text: str, precomputed_pipeline: Optional[Any] = None) -> Any:
        """Predict top intent + top-K candidates with uncalibrated softmax scores and status flags."""
        from src.intent.intent_classifier import IntentResult

        if not isinstance(text, str):
            raise TypeError(f"Expected str input, got {type(text).__name__}")
        nfc = unicodedata.normalize("NFC", text).strip()
        if not nfc:
            raise ValueError("Input text must be non-empty.")

        t0 = time.perf_counter()
        warnings: List[str] = list(self.init_warnings)

        working_text, detected_language, spans, pipe_warns = resolve_downstream_text_context(
            text=text,
            detector=self.detector,
            nlp_pipeline=self.nlp_pipeline,
            precomputed_pipeline=precomputed_pipeline,
        )
        warnings.extend(pipe_warns)

        processed_text = normalize_for_intent_arabert(working_text)
        if not processed_text:
            raise ValueError("Input text became empty after AraBERT intent preprocessing.")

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

        untrunc_len = len(self.tokenizer.encode(processed_text, add_special_tokens=True))
        if untrunc_len > self.max_length:
            warnings.append(
                f"Preprocessed input tokenized to {untrunc_len} tokens and was truncated to max_length={self.max_length}."
            )

        enc = self.tokenizer(
            processed_text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(self.torch_device) for k, v in enc.items()}

        with torch.no_grad():
            logits = self.model(**enc).logits[0]
            probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
        if self.torch_device.type == "cuda":
            torch.cuda.synchronize(self.torch_device)

        ranked_indices = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
        class_scores: Dict[str, float] = {
            self.id2label[idx]: round(float(probs[idx]), 6) for idx in ranked_indices
        }

        top1_idx = ranked_indices[0]
        top1_intent = self.id2label[top1_idx]
        top1_score = float(probs[top1_idx])
        top2_score = float(probs[ranked_indices[1]]) if len(ranked_indices) > 1 else 0.0
        margin = top1_score - top2_score

        top_intents: List[Dict[str, Any]] = []
        for rank_pos, idx in enumerate(ranked_indices[: self.top_k], start=1):
            intent_name = self.id2label[idx]
            spec = INTENT_METADATA[intent_name]
            top_intents.append(
                {
                    "rank": rank_pos,
                    "intent": spec.intent,
                    "intent_id": spec.intent_id,
                    "intent_english": spec.intent_english,
                    "intent_arabic": spec.intent_arabic,
                    "scenario": spec.scenario,
                    "score": round(float(probs[idx]), 6),
                }
            )

        if unsupported_lang:
            prediction_status = PREDICTION_STATUS_UNSUPPORTED
        elif detected_language == "ambiguous":
            prediction_status = PREDICTION_STATUS_AMBIGUOUS
            warnings.append("Input script/language is ambiguous; inspect top intent candidates carefully.")
        elif top1_score < self.confidence_threshold:
            prediction_status = PREDICTION_STATUS_LOW_CONFIDENCE
            warnings.append(
                f"Low top softmax score ({top1_score:.3f} < {self.confidence_threshold:.2f}); request may be outside the 60 MASSIVE intents or underspecified (uncalibrated score)."
            )
        elif margin < self.margin_threshold:
            prediction_status = PREDICTION_STATUS_AMBIGUOUS
            warnings.append(
                f"Small score margin ({margin:.3f} < {self.margin_threshold:.2f}) between top-2 intents '{top1_intent}' and '{self.id2label[ranked_indices[1]]}'; request may be ambiguous or multi-intent."
            )
        else:
            prediction_status = PREDICTION_STATUS_CONFIDENT

        scope_res = assess_intent_scope(
            original_text=text,
            processed_text=processed_text,
            detected_language=detected_language,
            token_spans=spans,
            top_intents=top_intents,
            score_type="softmax_probability",
            model_prediction_status=prediction_status,
            conf_threshold=self.confidence_threshold,
            margin_threshold=self.margin_threshold,
        )

        spec_top = INTENT_METADATA[top1_intent]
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
            score_type="softmax_probability",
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

    def predict_batch(self, texts: Iterable[str]) -> List[Any]:
        """Classify multiple texts sequentially reusing loaded models."""
        return [self.predict(t) for t in texts]
