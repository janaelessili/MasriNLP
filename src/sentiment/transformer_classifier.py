"""Local inference wrapper for fine-tuned AraBERTv02-Twitter 4-class sentiment classification."""

from __future__ import annotations

import json
from pathlib import Path
import time
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.language_detection import LanguageDetector, TokenCategory
from src.pipeline import MasriNLPPipeline, resolve_downstream_text_context
from src.sentiment.arabert_preprocessing import ID2LABEL, normalize_for_arabert_twitter
from src.sentiment.preprocessing import CANONICAL_LABELS
from src.sentiment.sentiment_classifier import SentimentResult, assess_sentiment_uncertainty

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRANSFORMER_MODEL_DIR = PROJECT_ROOT / "models" / "sentiment" / "arabert_twitter"
TRUSTED_SENTIMENT_DIRS = (
    PROJECT_ROOT / "models" / "sentiment",
    PROJECT_ROOT / "checkpoints" / "sentiment",
)
REQUIRED_TRANSFORMER_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer_config.json",
    "vocab.txt",
)
MIN_ARABERT_EVAL_VRAM_MIB = 700.0


class TransformerSentimentClassifier:
    """Loads fine-tuned AraBERTv02-Twitter safetensors weights for local sentiment inference."""

    def __init__(
        self,
        model_dir: Union[str, Path] = DEFAULT_TRANSFORMER_MODEL_DIR,
        device: str = "auto",
        max_length: int = 128,
        pipeline: Optional[MasriNLPPipeline] = None,
        allow_untrusted_model_dir: bool = False,
        min_cuda_free_mib: float = MIN_ARABERT_EVAL_VRAM_MIB,
    ) -> None:
        self.model_dir = Path(model_dir).resolve()
        if not allow_untrusted_model_dir:
            if not any(self._is_within(self.model_dir, root.resolve()) for root in TRUSTED_SENTIMENT_DIRS):
                raise ValueError(
                    f"Refusing to load Transformer model outside trusted directories {TRUSTED_SENTIMENT_DIRS}: {self.model_dir}"
                )

        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Transformer model directory not found: {self.model_dir}")
        missing = [f for f in REQUIRED_TRANSFORMER_FILES if not (self.model_dir / f).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Transformer model directory {self.model_dir} is missing required files: {missing}"
            )

        self.max_length = int(max_length)
        if self.max_length < 8 or self.max_length > 512:
            raise ValueError(f"max_length must be between 8 and 512, got {self.max_length}")

        self.init_warnings: List[str] = []
        self.device_str, fallback_msg = self._resolve_device(device, float(min_cuda_free_mib))
        if fallback_msg:
            self.init_warnings.append(fallback_msg)
        self.torch_device = torch.device(self.device_str)

        self.label_mapping: Dict[str, Any] = {}
        lm_file = self.model_dir / "label_mapping.json"
        if lm_file.is_file():
            self.label_mapping = json.loads(lm_file.read_text(encoding="utf-8"))

        self.provenance: Dict[str, Any] = {}
        prov_file = self.model_dir / "provenance.json"
        if prov_file.is_file():
            self.provenance = json.loads(prov_file.read_text(encoding="utf-8"))

        self.model_name: str = str(
            self.provenance.get("selected_experiment")
            or f"arabert_twitter ({self.model_dir.name})"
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

        # Build canonical index ordering from config.id2label if present
        cfg_id2label = getattr(self.model.config, "id2label", None) or {}
        if cfg_id2label:
            self.id2label: Dict[int, str] = {int(k): str(v) for k, v in cfg_id2label.items()}
        else:
            self.id2label = dict(ID2LABEL)

        # Lazy ByT5 loading guarantees zero ByT5 invocation on Arabic-only or English-only inputs
        self.pipeline_device_requested = device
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
            return "cpu", "CUDA unavailable; loaded TransformerSentimentClassifier explicitly on CPU."

        free_b, _ = torch.cuda.mem_get_info(0)
        free_mib = free_b / (1024**2)
        if free_mib < min_cuda_free_mib:
            if device == "cuda":
                raise RuntimeError(
                    f"Insufficient free CUDA VRAM ({free_mib:.1f} MiB < {min_cuda_free_mib:.1f} MiB required) for AraBERT."
                )
            return (
                "cpu",
                f"Low free CUDA VRAM ({free_mib:.1f} MiB < {min_cuda_free_mib:.1f} MiB); "
                "loaded TransformerSentimentClassifier explicitly on CPU fallback.",
            )
        return "cuda", None

    @staticmethod
    def _has_transliteratable_franco(text: str, detector: LanguageDetector) -> Tuple[bool, Any]:
        detection = detector.detect(text)
        has_franco = any(s.category == TokenCategory.FRANCO for s in detection.token_spans)
        return has_franco, detection

    def predict(self, text: str, precomputed_pipeline: Optional[Any] = None) -> SentimentResult:
        """Predict 4-class sentiment with uncalibrated softmax scores and explicit warnings."""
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

        processed_text = normalize_for_arabert_twitter(working_text)
        if not processed_text:
            raise ValueError("Input text became empty after AraBERT sentiment preprocessing.")

        if detected_language == "english":
            warnings.append(
                "Input appears to be English-only; AraBERTv02-Twitter is trained on Arabic ASTD and English-only sentiment performance is not validated."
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

        untruncated_len = len(self.tokenizer.encode(processed_text, add_special_tokens=True))
        if untruncated_len > self.max_length:
            warnings.append(
                f"Preprocessed input tokenized to {untruncated_len} tokens and was truncated to max_length={self.max_length}."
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

        scores_by_label: Dict[str, float] = {}
        for idx, val in enumerate(probs):
            lbl = self.id2label[idx]
            scores_by_label[lbl] = round(float(val), 6)

        # Preserve canonical label order when building ordered dictionary
        ordered_scores = {lbl: scores_by_label[lbl] for lbl in CANONICAL_LABELS if lbl in scores_by_label}
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        sentiment = self.id2label[best_idx]

        pred_status, top1_sc, margin_sc, entropy_sc, unc_reason = assess_sentiment_uncertainty(
            ordered_scores, "softmax_probability"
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
            class_scores=ordered_scores,
            score_type="softmax_probability",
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
        """Classify multiple texts sequentially reusing loaded AraBERT and lazy ByT5."""
        return [self.predict(t) for t in texts]
