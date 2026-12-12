"""Local inference wrapper for the fine-tuned MasriNLP ByT5-small transliterator."""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "byt5_short_expanded_v1"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "byt5_inference.json"
DEFAULT_PROMPT_PREFIX = "transliterate Franco to Egyptian Arabic: "
DEFAULT_MAX_NEW_TOKENS = 320

REQUIRED_MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def normalize_franco_text(text: str) -> str:
    """Apply the exact NFC + whitespace normalization used during training/eval."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str input, got {type(text).__name__}")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


@dataclass(frozen=True)
class TransliterationResult:
    """Structured output for a single Franco-to-Egyptian-Arabic transliteration."""

    input_text: str
    normalized_input: str
    prediction: str
    reached_eos: bool
    latency_ms: float
    device: str
    input_token_count: int
    generated_token_count: int


class ByT5Transliterator:
    """Reusable local inference engine for the trained MasriNLP ByT5-small model.

    Loads strictly from a local model directory (`local_files_only=True`) and never
    downloads pretrained weights or delegates inference to external APIs.
    """

    def __init__(
        self,
        model_dir: Union[str, Path] = DEFAULT_MODEL_DIR,
        device: str = "auto",
        prompt_prefix: str = DEFAULT_PROMPT_PREFIX,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        num_beams: int = 1,
        use_cache: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.prompt_prefix = prompt_prefix
        self.max_new_tokens = int(max_new_tokens)
        self.num_beams = int(num_beams)
        self.use_cache = bool(use_cache)
        self.dtype = dtype

        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if self.num_beams < 1:
            raise ValueError("num_beams must be >= 1")

        self.validate_model_dir(self.model_dir)
        self.device = self._resolve_device(device)
        self.load_time_s: float = 0.0

        load_start = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            dtype=self.dtype,
        )
        self.model.to(self.device)
        self.model.eval()
        self.load_time_s = time.perf_counter() - load_start

    @classmethod
    def from_config(
        cls,
        config_path: Union[str, Path] = DEFAULT_CONFIG_PATH,
        device: str = "auto",
    ) -> "ByT5Transliterator":
        """Instantiate transliterator from a JSON inference configuration file."""
        cfg_file = Path(config_path)
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        model_path = Path(cfg.get("model_dir", DEFAULT_MODEL_DIR))
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path

        dtype_name = str(cfg.get("torch_dtype", "float32")).lower()
        dtype_map = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
        }
        if dtype_name not in dtype_map:
            raise ValueError(f"Unsupported torch_dtype in config: {dtype_name}")

        return cls(
            model_dir=model_path,
            device=device,
            prompt_prefix=cfg.get("prompt_prefix", DEFAULT_PROMPT_PREFIX),
            max_new_tokens=int(cfg.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)),
            num_beams=int(cfg.get("num_beams", 1)),
            use_cache=bool(cfg.get("use_cache", True)),
            dtype=dtype_map[dtype_name],
        )

    @staticmethod
    def validate_model_dir(model_dir: Path) -> None:
        """Verify that the local trained model directory and required files exist."""
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Trained model directory not found: {model_dir}")
        missing = [name for name in REQUIRED_MODEL_FILES if not (model_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Model directory {model_dir} is missing required files: {missing}"
            )

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        requested = device.strip().lower()
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested == "cuda" or requested.startswith("cuda:"):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
            return torch.device(requested)
        if requested == "cpu":
            return torch.device("cpu")
        raise ValueError(f"Unsupported device specification: {device}")

    def _prepare_prompts(self, texts: Sequence[str]) -> tuple[list[str], list[str]]:
        normalized_inputs: list[str] = []
        prompts: list[str] = []
        for idx, raw in enumerate(texts):
            normed = normalize_franco_text(raw)
            if not normed:
                raise ValueError(f"Input at index {idx} is empty after normalization.")
            normalized_inputs.append(normed)
            prompts.append(self.prompt_prefix + normed)
        return normalized_inputs, prompts

    @torch.inference_mode()
    def transliterate(
        self,
        text: str,
        max_new_tokens: Optional[int] = None,
        num_beams: Optional[int] = None,
    ) -> TransliterationResult:
        """Transliterate a single Franco-Arabic string to Egyptian Arabic."""
        return self.transliterate_batch(
            [text],
            batch_size=1,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
        )[0]

    @torch.inference_mode()
    def transliterate_batch(
        self,
        texts: Iterable[str],
        batch_size: int = 8,
        max_new_tokens: Optional[int] = None,
        num_beams: Optional[int] = None,
    ) -> List[TransliterationResult]:
        """Transliterate an iterable of Franco-Arabic strings in deterministic batches."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        raw_list = list(texts)
        if not raw_list:
            return []

        max_tokens = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        beams = self.num_beams if num_beams is None else int(num_beams)
        if max_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if beams < 1:
            raise ValueError("num_beams must be >= 1")

        normalized_inputs, prompts = self._prepare_prompts(raw_list)
        eos_id = self.tokenizer.eos_token_id
        results: List[TransliterationResult] = []

        for start in range(0, len(prompts), batch_size):
            end = start + batch_size
            batch_raw = raw_list[start:end]
            batch_norm = normalized_inputs[start:end]
            batch_prompts = prompts[start:end]

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()

            encoded = self.tokenizer(
                batch_prompts,
                padding=True,
                truncation=False,
                return_tensors="pt",
            ).to(self.device)

            sequences = self.model.generate(
                **encoded,
                do_sample=False,
                num_beams=beams,
                max_new_tokens=max_tokens,
                use_cache=self.use_cache,
                forced_eos_token_id=None,
            )

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = elapsed_ms / len(batch_prompts)

            decoded = self.tokenizer.batch_decode(
                sequences,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

            input_lengths = encoded["attention_mask"].sum(dim=1).tolist()
            for idx, (raw, normed, pred_raw, seq, in_len) in enumerate(
                zip(batch_raw, batch_norm, decoded, sequences, input_lengths)
            ):
                seq_list = seq.tolist()
                reached_eos = eos_id is not None and eos_id in seq_list[1:]
                # Count non-pad generated tokens excluding initial decoder_start_token_id
                pad_id = self.tokenizer.pad_token_id
                gen_tokens = sum(1 for tok_id in seq_list[1:] if tok_id != pad_id)
                results.append(
                    TransliterationResult(
                        input_text=raw,
                        normalized_input=normed,
                        prediction=normalize_franco_text(pred_raw),
                        reached_eos=bool(reached_eos),
                        latency_ms=per_item_ms,
                        device=str(self.device),
                        input_token_count=int(in_len),
                        generated_token_count=int(gen_tokens),
                    )
                )

        return results
