"""Span-based code-switching handler preserving English and structured tokens."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.language_detection.detector import TokenCategory, TokenSpan

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "code_switching.json"


@dataclass(frozen=True)
class RoutedSegment:
    """Intermediate segment planned for either Franco transliteration or direct preservation."""

    segment_type: str  # "franco" | "proclitic" | "protected"
    source_text: str
    orig_start: int
    orig_end: int
    category: str
    transliterate: bool
    protected: bool


@dataclass(frozen=True)
class CodeSwitchingResult:
    """Output of span-based code-switching assembly."""

    original_text: str
    code_switching_output: str
    model_invoked: bool
    protected_tokens: Tuple[Dict[str, Any], ...]
    output_protected_ranges: Tuple[Tuple[int, int], ...]
    routed_segments: Tuple[Dict[str, Any], ...]
    warnings: Tuple[str, ...]


def _split_long_franco_text(text: str, max_chars: int) -> List[str]:
    """Split an overly long Franco span at whitespace boundaries to avoid ByT5 truncation."""
    if len(text) <= max_chars:
        return [text]
    words = text.split(" ")
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    for word in words:
        added = len(word) + (1 if current else 0)
        if current and current_len + added > max_chars:
            chunks.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += added
    if current:
        chunks.append(" ".join(current))
    return chunks


class CodeSwitchingHandler:
    """Routes Franco spans to ByT5 while preserving English, Arabic, and structured tokens."""

    def __init__(self, config_path: Path | str = DEFAULT_CONFIG_PATH) -> None:
        self.config_path = Path(config_path)
        cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.proclitic_map: Dict[str, str] = {
            k.lower(): v for k, v in cfg.get("franco_proclitic_before_english", {}).items()
        }
        self.max_franco_chunk_chars: int = int(cfg.get("max_franco_chunk_chars", 180))
        self.protected_categories: frozenset[str] = frozenset(
            cfg.get(
                "protected_categories",
                [
                    "ARABIC_SCRIPT",
                    "ENGLISH",
                    "URL",
                    "EMAIL",
                    "MENTION",
                    "HASHTAG",
                    "NUMBER",
                    "EMOJI",
                    "PUNCTUATION",
                    "AMBIGUOUS",
                    "UNKNOWN",
                ],
            )
        )

    def plan_segments(
        self,
        text: str,
        token_spans: Sequence[TokenSpan],
    ) -> List[RoutedSegment]:
        """Group token spans into transliterated Franco segments, proclitics, and protected spans."""
        segments: List[RoutedSegment] = []
        n = len(token_spans)
        idx = 0

        while idx < n:
            span = token_spans[idx]

            # Handle hyphenated Franco proclitic + English stem (e.g., "el-app")
            if (
                span.category == TokenCategory.MIXED_TOKEN
                and "franco_proclitic_with_english_stem" in span.evidence
                and "-" in span.text
            ):
                prefix, stem = span.text.split("-", 1)
                ar_prefix = self.proclitic_map.get(prefix.lower())
                if ar_prefix:
                    dash_pos = span.start + len(prefix)
                    segments.append(
                        RoutedSegment(
                            segment_type="proclitic",
                            source_text=ar_prefix,
                            orig_start=span.start,
                            orig_end=dash_pos,
                            category="FRANCO_PROCLITIC",
                            transliterate=False,
                            protected=False,
                        )
                    )
                    segments.append(
                        RoutedSegment(
                            segment_type="protected",
                            source_text=stem,
                            orig_start=dash_pos + 1,
                            orig_end=span.end,
                            category=TokenCategory.ENGLISH.value,
                            transliterate=False,
                            protected=True,
                        )
                    )
                    idx += 1
                    continue

            # Standalone Franco proclitic immediately preceding an English token (e.g., "el app")
            if (
                span.category == TokenCategory.FRANCO
                and span.text.lower() in self.proclitic_map
                and idx + 1 < n
                and token_spans[idx + 1].category == TokenCategory.ENGLISH
            ):
                segments.append(
                    RoutedSegment(
                        segment_type="proclitic",
                        source_text=self.proclitic_map[span.text.lower()],
                        orig_start=span.start,
                        orig_end=span.end,
                        category="FRANCO_PROCLITIC",
                        transliterate=False,
                        protected=False,
                    )
                )
                idx += 1
                continue

            # Contiguous Franco span (peeling off trailing proclitic if followed by English)
            if span.category == TokenCategory.FRANCO:
                start_idx = idx
                end_idx = idx
                while end_idx + 1 < n and token_spans[end_idx + 1].category == TokenCategory.FRANCO:
                    # Stop before a Franco proclitic that directly precedes an English token
                    next_tok = token_spans[end_idx + 1]
                    if (
                        next_tok.text.lower() in self.proclitic_map
                        and end_idx + 2 < n
                        and token_spans[end_idx + 2].category == TokenCategory.ENGLISH
                    ):
                        break
                    end_idx += 1

                orig_start = token_spans[start_idx].start
                orig_end = token_spans[end_idx].end
                raw_slice = text[orig_start:orig_end]
                segments.append(
                    RoutedSegment(
                        segment_type="franco",
                        source_text=raw_slice,
                        orig_start=orig_start,
                        orig_end=orig_end,
                        category=TokenCategory.FRANCO.value,
                        transliterate=True,
                        protected=False,
                    )
                )
                idx = end_idx + 1
                continue

            # Everything else is protected verbatim (Arabic, English, URLs, emails, numbers, etc.)
            segments.append(
                RoutedSegment(
                    segment_type="protected",
                    source_text=span.text,
                    orig_start=span.start,
                    orig_end=span.end,
                    category=span.category.value,
                    transliterate=False,
                    protected=True,
                )
            )
            idx += 1

        return segments

    def process(
        self,
        text: str,
        token_spans: Sequence[TokenSpan],
        transliterate_fn: Callable[[List[str]], Sequence[Any]],
        franco_input_normalizer: Optional[Callable[[str], str]] = None,
    ) -> CodeSwitchingResult:
        """Process planned segments, transliterate Franco spans, and reconstruct text in order."""
        segments = self.plan_segments(text, token_spans)
        warnings: List[str] = []

        # Collect Franco chunks across all transliteratable segments
        chunk_texts: List[str] = []
        seg_chunk_slices: Dict[int, Tuple[int, int]] = {}

        for seg_idx, seg in enumerate(segments):
            if not seg.transliterate:
                continue
            cleaned_franco = (
                franco_input_normalizer(seg.source_text)
                if franco_input_normalizer is not None
                else seg.source_text
            )
            chunks = _split_long_franco_text(cleaned_franco, self.max_franco_chunk_chars)
            if len(chunks) > 1:
                warnings.append(
                    f"Long Franco span ({len(cleaned_franco)} chars) split into {len(chunks)} chunks."
                )
            start_c = len(chunk_texts)
            chunk_texts.extend(chunks)
            seg_chunk_slices[seg_idx] = (start_c, len(chunk_texts))

        transliteration_outputs: List[Any] = []
        model_invoked = len(chunk_texts) > 0
        if model_invoked:
            transliteration_outputs = list(transliterate_fn(chunk_texts))
            if len(transliteration_outputs) != len(chunk_texts):
                raise RuntimeError(
                    f"Expected {len(chunk_texts)} transliteration outputs, got {len(transliteration_outputs)}"
                )

        # Reconstruct output preserving original inter-token spacing and recording protected ranges
        out_parts: List[str] = []
        out_len = 0
        output_protected_ranges: List[Tuple[int, int]] = []
        protected_tokens_meta: List[Dict[str, Any]] = []
        routed_meta: List[Dict[str, Any]] = []

        prev_orig_end: Optional[int] = None
        prev_was_proclitic = False

        for seg_idx, seg in enumerate(segments):
            if prev_orig_end is not None:
                gap = text[prev_orig_end : seg.orig_start]
                if prev_was_proclitic:
                    # Proclitic 'الـ' before English word uses a single space ("الـ app")
                    out_parts.append(" ")
                    out_len += 1
                elif gap and re.search(r"\s", gap):
                    out_parts.append(" ")
                    out_len += 1

            if seg.segment_type == "franco":
                c_start, c_end = seg_chunk_slices[seg_idx]
                chunk_preds: List[str] = []
                for item in transliteration_outputs[c_start:c_end]:
                    pred = item.prediction if hasattr(item, "prediction") else str(item)
                    reached_eos = getattr(item, "reached_eos", True)
                    if not reached_eos:
                        warnings.append(
                            f"ByT5 generation did not emit EOS for Franco segment: '{seg.source_text[:40]}'"
                        )
                    chunk_preds.append(pred)
                seg_out = " ".join(p for p in chunk_preds if p).strip()
            else:
                seg_out = seg.source_text

            seg_out_start = out_len
            out_parts.append(seg_out)
            out_len += len(seg_out)
            seg_out_end = out_len

            if seg.protected and seg.category not in {
                TokenCategory.ARABIC_SCRIPT.value,
                TokenCategory.PUNCTUATION.value,
            }:
                output_protected_ranges.append((seg_out_start, seg_out_end))

            if seg.protected and seg.category not in {
                TokenCategory.PUNCTUATION.value,
                TokenCategory.ARABIC_SCRIPT.value,
            }:
                protected_tokens_meta.append(
                    {
                        "text": seg.source_text,
                        "start": seg.orig_start,
                        "end": seg.orig_end,
                        "category": seg.category,
                    }
                )

            routed_meta.append(
                {
                    "segment_type": seg.segment_type,
                    "category": seg.category,
                    "source_text": seg.source_text,
                    "output_text": seg_out,
                    "orig_span": [seg.orig_start, seg.orig_end],
                }
            )

            prev_orig_end = seg.orig_end
            prev_was_proclitic = seg.segment_type == "proclitic"

        return CodeSwitchingResult(
            original_text=text,
            code_switching_output="".join(out_parts),
            model_invoked=model_invoked,
            protected_tokens=tuple(protected_tokens_meta),
            output_protected_ranges=tuple(output_protected_ranges),
            routed_segments=tuple(routed_meta),
            warnings=tuple(dict.fromkeys(warnings)),
        )
