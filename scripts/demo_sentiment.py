"""Interactive local CLI demo for MasriNLP sentiment classification (Classical & AraBERTv02-Twitter)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sentiment import create_sentiment_classifier


def _configure_utf8_stdio() -> None:
    for name in ("stdin", "stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def _print_result(d: dict, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(d, indent=2, ensure_ascii=False))
        return
    print("-" * 72)
    print(f"Original Text   : {d['original_text']}")
    print(f"Processed Text  : {d['processed_text']}")
    print(f"Sentiment       : {d['sentiment']}")
    print(f"Model / Scores  : {d['model_name']} ({d['score_type']})")
    for lbl, val in d["class_scores"].items():
        print(f"  - {lbl:<10s}: {val:.6f}")
    print(f"Latency         : {d['processing_time_ms']:.2f} ms | is_simulation={d['is_simulation']}")
    if d["warnings"]:
        print("Warnings        :")
        for w in d["warnings"]:
            print(f"  * {w}")
    print("-" * 72)


def main() -> None:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="MasriNLP Sentiment Analysis Local CLI (Phase 04A & 04B)")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "classical", "transformer"],
        help="Sentiment backend selection ('auto' uses documented policy; 'classical' and 'transformer' force a specific model).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Execution device for Transformer sentiment and lazy ByT5 Franco transliteration (default: auto).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum sequence length for Transformer tokenization (default: 128).",
    )
    parser.add_argument(
        "--text",
        default=None,
        help="Optional single input string to classify and exit.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output JSON response.",
    )
    args = parser.parse_args()

    print(f"Loading MasriNLP sentiment classifier (backend={args.backend}, device={args.device})...", flush=True)
    clf = create_sentiment_classifier(
        backend=args.backend,
        device=args.device,
        max_length=args.max_length,
    )
    print(
        f"Ready: active_backend={clf.active_backend} | model={clf.model_name} | "
        f"score_type={clf.score_type} | policy={clf.selection_reason}",
        flush=True,
    )

    if args.text is not None:
        res = clf.predict(args.text)
        _print_result(res.to_dict(), as_json=args.json)
        return

    print("Enter Arabic, Franco, or mixed text for sentiment classification (type 'exit' or 'quit'):")
    while True:
        try:
            line = input("\nSentiment> ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Sentiment CLI.")
            break
        if not line.strip():
            continue
        if line.strip().lower() in {"exit", "quit", ":q"}:
            print("Goodbye.")
            break
        try:
            res = clf.predict(line)
            _print_result(res.to_dict(), as_json=args.json)
        except Exception as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
