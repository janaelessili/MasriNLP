"""Interactive local CLI demo for MasriNLP intent classification (Classical & AraBERT MASSIVE 60-intent)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.intent import create_intent_classifier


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
    print("-" * 76)
    print(f"Original Text     : {d['original_text']}")
    print(f"Processed Text    : {d['processed_text']}")
    print(f"Predicted Intent  : {d['intent']}  [{d['intent_english']} | {d['intent_arabic']}]")
    print(f"Scenario          : {d['scenario']} | Status: {d['prediction_status']}")
    print(f"Model / Scores    : {d['model_name']} ({d['score_type']})")
    print("Top Candidates    :")
    for cand in d["top_intents"]:
        print(
            f"  #{cand['rank']} {cand['intent']:<24s} ({cand['scenario']:<14s}) "
            f"score={cand['score']:.6f} | {cand['intent_arabic']}"
        )
    print(f"Latency           : {d['processing_time_ms']:.2f} ms | is_simulation={d['is_simulation']}")
    if d["warnings"]:
        print("Warnings          :")
        for w in d["warnings"]:
            print(f"  * {w}")
    print("-" * 76)


def main() -> None:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="MasriNLP Intent Classification Local CLI (Phase 05)")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "classical", "transformer"],
        help="Intent backend selection ('auto' picks best model by validation Macro F1).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Execution device for Transformer intent & lazy ByT5 Franco transliteration.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=96,
        help="Maximum subword sequence length (default: 96).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top candidate intents to display (default: 3).",
    )
    parser.add_argument(
        "--text",
        default=None,
        help="Optional single utterance to classify and exit.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON response.",
    )
    args = parser.parse_args()

    print(f"Loading MasriNLP intent classifier (backend={args.backend}, device={args.device})...", flush=True)
    clf = create_intent_classifier(
        backend=args.backend,
        device=args.device,
        max_length=args.max_length,
        top_k=args.top_k,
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

    print("Enter Arabic, Franco, or mixed-language utterance for intent classification (type 'exit' or 'quit'):")
    while True:
        try:
            line = input("\nIntent> ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if line.strip().lower() in {"exit", "quit", "q"}:
            print("Exiting.")
            break
        if not line.strip():
            continue
        try:
            res = clf.predict(line)
            _print_result(res.to_dict(), as_json=args.json)
        except Exception as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
