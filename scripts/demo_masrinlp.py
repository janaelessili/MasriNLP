"""Interactive local CLI demo for the MasriNLP Phase 03 Egyptian NLP pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import MasriNLPPipeline


def _configure_utf8_stdio() -> None:
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def _print_result(result_dict: dict, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(result_dict, indent=2, ensure_ascii=False))
        return

    print("-" * 72)
    print(f"Original Text         : {result_dict['original_text']}")
    print(f"Detected Language     : {result_dict['detected_language']} (scripts: {', '.join(result_dict['detected_scripts'])})")
    print(f"Dialect Assessment    : {result_dict['dialect_assessment']}")
    print("Token Categories      :")
    for span in result_dict["language_spans"]:
        unc_flag = " [UNCERTAIN]" if span["is_uncertain"] else ""
        print(
            f"  - {span['text']!r} [{span['start']}:{span['end']}] -> {span['category']}{unc_flag} "
            f"({'; '.join(span['evidence'])})"
        )
    raw_disp = result_dict["raw_transliteration"] or "(model not invoked)"
    print(f"Raw Transliteration   : {raw_disp}")
    print(f"Code-Switching Output : {result_dict['code_switching_output']}")
    print(f"Normalized Text       : {result_dict['normalized_text']}")
    if result_dict["protected_tokens"]:
        prot = ", ".join(f"{p['text']}({p['category']})" for p in result_dict["protected_tokens"])
        print(f"Protected Tokens      : {prot}")
    print(
        f"Model Used / Latency  : {result_dict['model_used'] or 'none'} | "
        f"{result_dict['processing_time_ms']:.2f} ms | is_simulation={result_dict['is_simulation']}"
    )
    if result_dict["warnings"]:
        print("Warnings              :")
        for w in result_dict["warnings"]:
            print(f"  * {w}")
    print("-" * 72)


def main() -> None:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        description="MasriNLP Local Interactive CLI (Phase 03 Real Pipeline)"
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Execution device for ByT5 transliteration (default: auto).",
    )
    parser.add_argument(
        "--text",
        default=None,
        help="Optional single input string to process non-interactively and exit.",
    )
    parser.add_argument(
        "--no-raw",
        action="store_true",
        help="Skip secondary raw full-text ByT5 comparison on mixed inputs.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON instead of formatted text.",
    )
    args = parser.parse_args()

    print("Initializing MasriNLP pipeline (loading local ByT5 model)...", flush=True)
    pipeline = MasriNLPPipeline.from_config(device=args.device)
    print(
        f"Ready on device={pipeline.transliterator.device} "
        f"(model load: {pipeline.transliterator.load_time_s:.2f}s).",
        flush=True,
    )

    if args.text is not None:
        res = pipeline.process(args.text, include_raw_transliteration=not args.no_raw)
        _print_result(res.to_dict(), as_json=args.json)
        return

    print("Enter Egyptian Arabic / Franco / English / mixed text (type 'exit' or 'quit' to stop):")
    while True:
        try:
            line = input("\nMasriNLP> ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting MasriNLP CLI.")
            break
        cleaned = line.strip()
        if not cleaned:
            continue
        if cleaned.lower() in {"exit", "quit", ":q"}:
            print("Goodbye.")
            break
        try:
            res = pipeline.process(line, include_raw_transliteration=not args.no_raw)
            _print_result(res.to_dict(), as_json=args.json)
        except Exception as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
