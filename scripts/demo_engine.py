"""Interactive local CLI demo for the Unified MasriNLP Phase 06 Engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine import SUPPORTED_ENGINE_TASKS, create_engine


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
    print("=" * 80)
    print(f"Request ID        : {d['request_id']} (schema v{d['schema_version']}, profile={d['pipeline_profile']})")
    print(f"Original Text     : {d['original_text']}")
    print(f"Detected Language : {d['detected_language']}")
    spans_summary = " | ".join(f"{s['text']}[{s['category']}]" for s in d["language_spans"])
    print(f"Language Spans    : {spans_summary}")
    if d["raw_transliteration"]:
        print(f"Raw Translit      : {d['raw_transliteration']}")
    if d["code_switching_output"]:
        print(f"Code-Switched     : {d['code_switching_output']}")
    if d["normalized_text"]:
        print(f"Normalized Text   : {d['normalized_text']}")

    sent = d["sentiment"]
    if sent.get("status") == "completed":
        top_s = sorted(sent["class_scores"].items(), key=lambda x: x[1], reverse=True)
        score_str = ", ".join(f"{k}={v:.4f}" for k, v in top_s)
        print(f"Sentiment         : {sent['sentiment']} [{sent['model_name']}, {sent['score_type']}] -> {score_str}")
    else:
        print(f"Sentiment         : [{sent.get('status')}] {sent.get('reason') or sent.get('error', '')}")

    intent = d["intent"]
    if intent.get("status") == "completed":
        ps = d["prediction_status"]
        print(
            f"Intent            : {intent['intent']} ({intent['intent_english']} | {intent['intent_arabic']}) "
            f"| scenario={d['scenario']}"
        )
        print(
            f"Intent Scope/Stat : model_status={ps['model_prediction_status']} | "
            f"scope_status={ps['scope_status']} | actionable={ps['is_actionable_candidate']}"
        )
        for cand in d["top_intents"]:
            print(
                f"  #{cand['rank']} {cand['intent']:<24s} ({cand['scenario']:<14s}) "
                f"score={cand['score']:.6f} | {cand['intent_arabic']}"
            )
    else:
        print(f"Intent            : [{intent.get('status')}] {intent.get('reason') or intent.get('error', '')}")

    print(
        f"Models / Devices  : models={d['models_used']} | devices={d['devices_used']}"
    )
    print(
        f"Timing (ms)       : total={d['total_processing_time_ms']:.2f} | breakdown={d['timing_breakdown_ms']} "
        f"| is_simulation={d['is_simulation']}"
    )
    if d["fallback_events"]:
        print("Fallback Events   :")
        for fb in d["fallback_events"]:
            print(f"  * {fb}")
    if d["warnings"]:
        print("Warnings          :")
        for w in d["warnings"]:
            print(f"  * {w}")
    print("=" * 80)


def main() -> None:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="MasriNLP Unified Phase 06 Engine CLI")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Execution device for neural models (default: auto).",
    )
    parser.add_argument(
        "--sentiment-backend",
        default="auto",
        choices=["auto", "classical", "transformer"],
        help="Sentiment backend policy (default: auto).",
    )
    parser.add_argument(
        "--intent-backend",
        default="auto",
        choices=["auto", "classical", "transformer"],
        help="Intent backend policy (default: auto).",
    )
    parser.add_argument(
        "--profile",
        default="improved",
        choices=["improved", "legacy"],
        help="Language/code-switching pipeline profile (default: improved).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["full"],
        choices=list(SUPPORTED_ENGINE_TASKS),
        help="Task(s) to execute cleanly without loading unused models (default: full).",
    )
    parser.add_argument(
        "--text",
        default=None,
        help="Single text query to analyze (if omitted, runs interactive REPL).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit raw unified JSON schema output.",
    )
    args = parser.parse_args()

    engine = create_engine(
        pipeline_profile=args.profile,
        sentiment_backend=args.sentiment_backend,
        intent_backend=args.intent_backend,
        device=args.device,
    )

    if args.text is not None:
        res = engine.analyze(args.text, tasks=args.tasks)
        _print_result(res.to_dict(), as_json=args.json)
        return

    print(
        f"MasriNLP Unified Engine CLI (profile={args.profile}, device={args.device}, "
        f"sentiment={args.sentiment_backend}, intent={args.intent_backend}, tasks={args.tasks})"
    )
    print("Type text to analyze or 'quit'/'exit' to stop.")
    while True:
        try:
            line = input("\nMasriNLP> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not line:
            continue
        if line.lower() in {"quit", "exit", "q"}:
            break
        try:
            res = engine.analyze(line, tasks=args.tasks)
            _print_result(res.to_dict(), as_json=args.json)
        except Exception as exc:
            print(f"[ERROR] {exc}")


if __name__ == "__main__":
    main()
