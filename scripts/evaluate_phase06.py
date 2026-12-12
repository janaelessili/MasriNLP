"""Comprehensive Phase 06 evaluation: Before/After baselines, fresh frozen eval, and performance/concurrency."""

from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import time
import unicodedata
from typing import Any, Dict, List, Tuple

from rapidfuzz.distance import Levenshtein
from sklearn.metrics import accuracy_score, f1_score
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine import MasriEngine, create_engine, get_process_and_system_memory, update_phase06_progress
from src.intent import IntentClassifier
from src.pipeline import MasriNLPPipeline
from src.sentiment import SentimentClassifier
from src.sentiment.preprocessing import CANONICAL_LABELS

RESULTS_DIR = PROJECT_ROOT / "results" / "engine"
CUSTOM_DIR = PROJECT_ROOT / "data" / "custom"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _norm_eval(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def _contains_token_exact(haystack: str, token: str, is_english: bool) -> bool:
    if is_english:
        return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", haystack))
    return token in haystack


def _percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = max(0, min(len(s) - 1, int(p * len(s)) - 1))
    return round(s[idx], 2)


def _lat_stats(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": len(vals),
        "mean": round(statistics.mean(vals), 2),
        "median": round(statistics.median(vals), 2),
        "p95": _percentile(vals, 0.95),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }


def _eval_phase03_profile(
    examples: List[Dict[str, Any]],
    pipe: MasriNLPPipeline,
) -> Dict[str, Any]:
    sent_ok = 0
    route_ok = 0
    tok_total = 0
    tok_ok = 0
    eng_total = 0
    eng_kept = 0
    struct_total = 0
    struct_kept = 0
    refs: List[str] = []
    norms: List[str] = []
    changed_rows: List[Dict[str, Any]] = []
    offset_errors = 0

    for ex in examples:
        res = pipe.process(ex["input_text"], include_raw_transliteration=False)
        for sp in res.language_spans:
            if res.original_text[sp["start"]:sp["end"]] != sp["text"]:
                offset_errors += 1

        if res.detected_language == ex["expected_sentence_language"]:
            sent_ok += 1
        if (res.model_used is not None) == ex["expected_model_invoked"]:
            route_ok += 1

        g_toks = ex["token_labels"]
        p_toks = res.language_spans
        if [t["text"] for t in g_toks] == [t["text"] for t in p_toks]:
            for gt, pt in zip(g_toks, p_toks):
                tok_total += 1
                if gt["category"] == pt["category"]:
                    tok_ok += 1

        for t in ex["protected_english_tokens"]:
            eng_total += 1
            if _contains_token_exact(res.normalized_text, t, is_english=True):
                eng_kept += 1
        for t in ex["protected_structured_tokens"]:
            struct_total += 1
            if _contains_token_exact(res.normalized_text, t, is_english=False):
                struct_kept += 1

        ref = ex.get("reference_normalized_arabic")
        if ref is not None:
            refs.append(_norm_eval(ref))
            norms.append(_norm_eval(res.normalized_text))

        changed_rows.append(
            {
                "id": ex["id"],
                "input_text": ex["input_text"],
                "detected_language": res.detected_language,
                "normalized_text": res.normalized_text,
                "model_used": res.model_used,
            }
        )

    total_chars = sum(len(r) for r in refs)
    total_words = sum(len(r.split()) for r in refs)
    cer = sum(Levenshtein.distance(r, p) for r, p in zip(refs, norms)) / max(total_chars, 1)
    wer = sum(Levenshtein.distance(r.split(), p.split()) for r, p in zip(refs, norms)) / max(total_words, 1)
    em = sum(r == p for r, p in zip(refs, norms)) / max(len(refs), 1)

    return {
        "metrics": {
            "num_examples": len(examples),
            "token_detection_accuracy": round(tok_ok / max(tok_total, 1), 6),
            "aligned_tokens_evaluated": tok_total,
            "sentence_language_accuracy": round(sent_ok / max(len(examples), 1), 6),
            "model_routing_accuracy": round(route_ok / max(len(examples), 1), 6),
            "english_preservation_rate": round(eng_kept / max(eng_total, 1), 6),
            "english_kept": eng_kept,
            "english_total": eng_total,
            "structured_preservation_rate": round(struct_kept / max(struct_total, 1), 6),
            "enhanced_cer": round(cer, 6),
            "enhanced_wer": round(wer, 6),
            "enhanced_exact_match": round(em, 6),
            "offset_invariance_errors": offset_errors,
        },
        "rows": changed_rows,
    }


def _eval_phase04a_profile(
    examples: List[Dict[str, Any]],
    pipe: MasriNLPPipeline,
    sent_clf: SentimentClassifier,
) -> Dict[str, Any]:
    y_true: List[str] = []
    y_pred: List[str] = []
    by_mode: Dict[str, List[bool]] = collections.defaultdict(list)
    pair_map: Dict[str, Dict[str, Tuple[str, str]]] = collections.defaultdict(dict)
    rows: List[Dict[str, Any]] = []

    for ex in examples:
        det = pipe.detector.detect(ex["text"])
        p_res = pipe.process(ex["text"], include_raw_transliteration=False, precomputed_detection=det)
        s_res = sent_clf.predict(ex["text"], precomputed_pipeline=p_res)
        ok = s_res.sentiment == ex["expected_sentiment"]
        y_true.append(ex["expected_sentiment"])
        y_pred.append(s_res.sentiment)
        by_mode[ex["input_mode"]].append(ok)
        if ex.get("pair_id"):
            pair_map[ex["pair_id"]][ex["input_mode"]] = (s_res.sentiment, ex["expected_sentiment"])
        rows.append(
            {
                "id": ex["id"],
                "input_text": ex["text"],
                "processed_text": s_res.processed_text,
                "expected": ex["expected_sentiment"],
                "predicted": s_res.sentiment,
            }
        )

    agree = 0
    both_ok = 0
    both_bad = 0
    num_pairs = 0
    for pid, modes in pair_map.items():
        if "arabic" in modes and "franco" in modes:
            num_pairs += 1
            ap, ag = modes["arabic"]
            fp, fg = modes["franco"]
            if ap == fp:
                agree += 1
            if ap == ag and fp == fg:
                both_ok += 1
            elif ap != ag and fp != fg:
                both_bad += 1

    return {
        "metrics": {
            "num_examples": len(examples),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
            "macro_f1": round(float(f1_score(y_true, y_pred, labels=CANONICAL_LABELS, average="macro", zero_division=0)), 6),
            "accuracy_by_mode": {k: round(sum(v) / len(v), 6) for k, v in sorted(by_mode.items())},
            "parallel_pairs": num_pairs,
            "arabic_franco_agreement_rate": round(agree / max(num_pairs, 1), 6),
            "both_correct": both_ok,
            "both_wrong": both_bad,
        },
        "rows": rows,
    }


def _eval_phase05_profile(
    items: List[Dict[str, Any]],
    pipe: MasriNLPPipeline,
    intent_clf: IntentClassifier,
) -> Dict[str, Any]:
    in_true: List[str] = []
    in_pred: List[str] = []
    in_top3: List[bool] = []
    in_scope_rejected = 0
    by_mode: Dict[str, List[bool]] = collections.defaultdict(list)
    pair_map: Dict[str, Dict[str, Tuple[str, str]]] = collections.defaultdict(dict)

    special_total = 0
    special_legacy_flagged = 0
    special_scope_flagged = 0
    special_by_scope: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: {"total": 0, "legacy_flagged": 0, "scope_flagged": 0, "scope_exact": 0})
    rows: List[Dict[str, Any]] = []

    expected_scope_for_special = {
        "negated_non_action": "non_actionable_candidate",
        "non_actionable": "non_actionable_candidate",
        "out_of_scope": "possible_out_of_scope",
        "multi_intent": "possible_multi_intent",
        "ambiguous": "ambiguous",
    }

    for it in items:
        det = pipe.detector.detect(it["text"])
        p_res = pipe.process(it["text"], include_raw_transliteration=False, precomputed_detection=det)
        i_res = intent_clf.predict(it["text"], precomputed_pipeline=p_res)

        if it["scope"] == "in_scope":
            in_true.append(it["official_intent"])
            in_pred.append(i_res.intent)
            ok = i_res.intent == it["official_intent"]
            in_top3.append(it["official_intent"] in [c["intent"] for c in i_res.top_intents])
            by_mode[it["input_mode"]].append(ok)
            if not i_res.is_actionable_candidate:
                in_scope_rejected += 1
            if it.get("pair_id"):
                pair_map[it["pair_id"]][it["input_mode"]] = (i_res.intent, it["official_intent"])
        else:
            special_total += 1
            legacy_flagged = i_res.prediction_status != "confident"
            scope_flagged = (not i_res.is_actionable_candidate) or (i_res.scope_status != "in_scope_candidate")
            if legacy_flagged:
                special_legacy_flagged += 1
            if scope_flagged:
                special_scope_flagged += 1
            sb = special_by_scope[it["scope"]]
            sb["total"] += 1
            if legacy_flagged:
                sb["legacy_flagged"] += 1
            if scope_flagged:
                sb["scope_flagged"] += 1
            exp_s = expected_scope_for_special.get(it["scope"])
            if exp_s and i_res.scope_status == exp_s:
                sb["scope_exact"] += 1

        rows.append(
            {
                "id": it["id"],
                "scope": it["scope"],
                "input_mode": it["input_mode"],
                "text": it["text"],
                "processed_text": i_res.processed_text,
                "pred_intent": i_res.intent,
                "model_status": i_res.prediction_status,
                "scope_status": i_res.scope_status,
                "is_actionable_candidate": i_res.is_actionable_candidate,
            }
        )

    agree = 0
    both_ok = 0
    num_pairs = 0
    for pid, modes in pair_map.items():
        if "arabic" in modes and "franco" in modes:
            num_pairs += 1
            ap, ag = modes["arabic"]
            fp, fg = modes["franco"]
            if ap == fp:
                agree += 1
            if ap == ag and fp == fg:
                both_ok += 1

    return {
        "metrics": {
            "in_scope_count": len(in_true),
            "in_scope_accuracy": round(float(accuracy_score(in_true, in_pred)), 6),
            "in_scope_macro_f1": round(float(f1_score(in_true, in_pred, average="macro", zero_division=0)), 6),
            "in_scope_top3_accuracy": round(sum(in_top3) / max(len(in_top3), 1), 6),
            "in_scope_false_rejection_count": in_scope_rejected,
            "in_scope_false_rejection_rate": round(in_scope_rejected / max(len(in_true), 1), 6),
            "accuracy_by_mode": {k: round(sum(v) / len(v), 6) for k, v in sorted(by_mode.items())},
            "parallel_pairs": num_pairs,
            "arabic_franco_agreement_rate": round(agree / max(num_pairs, 1), 6),
            "both_correct_pairs": both_ok,
            "special_count": special_total,
            "special_legacy_confidence_flagged_count": special_legacy_flagged,
            "special_legacy_confidence_flagged_rate": round(special_legacy_flagged / max(special_total, 1), 6),
            "special_legacy_false_acceptance_rate": round((special_total - special_legacy_flagged) / max(special_total, 1), 6),
            "special_scope_flagged_count": special_scope_flagged,
            "special_scope_flagged_rate": round(special_scope_flagged / max(special_total, 1), 6),
            "special_scope_false_acceptance_rate": round((special_total - special_scope_flagged) / max(special_total, 1), 6),
            "special_breakdown": dict(special_by_scope),
        },
        "rows": rows,
    }


def run_before_after_existing_benchmarks() -> Dict[str, Any]:
    """Compare legacy (v1) vs improved (v2) pipelines across untouched Phase 03, 04A, and 05 benchmarks."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    p03 = json.loads((CUSTOM_DIR / "phase03_dev_benchmark.json").read_text(encoding="utf-8"))
    p04 = json.loads((CUSTOM_DIR / "phase04a_sentiment_dev_benchmark.json").read_text(encoding="utf-8"))
    p05 = json.loads((CUSTOM_DIR / "phase05_intent_dev_benchmark.json").read_text(encoding="utf-8"))

    # Verify frozen hashes before evaluation
    m04 = json.loads((CUSTOM_DIR / "phase04a_sentiment_dev_benchmark.manifest.json").read_text(encoding="utf-8"))
    m05 = json.loads((CUSTOM_DIR / "phase05_intent_dev_benchmark.manifest.json").read_text(encoding="utf-8"))
    assert _sha256(CUSTOM_DIR / "phase04a_sentiment_dev_benchmark.json") == m04["sha256"]
    assert _sha256(CUSTOM_DIR / "phase05_intent_dev_benchmark.json") == m05["sha256"]

    pipe_legacy = MasriNLPPipeline.from_profile("legacy", device=device, lazy_load_model=False)
    pipe_improved = MasriNLPPipeline.from_profile("improved", device=device, lazy_load_model=True)
    pipe_improved._transliterator = pipe_legacy._transliterator

    sent_clf = SentimentClassifier(backend="transformer", device=device, pipeline=pipe_legacy)
    intent_clf = IntentClassifier(backend="transformer", device=device, pipeline=pipe_legacy)

    p03_leg = _eval_phase03_profile(p03["examples"], pipe_legacy)
    p03_imp = _eval_phase03_profile(p03["examples"], pipe_improved)
    p03_diffs = [
        {"id": a["id"], "input": a["input_text"], "legacy": a, "improved": b}
        for a, b in zip(p03_leg["rows"], p03_imp["rows"])
        if a["normalized_text"] != b["normalized_text"] or a["detected_language"] != b["detected_language"]
    ]

    p04_leg = _eval_phase04a_profile(p04["examples"], pipe_legacy, sent_clf)
    p04_imp = _eval_phase04a_profile(p04["examples"], pipe_improved, sent_clf)
    p04_diffs = [
        {"id": a["id"], "input": a["input_text"], "expected": a["expected"], "legacy_pred": a["predicted"], "improved_pred": b["predicted"], "legacy_proc": a["processed_text"], "improved_proc": b["processed_text"]}
        for a, b in zip(p04_leg["rows"], p04_imp["rows"])
        if a["predicted"] != b["predicted"] or a["processed_text"] != b["processed_text"]
    ]

    p05_leg = _eval_phase05_profile(p05["items"], pipe_legacy, intent_clf)
    p05_imp = _eval_phase05_profile(p05["items"], pipe_improved, intent_clf)
    p05_diffs = [
        {"id": a["id"], "scope": a["scope"], "text": a["text"], "legacy_intent": a["pred_intent"], "improved_intent": b["pred_intent"], "legacy_proc": a["processed_text"], "improved_proc": b["processed_text"], "scope_status": b["scope_status"]}
        for a, b in zip(p05_leg["rows"], p05_imp["rows"])
        if a["pred_intent"] != b["pred_intent"] or a["processed_text"] != b["processed_text"]
    ]

    del pipe_legacy, pipe_improved, sent_clf, intent_clf
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out = {
        "device": device,
        "phase03_92": {
            "legacy": p03_leg["metrics"],
            "improved": p03_imp["metrics"],
            "num_changed_outputs": len(p03_diffs),
            "sample_diffs": p03_diffs,
        },
        "phase04a_96": {
            "benchmark_sha256": m04["sha256"],
            "legacy": p04_leg["metrics"],
            "improved": p04_imp["metrics"],
            "num_changed_outputs": len(p04_diffs),
            "diffs": p04_diffs,
        },
        "phase05_136": {
            "benchmark_sha256": m05["sha256"],
            "legacy": p05_leg["metrics"],
            "improved": p05_imp["metrics"],
            "num_changed_outputs": len(p05_diffs),
            "diffs": p05_diffs,
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "before_after_existing_benchmarks.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def _score_fresh_eval(examples: List[Dict[str, Any]], outputs: List[Dict[str, Any]]) -> Dict[str, Any]:
    lang_ok = 0
    route_ok = 0
    eng_total = 0
    eng_kept = 0
    struct_total = 0
    struct_kept = 0
    offset_errs = 0

    sent_true: List[str] = []
    sent_pred: List[str] = []
    sent_pair: Dict[str, Dict[str, Tuple[str, str]]] = collections.defaultdict(dict)

    in_true: List[str] = []
    in_pred: List[str] = []
    in_top3: List[bool] = []
    in_fe_total = 0
    in_fe_ok = 0
    in_false_reject = 0
    int_pair: Dict[str, Dict[str, Tuple[str, str]]] = collections.defaultdict(dict)

    special_total = 0
    special_accepted = 0
    scope_exact = 0
    failures: List[Dict[str, Any]] = []

    for ex, res in zip(examples, outputs):
        if res["detected_language"] == ex["expected_language"]:
            lang_ok += 1
        elif ex["expected_language"] != "arabic" or res["detected_language"] != "arabic":
            pass
        actual_invoked = res["models_used"]["transliteration"] is not None
        if actual_invoked == ex["expected_model_invoked"]:
            route_ok += 1
        else:
            failures.append({"id": ex["id"], "type": "routing_error", "text": ex["text"], "expected": ex["expected_model_invoked"], "got": res["models_used"]["transliteration"]})

        for sp in res["language_spans"]:
            if res["original_text"][sp["start"]:sp["end"]] != sp["text"]:
                offset_errs += 1

        check_text = res["normalized_text"] or res["original_text"]
        for tok in ex["protected_english"]:
            eng_total += 1
            if _contains_token_exact(check_text, tok, is_english=True):
                eng_kept += 1
            else:
                failures.append({"id": ex["id"], "type": "english_lost", "token": tok, "text": ex["text"], "normalized_text": res["normalized_text"]})
        for tok in ex["protected_structured"]:
            struct_total += 1
            if _contains_token_exact(check_text, tok, is_english=False):
                struct_kept += 1
            else:
                failures.append({"id": ex["id"], "type": "structured_lost", "token": tok, "text": ex["text"], "normalized_text": res["normalized_text"]})

        if ex["expected_sentiment"] is not None:
            spred = res["sentiment"]["sentiment"]
            sent_true.append(ex["expected_sentiment"])
            sent_pred.append(spred)
            if spred != ex["expected_sentiment"]:
                failures.append({"id": ex["id"], "type": "sentiment_error", "text": ex["text"], "processed": res["sentiment"]["processed_text"], "expected": ex["expected_sentiment"], "got": spred})
            if ex.get("pair_id"):
                side = "arabic" if ex["id"].endswith("_ar") else "franco"
                sent_pair[ex["pair_id"]][side] = (spred, ex["expected_sentiment"])

        ps = res["prediction_status"]
        if ex["scope"] == "in_scope" and ex["official_intent"] is not None:
            ipred = res["intent"]["intent"]
            in_true.append(ex["official_intent"])
            in_pred.append(ipred)
            in_top3.append(ex["official_intent"] in [c["intent"] for c in res["top_intents"]])
            if ex["stratum"] == "franco_english":
                in_fe_total += 1
                if ipred == ex["official_intent"]:
                    in_fe_ok += 1
            if not ps["is_actionable_candidate"]:
                in_false_reject += 1
            if ipred != ex["official_intent"]:
                failures.append({"id": ex["id"], "type": "intent_error", "stratum": ex["stratum"], "text": ex["text"], "processed": res["intent"]["processed_text"], "expected": ex["official_intent"], "got": ipred, "top3": [c["intent"] for c in res["top_intents"]]})
            if ex.get("pair_id"):
                side = "arabic" if ex["id"].endswith("_ar") else "franco"
                int_pair[ex["pair_id"]][side] = (ipred, ex["official_intent"])
        elif ex["scope"] in {"negated_non_action", "non_actionable", "out_of_scope", "multi_intent", "ambiguous"}:
            special_total += 1
            flagged = (not ps["is_actionable_candidate"]) or (ps["scope_status"] != "in_scope_candidate")
            if not flagged:
                special_accepted += 1
                failures.append({"id": ex["id"], "type": "special_false_acceptance", "scope": ex["scope"], "text": ex["text"], "scope_status": ps["scope_status"], "pred_intent": res["intent"]["intent"]})
            if ps["scope_status"] == ex["expected_scope_status"]:
                scope_exact += 1

    sent_pair_agree = sum(1 for v in sent_pair.values() if "arabic" in v and "franco" in v and v["arabic"][0] == v["franco"][0])
    sent_pair_both_ok = sum(1 for v in sent_pair.values() if "arabic" in v and "franco" in v and v["arabic"][0] == v["arabic"][1] and v["franco"][0] == v["franco"][1])
    int_pair_agree = sum(1 for v in int_pair.values() if "arabic" in v and "franco" in v and v["arabic"][0] == v["franco"][0])
    int_pair_both_ok = sum(1 for v in int_pair.values() if "arabic" in v and "franco" in v and v["arabic"][0] == v["arabic"][1] and v["franco"][0] == v["franco"][1])

    return {
        "num_examples": len(examples),
        "sentence_language_accuracy": round(lang_ok / max(len(examples), 1), 6),
        "model_routing_accuracy": round(route_ok / max(len(examples), 1), 6),
        "english_preservation_rate": round(eng_kept / max(eng_total, 1), 6),
        "english_kept": eng_kept,
        "english_total": eng_total,
        "structured_preservation_rate": round(struct_kept / max(struct_total, 1), 6),
        "offset_invariance_errors": offset_errs,
        "sentiment_accuracy": round(float(accuracy_score(sent_true, sent_pred)), 6),
        "sentiment_macro_f1": round(float(f1_score(sent_true, sent_pred, labels=CANONICAL_LABELS, average="macro", zero_division=0)), 6),
        "intent_in_scope_count": len(in_true),
        "intent_in_scope_accuracy": round(float(accuracy_score(in_true, in_pred)), 6),
        "intent_in_scope_macro_f1": round(float(f1_score(in_true, in_pred, average="macro", zero_division=0)), 6),
        "intent_top3_accuracy": round(sum(in_top3) / max(len(in_top3), 1), 6),
        "franco_english_intent_count": in_fe_total,
        "franco_english_intent_accuracy": round(in_fe_ok / max(in_fe_total, 1), 6),
        "in_scope_false_rejection_rate": round(in_false_reject / max(len(in_true), 1), 6),
        "special_scope_count": special_total,
        "special_false_acceptance_rate": round(special_accepted / max(special_total, 1), 6),
        "special_scope_exact_match_rate": round(scope_exact / max(special_total, 1), 6),
        "parallel_sentiment_agreement": f"{sent_pair_agree}/{len(sent_pair)}",
        "parallel_sentiment_both_correct": f"{sent_pair_both_ok}/{len(sent_pair)}",
        "parallel_intent_agreement": f"{int_pair_agree}/{len(int_pair)}",
        "parallel_intent_both_correct": f"{int_pair_both_ok}/{len(int_pair)}",
        "failures": failures,
    }


def run_fresh_eval() -> Dict[str, Any]:
    """Run frozen 64-example disjoint Phase 06 benchmark on Legacy CUDA, Improved CUDA, and Improved CPU."""
    manifest = json.loads((CUSTOM_DIR / "phase06_eval_benchmark.manifest.json").read_text(encoding="utf-8"))
    bench_path = CUSTOM_DIR / "phase06_eval_benchmark.json"
    actual_sha = _sha256(bench_path)
    if actual_sha != manifest["sha256"]:
        raise RuntimeError(f"Fresh benchmark hash mismatch: {actual_sha} != {manifest['sha256']}")

    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    examples = bench["examples"]

    # Improved CUDA & Legacy CUDA via two engine instances (or one engine switching pipeline_profile cleanly!)
    eng_cuda = create_engine(pipeline_profile="improved", device="cuda")
    # Warmup improved + legacy
    _ = eng_cuda.analyze(examples[0]["text"], pipeline_profile="improved")
    _ = eng_cuda.analyze(examples[0]["text"], pipeline_profile="legacy")

    cuda_imp_out = [eng_cuda.analyze(ex["text"], pipeline_profile="improved").to_dict() for ex in examples]
    cuda_leg_out = [eng_cuda.analyze(ex["text"], pipeline_profile="legacy").to_dict() for ex in examples]
    eng_cuda.unload()
    del eng_cuda
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Improved CPU (for strict CPU vs CUDA agreement verification)
    eng_cpu = create_engine(pipeline_profile="improved", device="cpu")
    _ = eng_cpu.analyze(examples[0]["text"], pipeline_profile="improved")
    cpu_imp_out = [eng_cpu.analyze(ex["text"], pipeline_profile="improved").to_dict() for ex in examples]
    eng_cpu.unload()
    del eng_cpu
    gc.collect()

    cpu_cuda_text_agree = sum(a["normalized_text"] == b["normalized_text"] for a, b in zip(cuda_imp_out, cpu_imp_out))
    cpu_cuda_sent_agree = sum(a["sentiment"]["sentiment"] == b["sentiment"]["sentiment"] for a, b in zip(cuda_imp_out, cpu_imp_out))
    cpu_cuda_intent_agree = sum(a["intent"]["intent"] == b["intent"]["intent"] for a, b in zip(cuda_imp_out, cpu_imp_out))

    out = {
        "benchmark_sha256": actual_sha,
        "num_examples": len(examples),
        "legacy_cuda": _score_fresh_eval(examples, cuda_leg_out),
        "improved_cuda": _score_fresh_eval(examples, cuda_imp_out),
        "cpu_vs_cuda_improved_agreement": {
            "count": len(examples),
            "normalized_text_agreement": round(cpu_cuda_text_agree / len(examples), 6),
            "sentiment_agreement": round(cpu_cuda_sent_agree / len(examples), 6),
            "intent_agreement": round(cpu_cuda_intent_agree / len(examples), 6),
        },
        "improved_records": [
            {
                "id": ex["id"],
                "stratum": ex["stratum"],
                "text": ex["text"],
                "normalized_text": out_d["normalized_text"],
                "sentiment": out_d["sentiment"]["sentiment"],
                "intent": out_d["intent"]["intent"],
                "scope_status": out_d["prediction_status"]["scope_status"],
                "is_actionable": out_d["prediction_status"]["is_actionable_candidate"],
                "models_used": out_d["models_used"],
            }
            for ex, out_d in zip(examples, cuda_imp_out)
        ],
    }
    (RESULTS_DIR / "phase06_fresh_eval_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def run_performance_and_concurrency() -> Dict[str, Any]:
    """Measure naive separate workflow vs Unified Engine: invocations, cold/warm, CPU/CUDA, RAM/VRAM, concurrency."""
    probes_12 = [
        "المطعم ده أكله حلو أوي والخدمة ممتازة",
        "صحيني الساعة سبعة الصبح بكرة",
        "التوصيل اتأخر ساعتين والأكل بارد",
        "الجو بكرة هيكون عامل إيه في القاهرة؟",
        "el alarm lel meeting bokra el sa3a 8",
        "etfa el lights fel bedroom law sama7t",
        "eb3at el report 3al email delwa2ty",
        "el coffee shop da gamed bas el prices ghalya",
        "ana msh fahma 7aga",
        "sa7eeny badry bokra",
        "We scheduled the meeting for Friday tonight.",
        "What is the weather forecast on Saturday?",
    ]

    # 1. Naive Separate Workflow vs Unified Engine ByT5 Invocation Count (CUDA)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n_pipe = MasriNLPPipeline.from_profile("improved", device=device, lazy_load_model=False)
    n_sent = SentimentClassifier(backend="transformer", device=device, pipeline=MasriNLPPipeline.from_profile("improved", device=device, lazy_load_model=True))
    n_sent._transformer_delegate.nlp_pipeline._transliterator = n_pipe._transliterator
    n_int = IntentClassifier(backend="transformer", device=device, pipeline=MasriNLPPipeline.from_profile("improved", device=device, lazy_load_model=True))
    n_int._transformer_delegate.nlp_pipeline._transliterator = n_pipe._transliterator

    # Warmup naive
    _ = n_pipe.process(probes_12[4], include_raw_transliteration=False)
    n_pipe.byt5_invocation_count = 0
    n_sent._transformer_delegate.nlp_pipeline.byt5_invocation_count = 0
    n_int._transformer_delegate.nlp_pipeline.byt5_invocation_count = 0

    t_n0 = time.perf_counter()
    for p in probes_12:
        _ = n_pipe.process(p, include_raw_transliteration=False)
        _ = n_sent.predict(p)
        _ = n_int.predict(p)
    naive_total_ms = (time.perf_counter() - t_n0) * 1000.0
    naive_byt5_calls = (
        n_pipe.byt5_invocation_count
        + n_sent._transformer_delegate.nlp_pipeline.byt5_invocation_count
        + n_int._transformer_delegate.nlp_pipeline.byt5_invocation_count
    )
    del n_pipe, n_sent, n_int
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

    # 2. Fresh Unified Engine CUDA Cold-Start -> Arabic Zero-ByT5 Check -> 20 Warm Requests -> Memory
    ram_before = get_process_and_system_memory()
    eng_cuda = create_engine(pipeline_profile="improved", device=device)

    # Pure Arabic cold request FIRST -> verify ByT5 remains UNLOADED!
    t_ar_cold = time.perf_counter()
    ar_cold_res = eng_cuda.analyze(probes_12[0])
    ar_cold_ms = round((time.perf_counter() - t_ar_cold) * 1000.0, 2)
    byt5_loaded_after_arabic = eng_cuda.registry.loaded_components()["byt5_loaded"]

    # First Franco cold request (triggers lazy ByT5 load)
    t_fr_cold = time.perf_counter()
    fr_cold_res = eng_cuda.analyze(probes_12[4])
    fr_cold_ms = round((time.perf_counter() - t_fr_cold) * 1000.0, 2)

    # Run identical 12-item comparison AFTER warmup for fair Unified vs Naive invocation count
    pipe_shared = eng_cuda.registry.get_pipeline("improved")
    pipe_shared.byt5_invocation_count = 0
    t_u0 = time.perf_counter()
    for p in probes_12:
        _ = eng_cuda.analyze(p)
    unified_12_ms = (time.perf_counter() - t_u0) * 1000.0
    unified_byt5_calls = pipe_shared.byt5_invocation_count

    # 24 Warm sequential requests (12 probes x 2 passes)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)
    cuda_all_lats: List[float] = []
    cuda_ar_lats: List[float] = []
    cuda_fr_lats: List[float] = []
    for p in probes_12 * 2:
        r = eng_cuda.analyze(p)
        cuda_all_lats.append(r.total_processing_time_ms)
        if r.models_used["transliteration"] is not None:
            cuda_fr_lats.append(r.total_processing_time_ms)
        else:
            cuda_ar_lats.append(r.total_processing_time_ms)

    cuda_vram = {}
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(0)
        cuda_vram = {
            "total_vram_mib": round(total_b / (1024**2), 2),
            "free_after_all3_mib": round(free_b / (1024**2), 2),
            "allocated_mib": round(torch.cuda.memory_allocated(0) / (1024**2), 2),
            "reserved_mib": round(torch.cuda.memory_reserved(0) / (1024**2), 2),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024**2), 2),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / (1024**2), 2),
        }
    cuda_ram_after = get_process_and_system_memory()

    # 3. Concurrent Requests Benchmark (8 worker threads firing 16 requests against semaphore limit 4)
    conc_inputs = (probes_12 + probes_12[:4])
    t_c0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        conc_results = list(pool.map(lambda s: eng_cuda.analyze(s), conc_inputs))
    conc_wall_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)
    conc_status = eng_cuda.get_status()
    conc_req_lats = [r.total_processing_time_ms for r in conc_results]
    conc_unique_ids = len({r.request_id for r in conc_results})

    eng_cuda.unload()
    del eng_cuda
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. CPU Engine Cold + Warm Latency Benchmark
    eng_cpu = create_engine(pipeline_profile="improved", device="cpu")
    t_cc = time.perf_counter()
    _ = eng_cpu.analyze(probes_12[4])
    cpu_cold_ms = round((time.perf_counter() - t_cc) * 1000.0, 2)

    cpu_all_lats: List[float] = []
    cpu_ar_lats: List[float] = []
    cpu_fr_lats: List[float] = []
    for p in probes_12:
        r = eng_cpu.analyze(p)
        cpu_all_lats.append(r.total_processing_time_ms)
        if r.models_used["transliteration"] is not None:
            cpu_fr_lats.append(r.total_processing_time_ms)
        else:
            cpu_ar_lats.append(r.total_processing_time_ms)
    cpu_ram = get_process_and_system_memory()
    eng_cpu.unload()
    del eng_cpu
    gc.collect()

    out = {
        "naive_vs_unified_12_probes": {
            "num_requests": len(probes_12),
            "naive_byt5_invocations": naive_byt5_calls,
            "unified_byt5_invocations": unified_byt5_calls,
            "byt5_call_reduction_pct": round((1.0 - unified_byt5_calls / max(naive_byt5_calls, 1)) * 100.0, 2),
            "naive_total_ms": round(naive_total_ms, 2),
            "unified_total_ms": round(unified_12_ms, 2),
            "speedup_factor": round(naive_total_ms / max(unified_12_ms, 0.01), 2),
        },
        "cuda_engine": {
            "byt5_loaded_after_arabic_only_cold_request": byt5_loaded_after_arabic,
            "arabic_only_cold_ms": ar_cold_ms,
            "franco_cold_ms": fr_cold_ms,
            "warm_overall_ms": _lat_stats(cuda_all_lats),
            "warm_arabic_english_no_byt5_ms": _lat_stats(cuda_ar_lats),
            "warm_franco_with_byt5_ms": _lat_stats(cuda_fr_lats),
            "vram_mib": cuda_vram,
            "ram_before_mib": ram_before,
            "ram_after_all3_mib": cuda_ram_after,
        },
        "concurrency_test": {
            "worker_threads": 8,
            "num_requests": len(conc_results),
            "unique_request_ids": conc_unique_ids,
            "all_non_simulated": all(not r.is_simulation for r in conc_results),
            "wall_time_ms": conc_wall_ms,
            "latency_ms": _lat_stats(conc_req_lats),
            "peak_active_requests": conc_status["resources"]["peak_active_requests"],
            "max_concurrent_limit": conc_status["resources"]["max_concurrent_requests"],
            "registry_load_counts": conc_status["loaded_components"]["load_counts"],
        },
        "cpu_engine": {
            "cold_first_franco_ms": cpu_cold_ms,
            "warm_overall_ms": _lat_stats(cpu_all_lats),
            "warm_arabic_english_no_byt5_ms": _lat_stats(cpu_ar_lats),
            "warm_franco_with_byt5_ms": _lat_stats(cpu_fr_lats),
            "ram_mib": cpu_ram,
        },
    }
    (RESULTS_DIR / "performance_and_concurrency_benchmark.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def main() -> None:
    print("[1/3] Running Before/After Comparison on Phase 03 (92), Phase 04A (96), Phase 05 (136)...")
    ba = run_before_after_existing_benchmarks()
    print(f"  Phase 03 TokAcc: {ba['phase03_92']['legacy']['token_detection_accuracy']} -> {ba['phase03_92']['improved']['token_detection_accuracy']}")
    print(f"  Phase 05 FE Acc: {ba['phase05_136']['legacy']['accuracy_by_mode'].get('franco_english')} -> {ba['phase05_136']['improved']['accuracy_by_mode'].get('franco_english')}")
    print(f"  Phase 05 Special False-Accept: {ba['phase05_136']['legacy']['special_legacy_false_acceptance_rate']} -> {ba['phase05_136']['improved']['special_scope_false_acceptance_rate']}")

    print("[2/3] Running Frozen Fresh 64-example Disjoint Phase 06 Benchmark (CUDA Legacy/Improved + CPU)...")
    fe = run_fresh_eval()
    print(f"  Fresh English Pres: {fe['legacy_cuda']['english_preservation_rate']} -> {fe['improved_cuda']['english_preservation_rate']}")
    print(f"  Fresh FE Intent Acc: {fe['legacy_cuda']['franco_english_intent_accuracy']} -> {fe['improved_cuda']['franco_english_intent_accuracy']}")
    print(f"  CPU vs CUDA Improved Agreement: {fe['cpu_vs_cuda_improved_agreement']}")

    print("[3/3] Running Performance, ByT5 Invocations, VRAM/RAM & Concurrency Benchmark...")
    perf = run_performance_and_concurrency()
    print(f"  ByT5 Calls (12 probes): naive={perf['naive_vs_unified_12_probes']['naive_byt5_invocations']} vs unified={perf['naive_vs_unified_12_probes']['unified_byt5_invocations']}")
    print(f"  CUDA Warm Mean (All / Ar / Fr): {perf['cuda_engine']['warm_overall_ms']['mean']} / {perf['cuda_engine']['warm_arabic_english_no_byt5_ms']['mean']} / {perf['cuda_engine']['warm_franco_with_byt5_ms']['mean']} ms")
    print(f"  Concurrency: {perf['concurrency_test']['num_requests']} reqs / 8 threads -> peak_active={perf['concurrency_test']['peak_active_requests']} <= {perf['concurrency_test']['max_concurrent_limit']}")

    update_phase06_progress(
        current_stage="evaluation_and_benchmarking_complete",
        files_created_or_modified=[
            "configs/language_detection_v2.json",
            "configs/code_switching_v2.json",
            "configs/normalization_v2.json",
            "configs/pipeline_v2.json",
            "configs/engine.json",
            "src/language_detection/detector.py",
            "src/normalization/normalizer.py",
            "src/pipeline/processor.py",
            "src/sentiment/sentiment_classifier.py",
            "src/sentiment/transformer_classifier.py",
            "src/intent/scope_evaluator.py",
            "src/intent/taxonomy.py",
            "src/intent/intent_classifier.py",
            "src/intent/transformer_classifier.py",
            "src/engine/__init__.py",
            "src/engine/schemas.py",
            "src/engine/resource_manager.py",
            "src/engine/model_registry.py",
            "src/engine/engine.py",
            "src/engine/progress.py",
            "scripts/demo_engine.py",
            "scripts/freeze_phase06_eval.py",
            "scripts/evaluate_phase06.py",
            "data/custom/phase06_eval_benchmark.json",
            "results/engine/before_after_existing_benchmarks.json",
            "results/engine/phase06_fresh_eval_results.json",
            "results/engine/performance_and_concurrency_benchmark.json",
        ],
        completed_verification_steps=[
            "Baseline SHA-256 snapshot & prerequisite audit passed (0 training-inference delta)",
            "MasriEngine CLI smoke test passed on CUDA",
            "Frozen 64-example disjoint Phase 06 evaluation set",
            "Before/After comparison on Phase 03, 04A, 05 + Fresh 64-item eval + CPU/CUDA parity",
            "Naive vs Unified ByT5 invocation, latency, RAM/VRAM & concurrency benchmark completed",
        ],
        pending_tasks=[
            "Add comprehensive Phase 06 unit & integration tests (tests/test_phase06_engine.py)",
            "Run complete regression + Phase 06 test suite & verify baseline SHA-256 integrity",
            "Write Phase 06 documentation & update README / DEVELOPMENT_ROADMAP",
        ],
        evaluation_results={
            "phase03_tok_acc": f"{ba['phase03_92']['legacy']['token_detection_accuracy']} -> {ba['phase03_92']['improved']['token_detection_accuracy']}",
            "phase05_franco_english_acc": f"{ba['phase05_136']['legacy']['accuracy_by_mode'].get('franco_english')} -> {ba['phase05_136']['improved']['accuracy_by_mode'].get('franco_english')}",
            "phase05_special_false_accept": f"{ba['phase05_136']['legacy']['special_legacy_false_acceptance_rate']} -> {ba['phase05_136']['improved']['special_scope_false_acceptance_rate']}",
            "fresh_fe_intent_acc": f"{fe['legacy_cuda']['franco_english_intent_accuracy']} -> {fe['improved_cuda']['franco_english_intent_accuracy']}",
            "byt5_calls_naive_vs_unified": f"{perf['naive_vs_unified_12_probes']['naive_byt5_invocations']} vs {perf['naive_vs_unified_12_probes']['unified_byt5_invocations']}",
        },
        recovery_instructions=". .\\scripts\\activate_env.ps1; $env:PYTHONUTF8='1'; .\\.venv\\Scripts\\pytest.exe -v tests",
    )


if __name__ == "__main__":
    main()
