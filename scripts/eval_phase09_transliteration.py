"""Stage 3A: Final independent Franco transliteration evaluation on locked data/splits/test.csv (n=1,800)."""

from __future__ import annotations

from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import MasriNLPPipeline
from src.transliteration.byt5_inferencer import ByT5Transliterator

OUT_DIR = PROJECT_ROOT / "results" / "final_evaluation"
TEST_CSV = PROJECT_ROOT / "data" / "splits" / "test.csv"
RULE_CFG = PROJECT_ROOT / "models" / "rule_based" / "config.json"
LSTM_CFG = PROJECT_ROOT / "models" / "seq2seq_lstm" / "config.json"
LSTM_PT = PROJECT_ROOT / "models" / "seq2seq_lstm" / "best.pt"
PILOT_DIR = PROJECT_ROOT / "models" / "byt5_short_pilot_v1"
EXPANDED_DIR = PROJECT_ROOT / "models" / "byt5_short_expanded_v1"
PIPELINE_V2_CFG = PROJECT_ROOT / "configs" / "pipeline_v2.json"

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIAL = ("<pad>", "<bos>", "<eos>", "<unk>")
RULE_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]*)*")


def norm_eval(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text))).strip()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1 - p) / n) + (z * z / (4 * n * n)))
    return round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def compute_opcodes_breakdown(refs_n: List[str], preds_n: List[str]) -> Dict[str, Any]:
    c_ins = c_del = c_sub = c_eq = c_ref_tot = c_pred_tot = 0
    w_ins = w_del = w_sub = w_eq = w_ref_tot = w_pred_tot = 0
    per_row_char_ed: List[int] = []
    per_row_char_len: List[int] = []
    per_row_word_ed: List[int] = []
    per_row_word_len: List[int] = []
    per_row_em: List[int] = []

    for r, p in zip(refs_n, preds_n):
        c_ref_tot += len(r)
        c_pred_tot += len(p)
        row_ced = 0
        for op in Levenshtein.opcodes(r, p):
            tag = op.tag
            rl = op.src_end - op.src_start
            pl = op.dest_end - op.dest_start
            if tag == "equal":
                c_eq += rl
            elif tag == "replace":
                c_sub += rl
                row_ced += rl
            elif tag == "insert":
                c_ins += pl
                row_ced += pl
            elif tag == "delete":
                c_del += rl
                row_ced += rl
        per_row_char_ed.append(row_ced)
        per_row_char_len.append(len(r))

        rw = r.split()
        pw = p.split()
        w_ref_tot += len(rw)
        w_pred_tot += len(pw)
        row_wed = 0
        for op in Levenshtein.opcodes(rw, pw):
            tag = op.tag
            rl = op.src_end - op.src_start
            pl = op.dest_end - op.dest_start
            if tag == "equal":
                w_eq += rl
            elif tag == "replace":
                w_sub += rl
                row_wed += rl
            elif tag == "insert":
                w_ins += pl
                row_wed += pl
            elif tag == "delete":
                w_del += rl
                row_wed += rl
        per_row_word_ed.append(row_wed)
        per_row_word_len.append(len(rw))
        per_row_em.append(int(r == p))

    # Sanity verify edit distance sum against RapidFuzz distance on first 50 items
    for r, p, ed in zip(refs_n[:50], preds_n[:50], per_row_char_ed[:50]):
        assert ed == Levenshtein.distance(r, p)

    total_ced = c_ins + c_del + c_sub
    total_wed = w_ins + w_del + w_sub
    n = len(refs_n)
    em_cnt = sum(per_row_em)
    pred_lens_c = [len(p) for p in preds_n]
    pred_lens_w = [len(p.split()) for p in preds_n]

    # Bootstrap 95% CIs (1,000 paired resamples, seed=42)
    rng = np.random.default_rng(42)
    ced_arr = np.array(per_row_char_ed, dtype=np.float64)
    clen_arr = np.array(per_row_char_len, dtype=np.float64)
    wed_arr = np.array(per_row_word_ed, dtype=np.float64)
    wlen_arr = np.array(per_row_word_len, dtype=np.float64)
    em_arr = np.array(per_row_em, dtype=np.float64)

    boot_cer = np.empty(1000, dtype=np.float64)
    boot_wer = np.empty(1000, dtype=np.float64)
    boot_em = np.empty(1000, dtype=np.float64)
    for b in range(1000):
        idx = rng.integers(0, n, size=n)
        boot_cer[b] = ced_arr[idx].sum() / max(clen_arr[idx].sum(), 1.0)
        boot_wer[b] = wed_arr[idx].sum() / max(wlen_arr[idx].sum(), 1.0)
        boot_em[b] = em_arr[idx].mean()

    return {
        "samples": n,
        "cer": round(total_ced / max(c_ref_tot, 1), 6),
        "cer_95_bootstrap_ci": [round(float(np.percentile(boot_cer, 2.5)), 6), round(float(np.percentile(boot_cer, 97.5)), 6)],
        "wer": round(total_wed / max(w_ref_tot, 1), 6),
        "wer_95_bootstrap_ci": [round(float(np.percentile(boot_wer, 2.5)), 6), round(float(np.percentile(boot_wer, 97.5)), 6)],
        "exact_match": round(em_cnt / max(n, 1), 6),
        "exact_match_count": em_cnt,
        "exact_match_95_wilson_ci": list(wilson_ci(em_cnt, n)),
        "char_edits": {
            "total_edits": total_ced,
            "ref_chars": c_ref_tot,
            "pred_chars": c_pred_tot,
            "insertions": c_ins,
            "deletions": c_del,
            "substitutions": c_sub,
            "matches": c_eq,
            "length_ratio_pred_to_ref": round(c_pred_tot / max(c_ref_tot, 1), 4),
        },
        "word_edits": {
            "total_edits": total_wed,
            "ref_words": w_ref_tot,
            "pred_words": w_pred_tot,
            "insertions": w_ins,
            "deletions": w_del,
            "substitutions": w_sub,
            "matches": w_eq,
            "length_ratio_pred_to_ref": round(w_pred_tot / max(w_ref_tot, 1), 4),
        },
        "output_length_stats": {
            "pred_chars_mean": round(statistics.mean(pred_lens_c), 2),
            "pred_chars_median": round(statistics.median(pred_lens_c), 2),
            "pred_chars_p95": round(float(np.percentile(pred_lens_c, 95)), 2),
            "pred_chars_max": max(pred_lens_c),
            "pred_words_mean": round(statistics.mean(pred_lens_w), 2),
            "pred_words_median": round(statistics.median(pred_lens_w), 2),
            "pred_words_max": max(pred_lens_w),
        },
        "_row_arrays": {
            "ced": ced_arr,
            "clen": clen_arr,
            "wed": wed_arr,
            "wlen": wlen_arr,
            "em": em_arr,
        },
    }


def paired_delta_ci(res_a: Dict[str, Any], res_b: Dict[str, Any], seed: int = 42) -> Dict[str, Any]:
    """Compute paired bootstrap 95% CIs for (model A - model B)."""
    ra = res_a["_row_arrays"]
    rb = res_b["_row_arrays"]
    n = len(ra["ced"])
    rng = np.random.default_rng(seed)
    d_cer = np.empty(1000, dtype=np.float64)
    d_wer = np.empty(1000, dtype=np.float64)
    d_em = np.empty(1000, dtype=np.float64)
    for b in range(1000):
        idx = rng.integers(0, n, size=n)
        cl = max(ra["clen"][idx].sum(), 1.0)
        wl = max(ra["wlen"][idx].sum(), 1.0)
        d_cer[b] = (ra["ced"][idx].sum() - rb["ced"][idx].sum()) / cl
        d_wer[b] = (ra["wed"][idx].sum() - rb["wed"][idx].sum()) / wl
        d_em[b] = ra["em"][idx].mean() - rb["em"][idx].mean()
    return {
        "cer_delta": round(res_a["cer"] - res_b["cer"], 6),
        "cer_delta_95_ci": [round(float(np.percentile(d_cer, 2.5)), 6), round(float(np.percentile(d_cer, 97.5)), 6)],
        "wer_delta": round(res_a["wer"] - res_b["wer"], 6),
        "wer_delta_95_ci": [round(float(np.percentile(d_wer, 2.5)), 6), round(float(np.percentile(d_wer, 97.5)), 6)],
        "exact_match_delta": round(res_a["exact_match"] - res_b["exact_match"], 6),
        "exact_match_delta_95_ci": [round(float(np.percentile(d_em, 2.5)), 6), round(float(np.percentile(d_em, 97.5)), 6)],
    }


def run_rule_based(inputs: List[str]) -> Tuple[List[str], float]:
    cfg = json.loads(RULE_CFG.read_text(encoding="utf-8"))
    mapping = cfg["mapping"]
    dictionary = cfg["dictionary"]
    patterns = sorted(mapping, key=len, reverse=True)

    def _rule_word(word: str) -> str:
        if word.isdigit():
            return word
        w = word.lower()
        if w in dictionary:
            return dictionary[w]
        out: List[str] = []
        i = 0
        while i < len(w):
            p = next((pat for pat in patterns if w.startswith(pat, i)), None)
            if p is None:
                out.append(w[i])
                i += 1
            else:
                out.append(mapping[p])
                i += len(p)
        return "".join(out)

    t0 = time.perf_counter()
    preds = [norm_eval(RULE_TOKEN_RE.sub(lambda m: _rule_word(m.group()), norm_eval(txt))) for txt in inputs]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return preds, elapsed_ms


class Seq2Seq(nn.Module):
    """Exact reproduction of Colab Notebook 03 BiLSTM + Dot-Product Attention architecture."""

    def __init__(self, n_src: int, n_tgt: int, embed: int, hidden: int, dropout: float) -> None:
        super().__init__()
        dim = 2 * hidden
        self.src_embed = nn.Embedding(n_src, embed, padding_idx=PAD)
        self.tgt_embed = nn.Embedding(n_tgt, embed, padding_idx=PAD)
        self.encoder = nn.LSTM(embed, hidden, batch_first=True, bidirectional=True)
        self.decoder = nn.LSTM(embed, dim, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.output = nn.Linear(2 * dim, n_tgt)
        self.scale = dim**-0.5

    def encode(self, x: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        packed = pack_padded_sequence(self.drop(self.src_embed(x)), lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, (h, c) = self.encoder(packed)
        enc, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=x.size(1))
        state = (torch.cat([h[0], h[1]], dim=-1).unsqueeze(0), torch.cat([c[0], c[1]], dim=-1).unsqueeze(0))
        return enc, state, x.ne(PAD)

    def attend(self, dec: torch.Tensor, enc: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.bmm(dec, enc.transpose(1, 2)) * self.scale
        scores = scores.masked_fill(~mask[:, None, :], torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights, enc)
        return self.output(self.drop(torch.cat([dec, context], dim=-1)))

    @torch.no_grad()
    def generate(self, x: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        enc, state, mask = self.encode(x, lengths)
        batch = x.size(0)
        token = torch.full((batch, 1), BOS, device=x.device, dtype=torch.long)
        done = torch.zeros(batch, dtype=torch.bool, device=x.device)
        generated: List[torch.Tensor] = []
        limit = int(2 * lengths.max().item() + 32)
        for _ in range(limit):
            dec, state = self.decoder(self.tgt_embed(token), state)
            logits = self.attend(dec, enc, mask)[:, 0, :]
            logits[:, PAD] = -torch.inf
            logits[:, BOS] = -torch.inf
            next_token = logits.argmax(dim=-1)
            next_token = torch.where(done, torch.full_like(next_token, EOS), next_token)
            generated.append(next_token)
            done = done | next_token.eq(EOS)
            token = next_token[:, None]
            if bool(done.all()):
                break
        return torch.stack(generated, dim=1), done


def run_seq2seq_lstm(inputs: List[str], batch_size: int = 32) -> Tuple[List[str], List[bool], float]:
    cfg = json.loads(LSTM_CFG.read_text(encoding="utf-8"))
    src_vocab = cfg["src_vocab"]
    tgt_vocab = cfg["tgt_vocab"]
    src_stoi = {ch: i for i, ch in enumerate(src_vocab)}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Seq2Seq(len(src_vocab), len(tgt_vocab), int(cfg["embed"]), int(cfg["hidden"]), float(cfg["dropout"])).to(dev)
    ckpt = torch.load(LSTM_PT, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    model.eval()

    def _encode(txt: str) -> torch.Tensor:
        return torch.tensor([BOS] + [src_stoi.get(ch, UNK) for ch in norm_eval(txt)] + [EOS], dtype=torch.long)

    def _decode(ids: List[int]) -> str:
        out: List[str] = []
        for idx in ids:
            if idx == EOS:
                break
            if idx == UNK:
                out.append("")
            elif idx >= len(SPECIAL):
                out.append(tgt_vocab[idx])
        return norm_eval("".join(out))

    encoded = [_encode(t) for t in inputs]
    preds: List[str] = []
    eos_flags: List[bool] = []
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(0, len(encoded), batch_size):
        chunk = encoded[i : i + batch_size]
        lens = torch.tensor([len(x) for x in chunk], dtype=torch.long)
        xs = pad_sequence(chunk, batch_first=True, padding_value=PAD).to(dev)
        ids, done = model.generate(xs, lens)
        for row, ok in zip(ids.cpu().tolist(), done.cpu().tolist()):
            preds.append(_decode(row))
            eos_flags.append(bool(ok))
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds, eos_flags, elapsed_ms


def run_byt5_model(model_dir: Path, inputs: List[str], batch_size: int = 12, label: str = "byt5") -> Tuple[List[str], List[bool], float, Optional[float]]:
    cache_path = OUT_DIR / f"_cache_{label}.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached.get("preds", [])) == len(inputs):
            print(f"  [cache hit] {label} ({len(inputs)} rows)", flush=True)
            return cached["preds"], cached["eos_flags"], cached["elapsed_ms"], cached["single_lat_ms"]

    tr = ByT5Transliterator(
        model_dir=model_dir,
        device="cuda" if torch.cuda.is_available() else "cpu",
        prompt_prefix="transliterate Franco to Egyptian Arabic: ",
        max_new_tokens=320,
        num_beams=1,
        use_cache=True,
        dtype=torch.float32,
    )

    # Measure real single-item CUDA latency cleanly on first 50 rows after warmup
    _ = tr.transliterate(inputs[0])
    t_s0 = time.perf_counter()
    _ = [tr.transliterate(txt) for txt in inputs[:50]]
    single_lat_ms = round(((time.perf_counter() - t_s0) * 1000.0) / 50.0, 2)

    preds: List[str] = []
    eos_flags: List[bool] = []
    t0 = time.perf_counter()
    for start in range(0, len(inputs), batch_size):
        outs = tr.transliterate_batch(inputs[start : start + batch_size], batch_size=batch_size)
        preds.extend(norm_eval(o.prediction) for o in outs)
        eos_flags.extend(bool(o.reached_eos) for o in outs)
        if len(preds) % 300 < batch_size or len(preds) == len(inputs):
            el = time.perf_counter() - t0
            print(f"  [{label}] {len(preds)}/{len(inputs)} ({el:.1f}s elapsed)", flush=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    del tr
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cache_path.write_text(
        json.dumps({"preds": preds, "eos_flags": eos_flags, "elapsed_ms": elapsed_ms, "single_lat_ms": single_lat_ms}, ensure_ascii=False),
        encoding="utf-8",
    )
    return preds, eos_flags, elapsed_ms, single_lat_ms


def run_enhanced_pipeline(inputs: List[str]) -> Tuple[List[str], List[str], List[int], List[float], float]:
    cache_path = OUT_DIR / "_cache_enhanced_pipeline_v2.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached.get("norm_preds", [])) == len(inputs):
            print(f"  [cache hit] enhanced_pipeline_v2 ({len(inputs)} rows)", flush=True)
            return cached["norm_preds"], cached["cs_preds"], cached["prot_counts"], cached["latencies"], cached["elapsed_ms"]

    pipe = MasriNLPPipeline.from_config(PIPELINE_V2_CFG, device="cuda" if torch.cuda.is_available() else "cpu", lazy_load_model=False)
    norm_preds: List[str] = []
    cs_preds: List[str] = []
    prot_counts: List[int] = []
    latencies: List[float] = []
    # Warm up 1st item cleanly before measuring steady per-item wall timings
    _ = pipe.process(inputs[0], include_raw_transliteration=False)
    t0 = time.perf_counter()
    for idx, txt in enumerate(inputs):
        res = pipe.process(txt, include_raw_transliteration=False)
        norm_preds.append(norm_eval(res.normalized_text))
        cs_preds.append(norm_eval(res.code_switching_output))
        prot_counts.append(len(res.protected_tokens))
        latencies.append(float(res.processing_time_ms))
        if (idx + 1) % 300 == 0 or (idx + 1) == len(inputs):
            el = time.perf_counter() - t0
            print(f"  [enhanced_pipeline_v2] {idx + 1}/{len(inputs)} ({el:.1f}s elapsed)", flush=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cache_path.write_text(
        json.dumps(
            {
                "norm_preds": norm_preds,
                "cs_preds": cs_preds,
                "prot_counts": prot_counts,
                "latencies": latencies,
                "elapsed_ms": elapsed_ms,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return norm_preds, cs_preds, prot_counts, latencies, elapsed_ms


def compute_subset_metrics(
    refs_n: List[str],
    preds_map: Dict[str, List[str]],
    eos_map: Dict[str, Optional[List[bool]]],
    lat_map: Dict[str, float],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for model_name, preds in preds_map.items():
        b = compute_opcodes_breakdown(refs_n, preds)
        b["mean_latency_ms_per_sample"] = round(lat_map[model_name] / max(len(refs_n), 1), 3)
        b["total_eval_seconds"] = round(lat_map[model_name] / 1000.0, 2)
        if eos_map.get(model_name) is not None:
            ef = eos_map[model_name] or []
            b["eos_count"] = int(sum(ef))
            b["eos_rate"] = round(sum(ef) / max(len(ef), 1), 6)
        out[model_name] = b
    return out


def strip_arrays(d: Dict[str, Any]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            clean[k] = {sk: sv for sk, sv in v.items() if sk != "_row_arrays"}
        else:
            clean[k] = v
    return clean


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TEST_CSV, keep_default_na=False)
    assert len(df) == 1800
    inputs = df["franco"].tolist()
    refs_n = [norm_eval(r) for r in df["arabic"].tolist()]

    print("[Translit 1/5] Rule-Based...", flush=True)
    rule_preds, rule_ms = run_rule_based(inputs)
    print("[Translit 2/5] Seq2Seq BiLSTM + Attention...", flush=True)
    lstm_preds, lstm_eos, lstm_ms = run_seq2seq_lstm(inputs, batch_size=32)
    print("[Translit 3/5] ByT5 Short Pilot...", flush=True)
    pilot_preds, pilot_eos, pilot_ms, pilot_single_ms = run_byt5_model(PILOT_DIR, inputs, batch_size=12, label="byt5_short_pilot")
    print("[Translit 4/5] ByT5 Expanded Selected...", flush=True)
    exp_preds, exp_eos, exp_ms, exp_single_ms = run_byt5_model(EXPANDED_DIR, inputs, batch_size=12, label="byt5_short_expanded")
    print("[Translit 5/5] Enhanced MasriNLP Pipeline (v2)...", flush=True)
    enh_norm_preds, enh_cs_preds, enh_prot_counts, enh_lat_list, enh_ms = run_enhanced_pipeline(inputs)

    preds_map = {
        "rule_based": rule_preds,
        "seq2seq_lstm": lstm_preds,
        "byt5_short_pilot": pilot_preds,
        "byt5_short_expanded_selected": exp_preds,
        "enhanced_pipeline_v2_normalized": enh_norm_preds,
        "enhanced_pipeline_v2_code_switched_raw_norm": enh_cs_preds,
    }
    eos_map: Dict[str, Optional[List[bool]]] = {
        "rule_based": None,
        "seq2seq_lstm": lstm_eos,
        "byt5_short_pilot": pilot_eos,
        "byt5_short_expanded_selected": exp_eos,
        "enhanced_pipeline_v2_normalized": None,
        "enhanced_pipeline_v2_code_switched_raw_norm": None,
    }
    lat_map = {
        "rule_based": rule_ms,
        "seq2seq_lstm": lstm_ms,
        "byt5_short_pilot": pilot_ms,
        "byt5_short_expanded_selected": exp_ms,
        "enhanced_pipeline_v2_normalized": enh_ms,
        "enhanced_pipeline_v2_code_switched_raw_norm": enh_ms,
    }

    overall_raw = compute_subset_metrics(refs_n, preds_map, eos_map, lat_map)
    overall_raw["byt5_short_pilot"]["single_item_cuda_latency_ms_n50"] = pilot_single_ms
    overall_raw["byt5_short_expanded_selected"]["single_item_cuda_latency_ms_n50"] = exp_single_ms
    overall_raw["enhanced_pipeline_v2_normalized"]["single_item_median_ms"] = round(statistics.median(enh_lat_list), 2)
    overall_raw["enhanced_pipeline_v2_normalized"]["single_item_p95_ms"] = round(float(np.percentile(enh_lat_list, 95)), 2)

    paired_deltas = {
        "byt5_expanded_minus_rule_based": paired_delta_ci(overall_raw["byt5_short_expanded_selected"], overall_raw["rule_based"]),
        "byt5_expanded_minus_seq2seq_lstm": paired_delta_ci(overall_raw["byt5_short_expanded_selected"], overall_raw["seq2seq_lstm"]),
        "byt5_expanded_minus_byt5_pilot": paired_delta_ci(overall_raw["byt5_short_expanded_selected"], overall_raw["byt5_short_pilot"]),
        "enhanced_pipeline_minus_byt5_expanded": paired_delta_ci(overall_raw["enhanced_pipeline_v2_normalized"], overall_raw["byt5_short_expanded_selected"]),
    }

    # Stratified breakdowns
    f_words = df["franco"].str.split().str.len().to_numpy()
    has_latin_ref = df["arabic"].str.contains(r"[A-Za-z]", regex=True).to_numpy()
    dir_arr = df["original_direction"].to_numpy()
    masks = {
        "length_medium_21_to_60_words": f_words <= 60,
        "length_61_to_80_words": (f_words > 60) & (f_words <= 80),
        "length_gt_80_words": f_words > 80,
        "ref_pure_arabic_no_latin": ~has_latin_ref,
        "ref_contains_latin_code_switched": has_latin_ref,
        "direction_franco_to_arabic": dir_arr == "franco_to_arabic",
        "direction_arabic_to_franco": dir_arr == "arabic_to_franco",
    }

    stratified: Dict[str, Any] = {}
    for s_name, mask in masks.items():
        idxs = [i for i, keep in enumerate(mask) if keep]
        if not idxs:
            continue
        sub_refs = [refs_n[i] for i in idxs]
        sub_preds = {k: [v[i] for i in idxs] for k, v in preds_map.items()}
        sub_eos = {k: ([v[i] for i in idxs] if v is not None else None) for k, v in eos_map.items()}
        sub_lat = {k: lat_map[k] * (len(idxs) / len(refs_n)) for k in preds_map}
        stratified[s_name] = strip_arrays(compute_subset_metrics(sub_refs, sub_preds, sub_eos, sub_lat))

    # Save row-level predictions CSV
    out_csv = pd.DataFrame(
        {
            "id": df["id"],
            "group_id": df["group_id"],
            "original_direction": df["original_direction"],
            "franco_input": inputs,
            "arabic_reference": refs_n,
            "franco_words": f_words,
            "ref_has_latin": has_latin_ref,
            "pred_rule_based": rule_preds,
            "pred_seq2seq_lstm": lstm_preds,
            "lstm_reached_eos": lstm_eos,
            "pred_byt5_pilot": pilot_preds,
            "pilot_reached_eos": pilot_eos,
            "pred_byt5_expanded": exp_preds,
            "expanded_reached_eos": exp_eos,
            "pred_enhanced_pipeline_norm": enh_norm_preds,
            "pred_enhanced_pipeline_cs": enh_cs_preds,
            "pipeline_protected_token_count": enh_prot_counts,
            "pipeline_latency_ms": [round(x, 2) for x in enh_lat_list],
        }
    )
    out_csv.to_csv(OUT_DIR / "transliteration_test_predictions.csv", index=False, encoding="utf-8-sig")

    now_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    metrics_payload = {
        "evaluated_utc": now_utc,
        "dataset": "data/splits/test.csv",
        "n_samples": len(refs_n),
        "reference_policy_note": (
            "test.csv contains paragraph-length Egyptian-SFT-Mixture examples (min=44 words, median=73 words, median Arabic chars=331). "
            "Raw single-pass ByT5 models have frozen max_new_tokens=320 byte tokens (~150-160 Arabic chars), causing systematic EOS truncation on long paragraphs. "
            "The Enhanced MasriNLP Pipeline chunks long Franco spans (max_franco_chunk_chars=180) and preserves English code-switched words even where Arabic SFT targets transliterated them."
        ),
        "overall_1800": strip_arrays(overall_raw),
        "paired_bootstrap_deltas_95_ci": paired_deltas,
        "stratified_breakdowns": stratified,
    }
    (OUT_DIR / "transliteration_test_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        "TRANSLIT_TEST_OK",
        "rule_cer=", overall_raw["rule_based"]["cer"],
        "lstm_cer=", overall_raw["seq2seq_lstm"]["cer"],
        "pilot_cer=", overall_raw["byt5_short_pilot"]["cer"],
        "exp_cer=", overall_raw["byt5_short_expanded_selected"]["cer"],
        "exp_eos=", overall_raw["byt5_short_expanded_selected"]["eos_rate"],
        "enh_cer=", overall_raw["enhanced_pipeline_v2_normalized"]["cer"],
        "enh_wer=", overall_raw["enhanced_pipeline_v2_normalized"]["wer"],
    )


if __name__ == "__main__":
    main()
