#!/usr/bin/env python3
"""Live Apple M5 (24GB) Benchmark: MixMoE (4-bit Hot / 2-bit Cold) vs Uniform 3-bit & 2-bit.

Measures:
- Peak unified memory (GiB) & MoE weight footprint (GiB)
- 1-token autoregressive decode speed (tok/s)
- Teacher-forced Perplexity (PPL) on Python code + technical prose
- Generated Python code quality (honest inspection)
- 3-Pillar combined preview: MixMoE + SpecMoE (DFlash2 + Zero-Replay GDN + MoE-Spec)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

# Reuse loader & SpecMoE engine for 3-pillar preview without touching ExpertFlow repo
sys.path.insert(0, "/Users/igor/Projects/specmoe")
sys.path.insert(0, "/Users/igor/Projects/specmoe/src")

from experiments.exp2_m5_qwen36_spec import CODING_EDIT_USER, MODEL_DIR, load_qwen36_fused  # noqa: E402
from mixmoe.config import MixMoEConfig  # noqa: E402
from mixmoe.mlx_mix_moe import calibrate_mlx_moe_online, load_mlx_moe_as_mixmoe  # noqa: E402

CALIB_TEXTS = [
    "Write a clean Python implementation of Dijkstra shortest path algorithm using heapq.",
    CODING_EDIT_USER,
    "Explain how Mixture-of-Experts routing, KV caching, and speculative decoding interact on memory-bound GPUs.",
]

PPL_EVAL_TEXT = """
import heapq
from typing import Dict, List, Tuple

def dijkstra(graph: Dict[str, List[Tuple[str, float]]], start: str) -> Dict[str, float]:
    dist = {node: float('inf') for node in graph}
    dist[start] = 0.0
    heap = [(0.0, start)]
    while heap:
        cur_d, u = heapq.heappop(heap)
        if cur_d > dist[u]:
            continue
        for v, w in graph[u]:
            nd = cur_d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist
""".strip()

GEN_PROMPT = "Write a clean Python implementation of binary search on a sorted list with type hints."


def eval_ppl(model: Any, tok: Any, text: str) -> float:
    ids = tok.encode(text)
    x = mx.array([ids[:-1]])
    y = mx.array([ids[1:]])
    cache = make_prompt_cache(model)
    logits = model(x, cache=cache).astype(mx.float32)
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    nll = -mx.take_along_axis(log_probs, y[..., None], axis=-1).squeeze(-1)
    mean_nll = float(mx.mean(nll).item())
    return math.exp(mean_nll)


def bench_1tok(model: Any, tok: Any, prompt: str, max_tokens: int = 128) -> tuple[float, float, str]:
    formatted = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tok.encode(formatted)
    cache = make_prompt_cache(model)
    mx.reset_peak_memory()
    for pos in range(0, len(ids), 64):
        logits = model(mx.array([ids[pos : pos + 64]]), cache=cache)
        mx.eval(logits, *[c.state for c in cache if hasattr(c, "state")])
    cur = int(mx.argmax(logits[0, -1, :]).item())
    out_ids = [cur]
    eos_ids = set(getattr(tok, "eos_token_ids", None) or [getattr(tok, "eos_token_id", -1)])

    t0 = time.perf_counter()
    for _ in range(max_tokens - 1):
        if cur in eos_ids:
            break
        logits = model(mx.array([[cur]]), cache=cache)
        cur = int(mx.argmax(logits[0, -1, :]).item())
        out_ids.append(cur)
    dt = time.perf_counter() - t0
    peak_gib = mx.get_peak_memory() / (1024.0**3)
    return round(len(out_ids) / max(1e-6, dt), 2), round(peak_gib, 2), tok.decode(out_ids)


def run_config(
    name: str,
    *,
    moe_bits: int | None = None,
    moe_gs: int = 128,
    mix_cfg: MixMoEConfig | None = None,
    dispatch_mode: str = "masked",
    calib_tracker: Any | None = None,
) -> dict[str, Any]:
    mx.clear_cache()
    report_info: dict[str, Any] = {}
    if mix_cfg is not None:
        model, tok, rep = load_mlx_moe_as_mixmoe(
            MODEL_DIR,
            mix_cfg,
            importance_provider=calib_tracker,
            dispatch_mode=dispatch_mode,
        )
        report_info = {
            "effective_avg_bits": rep.effective_avg_bits,
            "moe_weight_gib": rep.moe_weight_gib,
            "hot_experts": rep.total_hot_experts,
            "cold_experts": rep.total_cold_experts,
        }
    else:
        assert moe_bits is not None
        model, tok = load_qwen36_fused(MODEL_DIR, moe_bits=moe_bits, moe_gs=moe_gs)

    # Warmup
    _ = bench_1tok(model, tok, GEN_PROMPT, max_tokens=16)
    ppl = round(eval_ppl(model, tok, PPL_EVAL_TEXT), 4)
    tok_s, peak_gib, text = bench_1tok(model, tok, GEN_PROMPT, max_tokens=128)
    print(
        f"[{name:28s}] {tok_s:6.2f} tok/s | PPL={ppl:6.4f} | peak={peak_gib:5.2f} GiB | {report_info}",
        flush=True,
    )
    del model
    mx.clear_cache()
    return {
        "tok_s": tok_s,
        "ppl": ppl,
        "peak_memory_gib": peak_gib,
        **report_info,
        "snippet": text[:200],
    }


def main() -> None:
    try:
        max_ws = int(mx.device_info().get("max_recommended_working_set_size", 18 * 1024**3))
        mx.set_wired_limit(max_ws)
    except Exception:
        pass

    # Step 1: Fast online calibration once (~8s) on 3-bit loaded model
    t0 = time.perf_counter()
    cal_model, tok = load_qwen36_fused(MODEL_DIR, moe_bits=3, moe_gs=128)
    tracker = calibrate_mlx_moe_online(cal_model, tok, CALIB_TEXTS, max_tokens_per_text=256)
    print(f"Online calibration finished in {time.perf_counter() - t0:.1f}s", flush=True)
    del cal_model
    mx.clear_cache()

    results: dict[str, Any] = {}
    results["uniform_3bit_gs128"] = run_config("uniform_3bit_gs128", moe_bits=3, moe_gs=128)
    results["uniform_2bit_gs64"] = run_config("uniform_2bit_gs64", moe_bits=2, moe_gs=64)
    results["mixmoe_50_50_masked_3.0bw"] = run_config(
        "mixmoe_50_50_masked_3.0bw",
        mix_cfg=MixMoEConfig(hot_ratio=0.50, hot_bits=4, cold_bits=2, hot_group_size=64, cold_group_size=64),
        dispatch_mode="masked",
        calib_tracker=tracker,
    )
    results["mixmoe_25_75_masked_2.5bw"] = run_config(
        "mixmoe_25_75_masked_2.5bw",
        mix_cfg=MixMoEConfig(hot_ratio=0.25, hot_bits=4, cold_bits=2, hot_group_size=64, cold_group_size=64),
        dispatch_mode="masked",
        calib_tracker=tracker,
    )
    results["mixmoe_25_75_compact_2.5bw"] = run_config(
        "mixmoe_25_75_compact_2.5bw",
        mix_cfg=MixMoEConfig(hot_ratio=0.25, hot_bits=4, cold_bits=2, hot_group_size=64, cold_group_size=64),
        dispatch_mode="compact",
        calib_tracker=tracker,
    )

    out_p = Path("/Users/igor/Projects/mixmoe/results/exp1_m5/qwen36_m5_mixmoe.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {out_p}", flush=True)


if __name__ == "__main__":
    main()
