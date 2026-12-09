#!/usr/bin/env python3
"""Live NVIDIA CUDA Benchmark: Full MoE FFN Block (w13 + SwiGLU + w2 + top-k reduce) in Triton v3.

Compares `FP16 cuBLAS` vs `Uniform INT4` vs `MixMoE 50/50 (3.0 b/w)` vs `MixMoE 25/75 (2.5 b/w)`
captured inside `FULL CUDA Graph` across `256E top-8` (Qwen/DeepSeek) and `16E top-2` (Mixtral/GPT-OSS).
"""
from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mixmoe.config import MixMoEConfig
from mixmoe.importance import allocate_mixed_precision_tiers
from mixmoe.triton_mix_moe import (
    MixedPrecisionExpertBankTorch,
    mix_moe_ffn_pytorch,
    triton_mix_moe_ffn,
)


def bench_cuda_graph(fn: Any, warmup: int = 10, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    ts: list[float] = []
    for _ in range(iters):
        s_ev.record()
        g.replay()
        e_ev.record()
        torch.cuda.synchronize()
        ts.append(s_ev.elapsed_time(e_ev))
    return round(float(np.median(ts)) * 1000.0, 2)


def run_ffn_geo(name: str, e_cnt: int, h_dim: int, inter: int, top_k: int) -> dict[str, Any]:
    torch.manual_seed(42)
    dev = torch.device("cuda")
    w13_fp16 = torch.randn((e_cnt, 2 * inter, h_dim), device=dev, dtype=torch.float16) * 0.04
    w2_fp16 = torch.randn((e_cnt, h_dim, inter), device=dev, dtype=torch.float16) * 0.04
    fp16_mib = round((w13_fp16.numel() + w2_fp16.numel()) * 2 / (1024.0**2), 2)

    scores_zipf = [1.0 / (np.arange(1, e_cnt + 1, dtype=np.float64) ** 1.15)]
    probs = scores_zipf[0] / scores_zipf[0].sum()
    rng = np.random.default_rng(123)

    res: dict[str, Any] = {
        "shape": {"E": e_cnt, "H": h_dim, "inter": inter, "top_k": top_k},
        "fp16_mib": fp16_mib,
        "fp16_cublas_us": {},
        "modes": {},
    }

    # FP16 cuBLAS full FFN reference
    for m_tok in (1, 4, 8):
        x = torch.randn((m_tok, h_dim), device=dev, dtype=torch.float16)
        e_ids = torch.as_tensor(
            np.stack([rng.choice(e_cnt, size=top_k, replace=False, p=probs) for _ in range(m_tok)]),
            device=dev,
            dtype=torch.long,
        )
        sc = torch.softmax(torch.randn((m_tok, top_k), device=dev, dtype=torch.float16), dim=-1)

        def _fp16_ffn(x=x, e_ids=e_ids, sc=sc, m_tok=m_tok) -> torch.Tensor:
            flat_e = e_ids.reshape(-1)
            w13_s = w13_fp16[flat_e]
            x_rep = x[:, None, :].expand(-1, top_k, -1).reshape(-1, h_dim, 1)
            u13 = torch.bmm(w13_s, x_rep).squeeze(-1)
            act = torch.nn.functional.silu(u13[:, :inter]) * u13[:, inter:]
            w2_s = w2_fp16[flat_e]
            y = torch.bmm(w2_s, act.unsqueeze(-1)).squeeze(-1).reshape(m_tok, top_k, h_dim)
            return (y * sc.unsqueeze(-1)).sum(dim=1)

        res["fp16_cublas_us"][f"M={m_tok}"] = bench_cuda_graph(_fp16_ffn)
    print(
        f"[{name} | {'fp16_cublas_ffn':18s}] {fp16_mib:6.1f} MiB (1.00x) "
        f"| CG M=1:{res['fp16_cublas_us']['M=1']:6.1f}us M=4:{res['fp16_cublas_us']['M=4']:6.1f}us M=8:{res['fp16_cublas_us']['M=8']:6.1f}us",
        flush=True,
    )

    for mode_name, cfg in [
        ("uniform_int4_4.0bw", MixMoEConfig(hot_ratio=1.0, layer_adaptive=False)),
        ("mixmoe_50_50_3.0bw", MixMoEConfig(hot_ratio=0.50, layer_adaptive=False)),
        ("mixmoe_25_75_2.5bw", MixMoEConfig(hot_ratio=0.25, layer_adaptive=False)),
        ("uniform_int2_2.0bw", MixMoEConfig(hot_ratio=0.0, layer_adaptive=False)),
    ]:
        alloc = allocate_mixed_precision_tiers(scores_zipf, cfg)[0]
        b13 = MixedPrecisionExpertBankTorch.from_dense(w13_fp16, alloc, group_size=64)
        b2 = MixedPrecisionExpertBankTorch.from_dense(w2_fp16, alloc, group_size=64)
        bank_mib = round((b13.nbytes() + b2.nbytes()) / (1024.0**2), 2)

        # Parity check
        x_chk = torch.randn((2, h_dim), device=dev, dtype=torch.float16)
        e_chk = torch.as_tensor(
            np.stack([rng.choice(e_cnt, size=top_k, replace=False, p=probs) for _ in range(2)]),
            device=dev,
            dtype=torch.int32,
        )
        sc_chk = torch.softmax(torch.randn((2, top_k), device=dev, dtype=torch.float16), dim=-1)
        y_ref = mix_moe_ffn_pytorch(x_chk, e_chk, sc_chk, b13, b2)
        y_tri = triton_mix_moe_ffn(x_chk, e_chk, sc_chk, b13, b2, split_k_w2=2)
        err = float((y_ref - y_tri).abs().max().item())
        assert err < 2e-2, f"FFN parity failed for {mode_name}: {err}"

        lats: dict[str, float] = {}
        for m_tok in (1, 4, 8):
            x = torch.randn((m_tok, h_dim), device=dev, dtype=torch.float16)
            e_ids = torch.as_tensor(
                np.stack([rng.choice(e_cnt, size=top_k, replace=False, p=probs) for _ in range(m_tok)]),
                device=dev,
                dtype=torch.int32,
            )
            sc = torch.softmax(torch.randn((m_tok, top_k), device=dev, dtype=torch.float16), dim=-1)
            lats[f"M={m_tok}"] = bench_cuda_graph(
                lambda x=x, e_ids=e_ids, sc=sc, b13=b13, b2=b2: triton_mix_moe_ffn(x, e_ids, sc, b13, b2, split_k_w2=2)
            )

        sp8 = round(res["fp16_cublas_us"]["M=8"] / max(1e-6, lats["M=8"]), 2)
        res["modes"][mode_name] = {
            "bank_mib": bank_mib,
            "compression_vs_fp16": round(fp16_mib / max(1e-6, bank_mib), 2),
            "max_abs_err": round(err, 6),
            "latencies_us": lats,
            "speedup_vs_fp16_M8": sp8,
        }
        print(
            f"[{name} | {mode_name:18s}] {bank_mib:6.1f} MiB ({fp16_mib/bank_mib:.2f}x) | err={err:.5f} "
            f"| CG M=1:{lats['M=1']:6.1f}us M=4:{lats['M=4']:6.1f}us M=8:{lats['M=8']:6.1f}us ({sp8:.2f}x vs FP16)",
            flush=True,
        )
    return res


def main() -> None:
    assert torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu} | PyTorch {torch.__version__} | Python {platform.python_version()}", flush=True)
    out = {
        "gpu": gpu,
        "geometries": {
            "256E_top8_ffn": run_ffn_geo("256E_top8", e_cnt=256, h_dim=2048, inter=512, top_k=8),
            "16E_top2_ffn": run_ffn_geo("16E_top2", e_cnt=16, h_dim=4096, inter=1024, top_k=2),
        },
    }
    p = Path("results/exp2_cuda/triton_v3_full_ffn_cuda.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {p}", flush=True)


if __name__ == "__main__":
    main()
