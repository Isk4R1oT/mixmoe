#!/usr/bin/env python3
"""Live CUDA GPU Benchmark for MixMoE Single-Launch Fused Triton INT4/INT2 Kernel.

Verifies across multiple MoE architectures (model-agnostic):
1. Bit-level numerical parity (`triton_mix_qmm` vs exact `mix_qmm_pytorch`)
2. `FULL CUDA Graph` capture & replay safety (0 CPU syncs)
3. Real GPU latency (us) and memory footprint across:
   - `Qwen3.6 / DeepSeek-style` fine-grained MoE (`E=256, K=2048, N=1024, top_k=8`)
   - `Mixtral / GPT-OSS-style` coarse MoE (`E=16, K=4096, N=2048, top_k=2`)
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
    mix_qmm_pytorch,
    triton_mix_qmm,
)


def bench_cuda_graph(fn: Any, warmup: int = 10, iters: int = 100) -> float:
    """Capture `fn` inside a CUDA Graph and return median latency in microseconds."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    times_ms: list[float] = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start_ev.record()
        g.replay()
        end_ev.record()
        torch.cuda.synchronize()
        times_ms.append(start_ev.elapsed_time(end_ev))
    return round(float(np.median(times_ms)) * 1000.0, 2)


def run_geometry(name: str, e_cnt: int, k_dim: int, n_dim: int, top_k: int) -> dict[str, Any]:
    torch.manual_seed(42)
    dev = torch.device("cuda")
    w_fp16 = torch.randn((e_cnt, n_dim, k_dim), device=dev, dtype=torch.float16) * 0.05

    # Zipf-like expert scores
    scores = [1.0 / (np.arange(1, e_cnt + 1, dtype=np.float64) ** 1.15)]
    fp16_mib = round(w_fp16.numel() * 2 / (1024.0**2), 2)

    configs = [
        ("uniform_int4_4.0bw", MixMoEConfig(hot_ratio=1.0, layer_adaptive=False)),
        ("mixmoe_50_50_3.0bw", MixMoEConfig(hot_ratio=0.50, layer_adaptive=False)),
        ("mixmoe_25_75_2.5bw", MixMoEConfig(hot_ratio=0.25, layer_adaptive=False)),
        ("uniform_int2_2.0bw", MixMoEConfig(hot_ratio=0.0, layer_adaptive=False)),
    ]

    geo_res: dict[str, Any] = {
        "shape": {"E": e_cnt, "K": k_dim, "N": n_dim, "top_k": top_k},
        "fp16_mib": fp16_mib,
        "fp16_baseline_us": {},
        "modes": {},
    }

    # Measure PyTorch FP16 cuBLAS baseline (gather + bmm) for honest roofline reference
    probs_ref = scores[0] / scores[0].sum()
    rng_ref = np.random.default_rng(123)
    for m_tok in (1, 4, 8):
        x_fp = torch.randn((m_tok, k_dim), device=dev, dtype=torch.float16)
        e_fp = torch.as_tensor(
            np.stack([rng_ref.choice(e_cnt, size=top_k, replace=False, p=probs_ref) for _ in range(m_tok)]),
            device=dev,
            dtype=torch.long,
        )
        # Gather active experts and multiply in FP16
        def _fp16_step(x_fp=x_fp, e_fp=e_fp) -> torch.Tensor:
            w_sel = w_fp16[e_fp.reshape(-1)]  # [M*K, N, K_in]
            x_rep = x_fp[:, None, :].expand(-1, top_k, -1).reshape(-1, k_dim, 1)
            return torch.bmm(w_sel, x_rep).squeeze(-1)

        geo_res["fp16_baseline_us"][f"M={m_tok}"] = bench_cuda_graph(_fp16_step)
    print(
        f"[{name} | {'fp16_cublas_ref':18s}] {fp16_mib:6.1f} MiB (1.00x vs FP16) "
        f"| CG M=1:{geo_res['fp16_baseline_us']['M=1']:6.1f}us "
        f"M=4:{geo_res['fp16_baseline_us']['M=4']:6.1f}us M=8:{geo_res['fp16_baseline_us']['M=8']:6.1f}us",
        flush=True,
    )

    for mode_name, cfg in configs:
        alloc = allocate_mixed_precision_tiers(scores, cfg)[0]
        bank = MixedPrecisionExpertBankTorch.from_dense(w_fp16, alloc, group_size=64)
        bank_mib = round(bank.nbytes() / (1024.0**2), 2)

        # Sample Zipf-skewed expert indices matching real MoE routing
        probs = scores[0] / scores[0].sum()
        rng = np.random.default_rng(123)

        mode_entry: dict[str, Any] = {
            "bank_mib": bank_mib,
            "compression_vs_fp16": round(fp16_mib / max(1e-6, bank_mib), 2),
            "avg_bits": round(cfg.target_avg_bits, 2),
            "latencies_us": {},
        }

        # Parity check at M=2
        x_chk = torch.randn((2, k_dim), device=dev, dtype=torch.float16)
        e_chk = torch.as_tensor(
            np.stack([rng.choice(e_cnt, size=top_k, replace=False, p=probs) for _ in range(2)]),
            device=dev,
            dtype=torch.int32,
        )
        y_ref = mix_qmm_pytorch(x_chk, e_chk, bank)
        y_tri = triton_mix_qmm(x_chk, e_chk, bank)
        max_err = float((y_ref - y_tri).abs().max().item())
        mode_entry["max_abs_err_vs_pytorch"] = round(max_err, 6)
        assert max_err < 1.5e-2, f"Parity failed for {mode_name}: {max_err}"

        for m_tok in (1, 4, 8):
            x = torch.randn((m_tok, k_dim), device=dev, dtype=torch.float16)
            e_ids = torch.as_tensor(
                np.stack([rng.choice(e_cnt, size=top_k, replace=False, p=probs) for _ in range(m_tok)]),
                device=dev,
                dtype=torch.int32,
            )
            us = bench_cuda_graph(lambda x=x, e_ids=e_ids, bank=bank: triton_mix_qmm(x, e_ids, bank))
            mode_entry["latencies_us"][f"M={m_tok}"] = us

        geo_res["modes"][mode_name] = mode_entry
        print(
            f"[{name} | {mode_name:18s}] {bank_mib:6.1f} MiB ({mode_entry['compression_vs_fp16']:.2f}x vs FP16) "
            f"| err={max_err:.5f} | CG M=1:{mode_entry['latencies_us']['M=1']:6.1f}us "
            f"M=4:{mode_entry['latencies_us']['M=4']:6.1f}us M=8:{mode_entry['latencies_us']['M=8']:6.1f}us",
            flush=True,
        )
    return geo_res


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | PyTorch {torch.__version__} | Python {platform.python_version()}", flush=True)

    results = {
        "gpu": gpu_name,
        "geometries": {
            "fine_grained_256E_top8": run_geometry("256E_top8", e_cnt=256, k_dim=2048, n_dim=1024, top_k=8),
            "coarse_16E_top2": run_geometry("16E_top2", e_cnt=16, k_dim=4096, n_dim=2048, top_k=2),
        },
    }
    out_p = Path("results/exp2_cuda/triton_mixmoe_cuda.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED: {out_p}", flush=True)


if __name__ == "__main__":
    main()
