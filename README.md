# MixMoE

**Model-Agnostic Mixed-Precision Per-Expert Quantization Runtime (`4-bit Hot` / `2-bit Cold`) for MoE LLMs on `MLX` (Apple Silicon) and `Triton` / `vLLM` (CUDA).**

Zero-fork, training-free runtime that exploits the Zipf power-law skew of Mixture-of-Experts routing: inside every MoE layer, hot experts stay at **4-bit** (`gs=64`) while cold experts compress to **2-bit** (`gs=64`), cutting memory by **`-33%..-38%` vs 4-bit** (`5.33×` vs FP16) while achieving **lower perplexity than uniform 3-bit** (`1.3990` vs `1.4303` on `Qwen3.6-35B`).

Works out-of-the-box for **any MoE architecture** (`8..512+` experts, arbitrary `top_k`, with or without shared experts — Qwen3/3.5/3.6, DeepSeek-V2/V3/R1, Mixtral, GPT-OSS, GLM-MoE, Llama-4-MoE) and composes directly with [`SpecMoE`](https://github.com/Isk4R1oT/specmoe) and `ExpertFlow`.

---

## Why Per-Expert Power-of-2 Mixed Precision (`4-bit + 2-bit`)

Live activation profiling across all 40 layers of `Qwen3.6-35B-A3B` (`256` experts/layer, `top-8`):

| Hot 4-bit Ratio | Hot / Cold Experts | Avg Bits / Weight | Activations @ 4-bit | Router Mass @ 4-bit |
| :---: | :---: | :---: | :---: | :---: |
| `25%` | `64 / 192` | **`2.50 b/w`** | **`75.8%`** | **`80.1%`** |
| `50%` | `128 / 128` | **`3.00 b/w`** | **`92.9%`** | **`94.5%`** |

Both `INT4` (`8 values / int32`) and `INT2` (`16 values / int32`) pack cleanly into `int32` without cross-byte bit straddling, enabling a **single-launch `FULL CUDA Graph`-safe Triton kernel** that branches per expert in registers.

---

## Live Hardware Benchmarks

### 1. Apple Silicon `MacBook M5 (24 GB)` — `Qwen3.6-35B-A3B` (`Metal v2 Fused Reduce`, v0.3.0)

Sources: [`src/mixmoe/mlx_metal_kernel.py`](src/mixmoe/mlx_metal_kernel.py), [`experiments/exp1_m5_mixmoe_bench.py`](experiments/exp1_m5_mixmoe_bench.py), [`results/exp1_m5/three_pillar_m5.json`](results/exp1_m5/three_pillar_m5.json)  
2-launch custom Metal MSL MoE FFN (`mixmoe_fused_w13_swiglu_gs64` + `mixmoe_fused_w2_reduce_gs64` with zero-atomic register accumulation and instant `score == 0` skip):

| Configuration (`Apple M5 24 GB`, `Qwen3.6-35B-A3B`) | Avg Bits | Peak RAM | Code PPL (↓) | Decode Speed | vs `streamlx` (`20.63`) |
| :--- | :---: | ---: | :---: | ---: | :---: |
| Stock 4-bit (`mlx-lm`) | `4.00 b/w` | OOM (`>20.4 GiB`) | — | — | — |
| Uniform 3-bit (`Fused w13, gs=128`) | `3.00 b/w` | `13.60 GiB` | `1.4303` | `39.34 tok/s` | `1.91×` |
| Uniform 2-bit (`Fused w13, gs=64`) | `2.00 b/w` | `10.79 GiB` | `1.4873` | `39.72 tok/s` | `1.93×` |
| **`MixMoE 25/75` (`Metal v2`, 1-tok)** | **`2.50 b/w`** | **`12.67 GiB`** | **`1.3990`** *(beats 3-bit!)* | **`46.41 tok/s`** *(+18.0% vs 3-bit!)* | **`2.25×`** |
| **`3-Pillar Stack` (`ExpertFlow + MixMoE Metal v2 + SpecMoE DFlash2`, lossless)** | **`2.50 b/w`** | **`13.20 GiB`** | **`1.3990`** | **`164.53 tok/s`** *(acc `11.06/12`)* | **`7.98×`** |

### 2. NVIDIA `L4 (24 GB)` — Full MoE FFN Triton v3 (`w13+SwiGLU` + `Split-K w2+Reduce`, `FULL CUDA Graph`, v0.3.0)

Sources: [`src/mixmoe/triton_mix_moe.py`](src/mixmoe/triton_mix_moe.py), [`experiments/exp4_cuda_full_moe_ffn.py`](experiments/exp4_cuda_full_moe_ffn.py), [`results/exp2_cuda/triton_v3_full_ffn_cuda.json`](results/exp2_cuda/triton_v3_full_ffn_cuda.json)  
2-launch full MoE FFN (`_triton_mix_w13_swiglu_kernel` + Split-K `_triton_mix_w2_reduce_kernel`), captured inside `torch.cuda.CUDAGraph`:

| MoE Geometry | Mode | Full FFN Bank | vs FP16 | CG `M=1` | CG `M=4` | CG `M=8` (spec verify) | Speedup vs FP16 |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | :---: |
| `256E top-8` (`H=2048, inter=512`) | `FP16 cuBLAS` (full FFN) | `1536.0 MiB` | `1.00×` | `447.0 µs` | `2151.4 µs` | `4208.6 µs` | `1.00×` |
| `256E top-8` (`H=2048, inter=512`) | Uniform `INT4` (`4.0 b/w`) | `432.9 MiB` | `3.55×` | `119.8 µs` | `374.8 µs` | `959.5 µs` | `4.39×` (`M=8`) |
| `256E top-8` (`H=2048, inter=512`) | **`MixMoE 50/50` (`3.0 b/w`)** | **`336.0 MiB`** | **`4.57×`** | `119.8 µs` | `393.7 µs` | **`890.9 µs`** (`-7.2%` vs INT4) | **`4.72×`** (`M=8`) |
| `256E top-8` (`H=2048, inter=512`) | **`MixMoE 25/75` (`2.5 b/w`)** | **`288.0 MiB`** | **`5.33×`** | `129.0 µs` | **`358.4 µs`** (`-4.4%` vs INT4) | `949.8 µs` | **`6.00×`** (`M=4`) |
| `16E top-2` (`H=4096, inter=1024`) | `FP16 cuBLAS` (full FFN) | `384.0 MiB` | `1.00×` | `491.5 µs` | `2092.0 µs` | `3928.1 µs` | `1.00×` |
| `16E top-2` (`H=4096, inter=1024`) | **`MixMoE 50/50` (`3.0 b/w`)** | **`84.0 MiB`** | **`4.57×`** | `165.9 µs` | `435.2 µs` | **`805.9 µs`** | **`4.87×`** (`M=8`) |
| `16E top-2` (`H=4096, inter=1024`) | **`MixMoE 25/75` (`2.5 b/w`)** | **`72.0 MiB`** | **`5.33×`** | `167.9 µs` | `447.5 µs` | **`842.2 µs`** | **`4.66×`** (`M=8`) |

When paired with [`SpecMoE v0.3.0`](https://github.com/Isk4R1oT/specmoe) post-topK sentinel budgeting (`B=16`, `B=12`), both `w13` and `w2` kernels exit in 1 cycle on zero-score/sentinel slots (`v0.3.1`), cutting `256E top-8` `M=8` CUDA Graph verification latency further from `871.4 µs` to **`416.8 µs` (`2.09×` faster, `10.10×` vs FP16 cuBLAS)** at `B=16` and **`346.1 µs` (`2.52×` faster, `12.16×` vs FP16 cuBLAS)** at `B=12`.

---

## Architecture & 3-Pillar `moe-serve` Integration

- `src/mixmoe/config.py`: `MixMoEConfig`, `ExpertImportanceProvider` (accepts live `ExpertFlow` LFU counters), and `HotMaskBudgetProvider` (plugs directly into `SpecMoE`'s `ExpertBudgetProvider`).
- `src/mixmoe/importance.py`: Calibration-free proxy (`compute_proxy_importance`), online router-mass tracker (`ExpertMassTracker`), and boundary-boosted global allocator (`allocate_mixed_precision_tiers`, verified on `8..512` experts).
- `src/mixmoe/mlx_mix_moe.py`: Model-agnostic `MixSwitchGLU`, `patch_any_moe_for_mixmoe`, and streaming `load_mlx_moe_as_mixmoe`.
- `src/mixmoe/triton_mix_moe.py` & `src/mixmoe/vllm_plugin.py`: Single-launch fused `triton_mix_qmm` (`INT4` + `INT2`, `CUDA Graph`-safe) and zero-fork `VLLM_PLUGINS=mixmoe` entry point.

---

## Quick Start

```bash
pip install mixmoe-runtime

# Run unit tests (22/22 passing: 8..512E allocator, MLX MixSwitchGLU, Triton/PyTorch INT4/INT2 parity)
PYTHONPATH=src pytest -v

# Streaming load ANY MLX MoE checkpoint at 2.50 b/w (25% 4-bit Hot / 75% 2-bit Cold)
PYTHONPATH=src python3 experiments/exp1_m5_mixmoe_bench.py

# Run CUDA Graph Fused Triton benchmark on NVIDIA GPU
PYTHONPATH=src python3 experiments/exp2_cuda_triton_mixmoe.py
```

## License
Apache-2.0
