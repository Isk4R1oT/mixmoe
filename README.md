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

### 1. Apple Silicon `MacBook M5 (24 GB)` — `Qwen3.6-35B-A3B` (`Fused Metal MSL Shader`, v0.2.0)

Sources: [`src/mixmoe/mlx_metal_kernel.py`](src/mixmoe/mlx_metal_kernel.py), [`experiments/exp1_m5_mixmoe_bench.py`](experiments/exp1_m5_mixmoe_bench.py), [`experiments/exp3_three_pillar_m5.py`](experiments/exp3_three_pillar_m5.py)  
Single-pass custom Metal MSL kernels (`mixmoe_fused_w13_swiglu_gs64` + 2-row `mixmoe_fused_qmv2_gs64`) streaming directly from 4-bit checkpoints without OOM:

| Configuration (`Apple M5 24 GB`, `Qwen3.6-35B-A3B`) | Avg Bits | Peak RAM | Code PPL (↓) | Decode Speed | vs `streamlx` (`20.63`) |
| :--- | :---: | ---: | :---: | ---: | :---: |
| Stock 4-bit (`mlx-lm`) | `4.00 b/w` | OOM (`>20.4 GiB`) | — | — | — |
| Uniform 3-bit (`Fused w13, gs=128`) | `3.00 b/w` | `13.60 GiB` | `1.4303` | `39.34 tok/s` | `1.91×` |
| Uniform 2-bit (`Fused w13, gs=64`) | `2.00 b/w` | `10.79 GiB` | `1.4873` | `39.72 tok/s` | `1.93×` |
| **`MixMoE 25/75` (`Fused Metal MSL`, 1-tok)** | **`2.50 b/w`** | **`12.67 GiB`** | **`1.3990`** *(beats 3-bit!)* | **`44.58 tok/s`** *(+13.3% vs 3-bit!)* | **`2.16×`** |
| **`3-Pillar Stack` (`ExpertFlow + MixMoE Metal + SpecMoE DFlash2`, lossless)** | **`2.50 b/w`** | **`13.20 GiB`** | **`1.3990`** | **`147.52 tok/s`** *(acc `11.06/12`)* | **`7.15×`** |

### 2. NVIDIA `L4 (24 GB)` — Coalesced Fused Triton v2 Kernel (`FULL CUDA Graph`, v0.2.0)

Sources: [`src/mixmoe/triton_mix_moe.py`](src/mixmoe/triton_mix_moe.py), [`experiments/exp2_cuda_triton_mixmoe.py`](experiments/exp2_cuda_triton_mixmoe.py), [`results/exp2_cuda/triton_mixmoe_cuda.json`](results/exp2_cuda/triton_mixmoe_cuda.json)  
Coalesced packed `int32` loads (8 words/group for `INT4`, 4 words/group for `INT2`, 1 scale/zero load per group), captured inside `torch.cuda.CUDAGraph`, bit-exact to 1 FP16 ULP:

| MoE Geometry | Mode | Weight Bank | vs FP16 | CG `M=1` | CG `M=4` | CG `M=8` (spec verify) | Speedup vs FP16 (`M=8`) |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | :---: |
| `256E top-8` (`K=2048, N=1024`) | `FP16 cuBLAS` (gather + bmm) | `1024.0 MiB` | `1.00×` | `252.9 µs` | `1465.3 µs` | `2827.8 µs` | `1.00×` |
| `256E top-8` (`K=2048, N=1024`) | Uniform `INT4` (`4.0 b/w`) | `288.6 MiB` | `3.55×` | `79.9 µs` | `248.8 µs` | `591.9 µs` | `4.78×` |
| `256E top-8` (`K=2048, N=1024`) | **`MixMoE 50/50` (`3.0 b/w`)** | **`224.0 MiB`** | **`4.57×`** | `81.9 µs` | `249.9 µs` | **`529.4 µs`** (`-10.6%` vs INT4) | **`5.34×`** |
| `256E top-8` (`K=2048, N=1024`) | **`MixMoE 25/75` (`2.5 b/w`)** | **`192.0 MiB`** | **`5.33×`** | `81.9 µs` | `253.9 µs` | **`544.3 µs`** (`-8.0%` vs INT4) | **`5.20×`** |
| `16E top-2` (`K=4096, N=2048`) | `FP16 cuBLAS` (gather + bmm) | `256.0 MiB` | `1.00×` | `298.0 µs` | `1425.4 µs` | `2628.6 µs` | `1.00×` |
| `16E top-2` (`K=4096, N=2048`) | **`MixMoE 25/75` (`2.5 b/w`)** | **`48.0 MiB`** | **`5.33×`** | `114.8 µs` | `302.1 µs` | **`584.7 µs`** | **`4.50×`** |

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
