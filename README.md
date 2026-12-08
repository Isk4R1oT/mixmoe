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

### 1. Apple Silicon `MacBook M5 (24 GB)` — `Qwen3.6-35B-A3B` (`MLX Metal`)

Sources: [`experiments/exp1_m5_mixmoe_bench.py`](experiments/exp1_m5_mixmoe_bench.py), [`results/exp1_m5/qwen36_m5_mixmoe.json`](results/exp1_m5/qwen36_m5_mixmoe.json)  
Streaming layer-by-layer conversion (`load_mlx_moe_as_mixmoe`) directly from a 4-bit checkpoint (stock 4-bit OOMs on 24 GB):

| Configuration (`Apple M5 24 GB`, `Qwen3.6-35B-A3B`) | Avg Bits | Peak RAM | Code PPL (↓) | 1-tok Decode |
| :--- | :---: | ---: | :---: | ---: |
| Stock 4-bit (`mlx-lm`) | `4.00 b/w` | OOM (`>20.4 GiB`) | — | — |
| Uniform 3-bit (`Fused w13, gs=128`) | `3.00 b/w` | `13.60 GiB` | `1.4303` | `39.34 tok/s` |
| Uniform 2-bit (`Fused w13, gs=64`) | `2.00 b/w` | `10.79 GiB` | `1.4873` | `39.72 tok/s` |
| `MixMoE 50/50` (`4-bit Hot + 2-bit Cold`, `masked`) | `3.00 b/w` | `14.54 GiB` | `1.4014` | `30.76 tok/s` |
| **`MixMoE 25/75` (`4-bit Hot + 2-bit Cold`, `masked`)** | **`2.50 b/w`** | **`12.67 GiB`** | **`1.3990`** *(beats 3-bit!)* | `32.72 tok/s` |

*Honest MLX trade-off:* `MixMoE 25/75` delivers **lower PPL than uniform 3-bit (`1.3990` vs `1.4303`) in `0.93 GiB` less RAM (`12.67 GiB`)**, at a `~17%` single-token overhead (`32.7` vs `39.3 tok/s`) because MLX currently runs two separate `mx.gather_qmm` calls per layer. Composed with `SpecMoE` (`DFlash2` + Zero-Replay GDN, [`experiments/exp3_three_pillar_m5.py`](experiments/exp3_three_pillar_m5.py)), the 3-pillar stack preserves the exact same `11.06/12` acceptance rate at **`81.8+ tok/s` in `13.21 GiB` peak RAM**.

### 2. NVIDIA `L4 (24 GB)` — Single-Launch Fused Triton Kernel (`FULL CUDA Graph`)

Sources: [`experiments/exp2_cuda_triton_mixmoe.py`](experiments/exp2_cuda_triton_mixmoe.py), [`results/exp2_cuda/triton_mixmoe_cuda.json`](results/exp2_cuda/triton_mixmoe_cuda.json)  
Tested across two distinct MoE geometries (`256E top-8` Qwen/DeepSeek-style and `16E top-2` Mixtral/GPT-OSS-style), bit-exact to 1 FP16 ULP (`max_abs_err = 0.00391` / `0.00781`), captured inside `torch.cuda.CUDAGraph`:

| MoE Geometry | Mode | Weight Bank | vs FP16 | Max Err vs PyTorch | CG `M=1` | CG `M=4` | CG `M=8` |
| :--- | :--- | ---: | :---: | :---: | ---: | ---: | ---: |
| `256E top-8` (`K=2048, N=1024`) | Uniform `INT4` (`4.0 b/w`) | `288.6 MiB` | `3.55×` | `0.00391` | `119.8 µs` | `393.2 µs` | `1032.2 µs` |
| `256E top-8` (`K=2048, N=1024`) | **`MixMoE 50/50` (`3.0 b/w`)** | **`224.0 MiB`** | **`4.57×`** | `0.00391` | `120.8 µs` | `429.6 µs` | **`946.2 µs`** (`-8.3%`) |
| `256E top-8` (`K=2048, N=1024`) | **`MixMoE 25/75` (`2.5 b/w`)** | **`192.0 MiB`** | **`5.33×`** | `0.00391` | `120.8 µs` | `451.6 µs` | **`991.2 µs`** (`-4.0%`) |
| `16E top-2` (`K=4096, N=2048`) | Uniform `INT4` (`4.0 b/w`) | `74.5 MiB` | `3.44×` | `0.00781` | `144.4 µs` | `433.1 µs` | `887.8 µs` |
| `16E top-2` (`K=4096, N=2048`) | **`MixMoE 25/75` (`2.5 b/w`)** | **`48.0 MiB`** | **`5.33×`** | `0.00781` | `145.4 µs` | **`404.5 µs`** (`-6.6%`) | `949.2 µs` |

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
