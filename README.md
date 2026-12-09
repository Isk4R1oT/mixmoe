# MixMoE

`MixMoE` is a model-agnostic mixed-precision per-expert quantization runtime (`4-bit` hot / `2-bit` cold) for Mixture-of-Experts models on `MLX` (Apple Silicon) and `Triton` / `vLLM` (CUDA).

Because routing frequency inside each MoE layer follows a steep Zipf distribution, keeping the hottest experts at 4-bit (`gs=64`) while compressing the cold tail to 2-bit (`gs=64`) cuts MoE weight memory by `33%..38%` compared to uniform 4-bit (`5.33x` vs FP16), and it reaches lower perplexity than uniform 3-bit (`1.3990` vs `1.4303` on `Qwen3.6-35B-A3B`).

You do not need a custom model fork or any post-training fine-tuning to run it. The allocator and kernels accept arbitrary MoE geometries (`8..512+` experts, any `top_k`, with or without shared experts, covering Qwen3/3.5/3.6, Qwen4, DeepSeek-V2/V3/R1, Mixtral, GPT-OSS, GLM-MoE, and Llama-4-MoE), and the runtime exposes hooks that connect directly to [`SpecMoE`](https://github.com/Isk4R1oT/specmoe) and `ExpertFlow`.

## Power-of-2 per-expert tiers (`4-bit + 2-bit`)

When we profile router activations across all 40 layers of `Qwen3.6-35B-A3B` (`256` experts per layer, `top-8`), most of the routing mass lands on a small fraction of the bank:

| Hot 4-bit ratio | Hot / cold experts | Avg bits / weight | Activations @ 4-bit | Router mass @ 4-bit |
| :---: | :---: | :---: | :---: | :---: |
| `25%` | `64 / 192` | `2.50 b/w` | `75.8%` | `80.1%` |
| `50%` | `128 / 128` | `3.00 b/w` | `92.9%` | `94.5%` |

Because `INT4` (`8` values per `int32`) and `INT2` (`16` values per `int32`) both divide 32-bit words cleanly without straddling byte boundaries, a single GPU kernel can branch per expert in registers and run inside `FULL CUDA Graph` capture on NVIDIA GPUs or single-encoder dispatches on Metal.

## Bitmask-coalesced unique-expert verification (`v0.4.0`)

When a speculative decoder verifies `M = 4..16` draft tokens in one forward pass (`M * top_k = 32..128` routing slots), adjacent tokens in the causal chain typically share `50%..65%` of their selected experts (`U ~ 20..40` unique experts). If the runtime launches one threadblock per slot, it re-reads the hottest experts `2.5x..3.3x` from memory; if it instead sorts and permutes tokens into `[E, BLOCK_M, H]` tiles (the standard `vLLM` grouped-GEMM layout), it pays extra gather/scatter overhead and wastes compute on padded rows whenever an expert receives only one or two tokens.

In `v0.4.0`, `MixMoE` deduplicates active experts on the GPU while leaving input activations unpermuted in memory:

- On CUDA (`src/mixmoe/triton_mix_moe.py`), a 1-CTA bitmask pre-pass (`_triton_build_expert_bitmask_kernel`) compacts active unique experts and emits a 16-bit `tok_mask[u]` (`0` host syncs, `FULL CUDA Graph` safe). `_triton_coalesced_tc_w13_swiglu_kernel` and `_triton_coalesced_tc_w2_reduce_kernel` then stream each unique expert's packed `INT4` or `INT2` weights once from HBM and multiply all active tokens together on hardware FP16 Tensor Cores (`[16, 64] x [64, 64]` `tl.dot`), applying group scales and zero-points afterward in FP32.
- On Apple Silicon (`src/mixmoe/mlx_metal_kernel.py`), `mixmoe_inline_quad_w13_swiglu_gs64` executes a 12-cycle parallel `simd_sum` leader check (`occ_before & 3 == 0`) inside each threadgroup without launching a separate pre-pass kernel, so up to 4 tokens sharing an expert reuse each 128-byte cache line in registers before `mixmoe_fused_w2_reduce_4ch_gs64` reduces 4 output rows per SIMD group.

## Measured hardware performance

### 1. NVIDIA `L4 (24 GB)` (`FULL CUDA Graph`, `v0.4.0` vs `v0.3.1`)

Sources: [`src/mixmoe/triton_mix_moe.py`](src/mixmoe/triton_mix_moe.py), [`results/exp3_coalesced/breakthrough1_l4_cuda.json`](results/exp3_coalesced/breakthrough1_l4_cuda.json), [`results/exp2_cuda/triton_v3_full_ffn_cuda.json`](results/exp2_cuda/triton_v3_full_ffn_cuda.json). Across `256E top-8`, `64E top-6`, and `16E top-2`, `max_abs_err` against the FP32 PyTorch reference stays between `0.00024` and `0.00098`.

| Routing regime (`256E top-8`, `H=2048, inter=512`, `2.50 b/w`) | Batch `M` | Unique / slots | `FP16 cuBLAS` | `v0.3.1` per-slot | `v0.4.0` TC coalesced (lossless) | Lossless speedup | With `SpecMoE B=16 / B=12` |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: |
| Causal speculative verify | `M=4` | `20 / 32` | `2151.4 us` | `363.5 us` | `249.9 us` | `1.45x` | n/a |
| Causal speculative verify | `M=8` | `26 / 64` | `4208.6 us` | `741.4 us` | `345.1 us` (`12.20x` vs FP16) | `2.15x` | `251.9 us / 240.6 us` (`3.08x`) |
| Causal speculative verify | `M=12` | `40 / 96` | n/a | `1314.3 us` | `924.7 us` | `1.42x` | `464.9 us / 451.6 us` (`2.91x`) |
| Causal speculative verify | `M=16` | `45 / 128` | n/a | `1758.2 us` | `1052.7 us` | `1.67x` | n/a |
| Independent Zipf | `M=8` | `40 / 64` | `4208.6 us` | `878.1 us` | `628.7 us` | `1.40x` | `251.9 us / 239.6 us` (`3.66x`, `17.56x` vs FP16) |
| Independent Zipf | `M=16` | `63 / 128` | n/a | `1843.2 us` | `1266.7 us` | `1.46x` | n/a |

### 2. Apple Silicon `MacBook M5 (24 GB)` (`Qwen3.6-35B-A3B`, `v0.4.0`)

Sources: [`src/mixmoe/mlx_metal_kernel.py`](src/mixmoe/mlx_metal_kernel.py), [`results/exp1_m5/qwen36_m5_mixmoe.json`](results/exp1_m5/qwen36_m5_mixmoe.json), [`results/exp3_coalesced/breakthrough1_m5.json`](results/exp3_coalesced/breakthrough1_m5.json).

On 16-layer `256E top-8` microbenchmarks, `v0.4.0` lowers MoE layer time from `572.4 us` to `459.7 us` at `M=8` (`1.25x`, `err = 0.0000`) and from `833.8 us` to `642.4 us` at `M=12` (`1.30x`). Notice that the relative gain on M5 is smaller than the `2.15x` jump on NVIDIA L4 when all pages sit warm in RAM (because Apple M5's 24-32 MB System-Level Cache already intercepts ~75% of intra-layer duplicate reads in hardware, while 30 `GatedDeltaNet` and 10 Attention layers take half of total step latency), though under desktop memory pressure the coalesced kernel widens its end-to-end lead over `per_slot` to `+30.3%` (`130.11` vs `99.88 tok/s`).

| Configuration (`Apple M5 24 GB`, `Qwen3.6-35B-A3B`) | Avg bits | Peak RAM | Code PPL | Decode speed | vs `streamlx` (`20.63`) |
| :--- | :---: | ---: | :---: | :---: | :---: |
| Stock 4-bit (`mlx-lm`) | `4.00 b/w` | OOM (`>20.4 GiB`) | n/a | n/a | n/a |
| Uniform 3-bit (`Fused w13, gs=128`) | `3.00 b/w` | `13.60 GiB` | `1.4303` | `39.34 tok/s` | `1.91x` |
| Uniform 2-bit (`Fused w13, gs=64`) | `2.00 b/w` | `10.79 GiB` | `1.4873` | `39.72 tok/s` | `1.93x` |
| `MixMoE 25/75` (`1-tok` greedy decode) | `2.50 b/w` | `12.67 GiB` | `1.3990` | `46.41..47.15 tok/s` | `2.29x` |
| `MixMoE v0.4.0 + SpecMoE` (open-ended Dijkstra, 0% overlap, lossless) | `2.50 b/w` | `13.15 GiB` | `1.3990` | `98.5 tok/s` (`exact=True`) | `4.77x` |
| `MixMoE v0.4.0 + SpecMoE` (Python LRU refactoring, `K=11`, lossless) | `2.50 b/w` | `13.19 GiB` | `1.3990` | `186.89 tok/s` (`exact=True`) | `9.06x` |

## Code structure

- `src/mixmoe/config.py`: `MixMoEConfig`, `ExpertImportanceProvider` (for live `ExpertFlow` LFU counters), and `HotMaskBudgetProvider` (for `SpecMoE` residency bonuses).
- `src/mixmoe/importance.py`: Gate-norm proxy (`compute_proxy_importance`), online router-mass tracker (`ExpertMassTracker`), and global tier allocator (`allocate_mixed_precision_tiers`).
- `src/mixmoe/mlx_metal_kernel.py` and `src/mixmoe/mlx_mix_moe.py`: Inline Quad-Coalesced Metal shaders, `MixSwitchGLU`, `patch_any_moe_for_mixmoe`, and streaming shard-by-shard `load_mlx_moe_as_mixmoe`.
- `src/mixmoe/triton_mix_moe.py` and `src/mixmoe/vllm_plugin.py`: Tensor-Core Bitmask-Coalesced Triton MoE FFN (`triton_mix_moe_ffn`) and zero-fork `VLLM_PLUGINS=mixmoe` hook.

## Quick start

```bash
pip install mixmoe-runtime==0.4.0

# Run unit tests (43/43 passing)
PYTHONPATH=src pytest -q

# Streaming load an MLX MoE checkpoint at 2.50 b/w (25% 4-bit hot / 75% 2-bit cold)
PYTHONPATH=src python3 experiments/exp1_m5_mixmoe_bench.py

# Run CUDA Graph Fused Triton MoE FFN benchmark on an NVIDIA GPU
PYTHONPATH=src python3 experiments/exp4_cuda_full_moe_ffn.py
```

## License

Apache-2.0
