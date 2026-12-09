"""Single-Pass Fused Mixed-Precision (4-bit Hot / 2-bit Cold) Metal Shaders for Apple Silicon (MLX).

Two hand-tuned MSL kernels:
1. `mixmoe_fused_w13_swiglu_gs64`: Computes fused gate+up (`w13`) across 4-bit hot / 2-bit cold
   banks AND applies `silu(gate) * up` in registers before writing `[num_slots, inter_dim]`.
   Eliminates both the 2-pass `gather_qmm` overhead AND the separate `SwiGLU` launch.
2. `mixmoe_fused_qmv_gs64`: Computes `w2` (`down_proj`) in a single Metal launch across 4-bit hot
   and 2-bit cold banks with vectorized 4-wide loads and `simd_sum` reductions.
"""
from __future__ import annotations

import mlx.core as mx

# Fused w13 + SwiGLU kernel:
# Grid: x = ceil(inter_dim / 4) * 128 threads, y = num_slots.
# Each of the 4 SIMD groups in a threadgroup computes ONE output channel `n` of BOTH
# `gate` (row `n`) and `up` (row `n + inter_dim`), sharing `x_row` in L1/registers,
# then writes `silu(gate) * up` directly!
_MIX_W13_SWIGLU_GS64_SOURCE = r"""
    uint32_t slot_idx = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t inter_dim = params[0];
    uint32_t K = params[1];
    uint32_t TOP_K = params[2];
    uint32_t HAS_SCORES = params[3];
    uint32_t n = tg_n * 4u + simd_id;
    if (n >= inter_dim) return;

    if (HAS_SCORES != 0u && (float)scores[slot_idx] == 0.0f) {
        if (lane == 0u) {
            out[(size_t)slot_idx * (size_t)inter_dim + (size_t)n] = (T)0.0f;
        }
        return;
    }

    uint32_t N2 = inter_dim * 2u;
    uint32_t tok_idx = slot_idx / TOP_K;
    uint32_t expert_id = expert_ids[slot_idx];
    uint32_t is_hot = is_hot_lut[expert_id];
    uint32_t local_e = slot_lut[expert_id];

    uint32_t n_groups = K >> 6;
    const device T* x_row = x + (size_t)tok_idx * (size_t)K;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if (is_hot != 0u) {
        uint32_t k_words = K >> 3;
        size_t base_e = (size_t)local_e * (size_t)N2;
        const device uint32_t* wg = hot_w + (base_e + (size_t)n) * (size_t)k_words;
        const device uint32_t* wu = hot_w + (base_e + (size_t)(n + inter_dim)) * (size_t)k_words;
        const device S* sg = hot_s + (base_e + (size_t)n) * (size_t)n_groups;
        const device S* bg = hot_b + (base_e + (size_t)n) * (size_t)n_groups;
        const device S* su = hot_s + (base_e + (size_t)(n + inter_dim)) * (size_t)n_groups;
        const device S* bu = hot_b + (base_e + (size_t)(n + inter_dim)) * (size_t)n_groups;

        for (uint32_t w_i = lane; w_i < k_words; w_i += 32u) {
            uint32_t pg = wg[w_i];
            uint32_t pu = wu[w_i];
            uint32_t g = w_i >> 3;
            uint32_t k0 = w_i << 3;

            float x0 = (float)x_row[k0 + 0u]; float x1 = (float)x_row[k0 + 1u];
            float x2 = (float)x_row[k0 + 2u]; float x3 = (float)x_row[k0 + 3u];
            float x4 = (float)x_row[k0 + 4u]; float x5 = (float)x_row[k0 + 5u];
            float x6 = (float)x_row[k0 + 6u]; float x7 = (float)x_row[k0 + 7u];
            float xsum = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);

            float dg = fma((float)(pg & 0xFu), x0,
                       fma((float)((pg >> 4u) & 0xFu), x1,
                       fma((float)((pg >> 8u) & 0xFu), x2,
                       fma((float)((pg >> 12u) & 0xFu), x3,
                       fma((float)((pg >> 16u) & 0xFu), x4,
                       fma((float)((pg >> 20u) & 0xFu), x5,
                       fma((float)((pg >> 24u) & 0xFu), x6,
                           (float)((pg >> 28u) & 0xFu) * x7)))))));

            float du = fma((float)(pu & 0xFu), x0,
                       fma((float)((pu >> 4u) & 0xFu), x1,
                       fma((float)((pu >> 8u) & 0xFu), x2,
                       fma((float)((pu >> 12u) & 0xFu), x3,
                       fma((float)((pu >> 16u) & 0xFu), x4,
                       fma((float)((pu >> 20u) & 0xFu), x5,
                       fma((float)((pu >> 24u) & 0xFu), x6,
                           (float)((pu >> 28u) & 0xFu) * x7)))))));

            acc_g = fma(dg, (float)sg[g], fma(xsum, (float)bg[g], acc_g));
            acc_u = fma(du, (float)su[g], fma(xsum, (float)bu[g], acc_u));
        }
    } else {
        uint32_t k_words = K >> 4;
        size_t base_e = (size_t)local_e * (size_t)N2;
        const device uint32_t* wg = cold_w + (base_e + (size_t)n) * (size_t)k_words;
        const device uint32_t* wu = cold_w + (base_e + (size_t)(n + inter_dim)) * (size_t)k_words;
        const device S* sg = cold_s + (base_e + (size_t)n) * (size_t)n_groups;
        const device S* bg = cold_b + (base_e + (size_t)n) * (size_t)n_groups;
        const device S* su = cold_s + (base_e + (size_t)(n + inter_dim)) * (size_t)n_groups;
        const device S* bu = cold_b + (base_e + (size_t)(n + inter_dim)) * (size_t)n_groups;

        for (uint32_t w_i = lane; w_i < k_words; w_i += 32u) {
            uint32_t pg = wg[w_i];
            uint32_t pu = wu[w_i];
            uint32_t g = w_i >> 2;
            uint32_t k0 = w_i << 4;

            float dg = 0.0f;
            float du = 0.0f;
            float xsum = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                float xv = (float)x_row[k0 + j];
                dg = fma((float)((pg >> (j * 2u)) & 0x3u), xv, dg);
                du = fma((float)((pu >> (j * 2u)) & 0x3u), xv, du);
                xsum += xv;
            }
            acc_g = fma(dg, (float)sg[g], fma(xsum, (float)bg[g], acc_g));
            acc_u = fma(du, (float)su[g], fma(xsum, (float)bu[g], acc_u));
        }
    }

    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0u) {
        float silu_g = acc_g / (1.0f + exp(-acc_g));
        out[(size_t)slot_idx * (size_t)inter_dim + (size_t)n] = (T)(silu_g * acc_u);
    }
"""

# Single-pass w2 (`down_proj`) kernel computing 2 output rows per SIMD group to halve `x` reads
_MIX_QMV_GS64_SOURCE = r"""
    uint32_t slot_idx = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t N = params[0];
    uint32_t K = params[1];
    uint32_t STRIDE_DIV = params[2];
    uint32_t n0 = (tg_n * 4u + simd_id) * 2u;
    if (n0 >= N) return;
    bool has_n1 = (n0 + 1u) < N;

    uint32_t tok_idx = slot_idx / STRIDE_DIV;
    uint32_t expert_id = expert_ids[slot_idx];
    uint32_t is_hot = is_hot_lut[expert_id];
    uint32_t local_e = slot_lut[expert_id];

    uint32_t n_groups = K >> 6;
    const device T* x_row = x + (size_t)tok_idx * (size_t)K;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (is_hot != 0u) {
        uint32_t k_words = K >> 3;
        size_t base_e = (size_t)local_e * (size_t)N;
        const device uint32_t* w0 = hot_w + (base_e + (size_t)n0) * (size_t)k_words;
        const device S* s0 = hot_s + (base_e + (size_t)n0) * (size_t)n_groups;
        const device S* b0 = hot_b + (base_e + (size_t)n0) * (size_t)n_groups;
        const device uint32_t* w1 = has_n1 ? (w0 + k_words) : w0;
        const device S* s1 = has_n1 ? (s0 + n_groups) : s0;
        const device S* b1 = has_n1 ? (b0 + n_groups) : b0;

        for (uint32_t w_i = lane; w_i < k_words; w_i += 32u) {
            uint32_t p0 = w0[w_i];
            uint32_t p1 = w1[w_i];
            uint32_t g = w_i >> 3;
            uint32_t k0 = w_i << 3;

            float x0 = (float)x_row[k0 + 0u]; float x1 = (float)x_row[k0 + 1u];
            float x2 = (float)x_row[k0 + 2u]; float x3 = (float)x_row[k0 + 3u];
            float x4 = (float)x_row[k0 + 4u]; float x5 = (float)x_row[k0 + 5u];
            float x6 = (float)x_row[k0 + 6u]; float x7 = (float)x_row[k0 + 7u];
            float xsum = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);

            float d0 = fma((float)(p0 & 0xFu), x0,
                       fma((float)((p0 >> 4u) & 0xFu), x1,
                       fma((float)((p0 >> 8u) & 0xFu), x2,
                       fma((float)((p0 >> 12u) & 0xFu), x3,
                       fma((float)((p0 >> 16u) & 0xFu), x4,
                       fma((float)((p0 >> 20u) & 0xFu), x5,
                       fma((float)((p0 >> 24u) & 0xFu), x6,
                           (float)((p0 >> 28u) & 0xFu) * x7)))))));

            float d1 = fma((float)(p1 & 0xFu), x0,
                       fma((float)((p1 >> 4u) & 0xFu), x1,
                       fma((float)((p1 >> 8u) & 0xFu), x2,
                       fma((float)((p1 >> 12u) & 0xFu), x3,
                       fma((float)((p1 >> 16u) & 0xFu), x4,
                       fma((float)((p1 >> 20u) & 0xFu), x5,
                       fma((float)((p1 >> 24u) & 0xFu), x6,
                           (float)((p1 >> 28u) & 0xFu) * x7)))))));

            acc0 = fma(d0, (float)s0[g], fma(xsum, (float)b0[g], acc0));
            acc1 = fma(d1, (float)s1[g], fma(xsum, (float)b1[g], acc1));
        }
    } else {
        uint32_t k_words = K >> 4;
        size_t base_e = (size_t)local_e * (size_t)N;
        const device uint32_t* w0 = cold_w + (base_e + (size_t)n0) * (size_t)k_words;
        const device S* s0 = cold_s + (base_e + (size_t)n0) * (size_t)n_groups;
        const device S* b0 = cold_b + (base_e + (size_t)n0) * (size_t)n_groups;
        const device uint32_t* w1 = has_n1 ? (w0 + k_words) : w0;
        const device S* s1 = has_n1 ? (s0 + n_groups) : s0;
        const device S* b1 = has_n1 ? (b0 + n_groups) : b0;

        for (uint32_t w_i = lane; w_i < k_words; w_i += 32u) {
            uint32_t p0 = w0[w_i];
            uint32_t p1 = w1[w_i];
            uint32_t g = w_i >> 2;
            uint32_t k0 = w_i << 4;

            float d0 = 0.0f;
            float d1 = 0.0f;
            float xsum = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                float xv = (float)x_row[k0 + j];
                d0 = fma((float)((p0 >> (j * 2u)) & 0x3u), xv, d0);
                d1 = fma((float)((p1 >> (j * 2u)) & 0x3u), xv, d1);
                xsum += xv;
            }
            acc0 = fma(d0, (float)s0[g], fma(xsum, (float)b0[g], acc0));
            acc1 = fma(d1, (float)s1[g], fma(xsum, (float)b1[g], acc1));
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        size_t out_base = (size_t)slot_idx * (size_t)N + (size_t)n0;
        out[out_base] = (T)acc0;
        if (has_n1) {
            out[out_base + 1u] = (T)acc1;
        }
    }
"""

# Fused w2 + weighted top-k reduction (ZERO atomics, ZERO [M, TOP_K, H] DRAM buffer!):
# Grid: x = ceil(N / 8) * 128 threads, y = M (one row of threadgroups per token).
# Loops over all TOP_K experts in registers and writes final reduced `out[tok_idx, n]` directly.
_MIX_W2_REDUCE_GS64_SOURCE = r"""
    uint32_t tok_idx = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t N = params[0];
    uint32_t K = params[1];
    uint32_t TOP_K = params[2];
    uint32_t n0 = (tg_n * 4u + simd_id) * 2u;
    if (n0 >= N) return;
    bool has_n1 = (n0 + 1u) < N;

    uint32_t n_groups = K >> 6;
    uint32_t k_words4 = K >> 3;
    uint32_t k_words2 = K >> 4;

    float total0 = 0.0f;
    float total1 = 0.0f;

    for (uint32_t s = 0u; s < TOP_K; ++s) {
        uint32_t slot_idx = tok_idx * TOP_K + s;
        float sc_w = (float)scores[slot_idx];
        if (sc_w == 0.0f) continue;

        uint32_t expert_id = expert_ids[slot_idx];
        uint32_t is_hot = is_hot_lut[expert_id];
        uint32_t local_e = slot_lut[expert_id];
        const device T* x_row = act + (size_t)slot_idx * (size_t)K;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (is_hot != 0u) {
            size_t base_e = (size_t)local_e * (size_t)N;
            const device uint32_t* w0 = hot_w + (base_e + (size_t)n0) * (size_t)k_words4;
            const device S* s0 = hot_s + (base_e + (size_t)n0) * (size_t)n_groups;
            const device S* b0 = hot_b + (base_e + (size_t)n0) * (size_t)n_groups;
            const device uint32_t* w1 = has_n1 ? (w0 + k_words4) : w0;
            const device S* s1 = has_n1 ? (s0 + n_groups) : s0;
            const device S* b1 = has_n1 ? (b0 + n_groups) : b0;

            for (uint32_t w_i = lane; w_i < k_words4; w_i += 32u) {
                uint32_t p0 = w0[w_i];
                uint32_t p1 = w1[w_i];
                uint32_t g = w_i >> 3;
                uint32_t k0 = w_i << 3;

                float x0 = (float)x_row[k0 + 0u]; float x1 = (float)x_row[k0 + 1u];
                float x2 = (float)x_row[k0 + 2u]; float x3 = (float)x_row[k0 + 3u];
                float x4 = (float)x_row[k0 + 4u]; float x5 = (float)x_row[k0 + 5u];
                float x6 = (float)x_row[k0 + 6u]; float x7 = (float)x_row[k0 + 7u];
                float xsum = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);

                float d0 = fma((float)(p0 & 0xFu), x0,
                           fma((float)((p0 >> 4u) & 0xFu), x1,
                           fma((float)((p0 >> 8u) & 0xFu), x2,
                           fma((float)((p0 >> 12u) & 0xFu), x3,
                           fma((float)((p0 >> 16u) & 0xFu), x4,
                           fma((float)((p0 >> 20u) & 0xFu), x5,
                           fma((float)((p0 >> 24u) & 0xFu), x6,
                               (float)((p0 >> 28u) & 0xFu) * x7)))))));

                float d1 = fma((float)(p1 & 0xFu), x0,
                           fma((float)((p1 >> 4u) & 0xFu), x1,
                           fma((float)((p1 >> 8u) & 0xFu), x2,
                           fma((float)((p1 >> 12u) & 0xFu), x3,
                           fma((float)((p1 >> 16u) & 0xFu), x4,
                           fma((float)((p1 >> 20u) & 0xFu), x5,
                           fma((float)((p1 >> 24u) & 0xFu), x6,
                               (float)((p1 >> 28u) & 0xFu) * x7)))))));

                acc0 = fma(d0, (float)s0[g], fma(xsum, (float)b0[g], acc0));
                acc1 = fma(d1, (float)s1[g], fma(xsum, (float)b1[g], acc1));
            }
        } else {
            size_t base_e = (size_t)local_e * (size_t)N;
            const device uint32_t* w0 = cold_w + (base_e + (size_t)n0) * (size_t)k_words2;
            const device S* s0 = cold_s + (base_e + (size_t)n0) * (size_t)n_groups;
            const device S* b0 = cold_b + (base_e + (size_t)n0) * (size_t)n_groups;
            const device uint32_t* w1 = has_n1 ? (w0 + k_words2) : w0;
            const device S* s1 = has_n1 ? (s0 + n_groups) : s0;
            const device S* b1 = has_n1 ? (b0 + n_groups) : b0;

            for (uint32_t w_i = lane; w_i < k_words2; w_i += 32u) {
                uint32_t p0 = w0[w_i];
                uint32_t p1 = w1[w_i];
                uint32_t g = w_i >> 2;
                uint32_t k0 = w_i << 4;

                float d0 = 0.0f;
                float d1 = 0.0f;
                float xsum = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    float xv = (float)x_row[k0 + j];
                    d0 = fma((float)((p0 >> (j * 2u)) & 0x3u), xv, d0);
                    d1 = fma((float)((p1 >> (j * 2u)) & 0x3u), xv, d1);
                    xsum += xv;
                }
                acc0 = fma(d0, (float)s0[g], fma(xsum, (float)b0[g], acc0));
                acc1 = fma(d1, (float)s1[g], fma(xsum, (float)b1[g], acc1));
            }
        }
        total0 = fma(acc0, sc_w, total0);
        total1 = fma(acc1, sc_w, total1);
    }

    total0 = simd_sum(total0);
    total1 = simd_sum(total1);
    if (lane == 0u) {
        size_t out_base = (size_t)tok_idx * (size_t)N + (size_t)n0;
        out[out_base] = (T)total0;
        if (has_n1) {
            out[out_base + 1u] = (T)total1;
        }
    }
"""

_KERNEL_CACHE: dict[str, object] = {}


def _get_w13_swiglu_kernel() -> object:
    if "w13_swiglu_v2" not in _KERNEL_CACHE:
        _KERNEL_CACHE["w13_swiglu_v2"] = mx.fast.metal_kernel(
            name="mixmoe_fused_w13_swiglu_v2_gs64",
            input_names=[
                "x",
                "expert_ids",
                "scores",
                "is_hot_lut",
                "slot_lut",
                "hot_w",
                "hot_s",
                "hot_b",
                "cold_w",
                "cold_s",
                "cold_b",
                "params",
            ],
            output_names=["out"],
            source=_MIX_W13_SWIGLU_GS64_SOURCE,
        )
    return _KERNEL_CACHE["w13_swiglu_v2"]


def _get_mix_qmv_kernel() -> object:
    if "qmv2" not in _KERNEL_CACHE:
        _KERNEL_CACHE["qmv2"] = mx.fast.metal_kernel(
            name="mixmoe_fused_qmv2_gs64",
            input_names=[
                "x",
                "expert_ids",
                "is_hot_lut",
                "slot_lut",
                "hot_w",
                "hot_s",
                "hot_b",
                "cold_w",
                "cold_s",
                "cold_b",
                "params",
            ],
            output_names=["out"],
            source=_MIX_QMV_GS64_SOURCE,
        )
    return _KERNEL_CACHE["qmv2"]


def metal_mix_w13_swiglu_gs64(
    x: mx.array,
    expert_ids: mx.array,
    is_hot_lut: mx.array,
    slot_lut: mx.array,
    hot_w: mx.array,
    hot_s: mx.array,
    hot_b: mx.array,
    cold_w: mx.array,
    cold_s: mx.array,
    cold_b: mx.array,
    inter_dim: int,
    in_dim: int,
    *,
    scores: mx.array | None = None,
) -> mx.array:
    """Single-pass Metal fused w13 + SwiGLU returning `[..., TOP_K, inter_dim]`, skipping zero-score slots."""
    orig_prefix = expert_ids.shape[:-1]
    top_k = int(expert_ids.shape[-1])
    x_2d = x.reshape(-1, in_dim)
    e_flat = expert_ids.reshape(-1).astype(mx.uint32)
    num_slots = int(e_flat.shape[0])
    has_sc = 1 if scores is not None else 0
    sc_flat = scores.reshape(-1).astype(x.dtype) if scores is not None else mx.ones((1,), dtype=x.dtype)

    n_tg = (inter_dim + 3) // 4
    params = mx.array([inter_dim, in_dim, top_k, has_sc], dtype=mx.uint32)
    kern = _get_w13_swiglu_kernel()
    (out_flat,) = kern(
        inputs=[
            x_2d,
            e_flat,
            sc_flat,
            is_hot_lut,
            slot_lut,
            hot_w,
            hot_s,
            hot_b,
            cold_w,
            cold_s,
            cold_b,
            params,
        ],
        template=[("T", x.dtype), ("S", hot_s.dtype)],
        grid=(n_tg * 128, num_slots, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(num_slots, inter_dim)],
        output_dtypes=[x.dtype],
    )
    return out_flat.reshape(*orig_prefix, top_k, inter_dim)


def _get_w2_reduce_kernel() -> object:
    if "w2_reduce" not in _KERNEL_CACHE:
        _KERNEL_CACHE["w2_reduce"] = mx.fast.metal_kernel(
            name="mixmoe_fused_w2_reduce_gs64",
            input_names=[
                "act",
                "expert_ids",
                "scores",
                "is_hot_lut",
                "slot_lut",
                "hot_w",
                "hot_s",
                "hot_b",
                "cold_w",
                "cold_s",
                "cold_b",
                "params",
            ],
            output_names=["out"],
            source=_MIX_W2_REDUCE_GS64_SOURCE,
        )
    return _KERNEL_CACHE["w2_reduce"]


def metal_mix_w2_reduce_gs64(
    act: mx.array,
    expert_ids: mx.array,
    scores: mx.array,
    is_hot_lut: mx.array,
    slot_lut: mx.array,
    hot_w: mx.array,
    hot_s: mx.array,
    hot_b: mx.array,
    cold_w: mx.array,
    cold_s: mx.array,
    cold_b: mx.array,
    out_dim: int,
    in_dim: int,
) -> mx.array:
    """Single-pass Metal fused w2 + weighted top-k sum returning `[..., out_dim]` (zero [M,K,H] buffer!)."""
    orig_prefix = expert_ids.shape[:-1]
    top_k = int(expert_ids.shape[-1])
    num_tok = 1
    for d in orig_prefix:
        num_tok *= int(d)

    act_2d = act.reshape(num_tok * top_k, in_dim)
    e_flat = expert_ids.reshape(-1).astype(mx.uint32)
    sc_flat = scores.reshape(-1).astype(act.dtype)

    n_tg = (out_dim + 7) // 8
    params = mx.array([out_dim, in_dim, top_k], dtype=mx.uint32)
    kern = _get_w2_reduce_kernel()
    (out_2d,) = kern(
        inputs=[
            act_2d,
            e_flat,
            sc_flat,
            is_hot_lut,
            slot_lut,
            hot_w,
            hot_s,
            hot_b,
            cold_w,
            cold_s,
            cold_b,
            params,
        ],
        template=[("T", act.dtype), ("S", hot_s.dtype)],
        grid=(n_tg * 128, num_tok, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(num_tok, out_dim)],
        output_dtypes=[act.dtype],
    )
    return out_2d.reshape(*orig_prefix, out_dim)


def metal_mix_qmv_gs64(
    x: mx.array,
    expert_ids: mx.array,
    is_hot_lut: mx.array,
    slot_lut: mx.array,
    hot_w: mx.array,
    hot_s: mx.array,
    hot_b: mx.array,
    cold_w: mx.array,
    cold_s: mx.array,
    cold_b: mx.array,
    out_dim: int,
    in_dim: int,
    *,
    x_stride_div: int | None = None,
) -> mx.array:
    """Single-pass Metal 4-bit/2-bit mixed-precision matvec (2 rows/SIMD) for `x: [..., K]`."""
    orig_prefix = expert_ids.shape[:-1]
    top_k = int(expert_ids.shape[-1])
    stride_div = top_k if x_stride_div is None else int(x_stride_div)
    x_2d = x.reshape(-1, in_dim)
    e_flat = expert_ids.reshape(-1).astype(mx.uint32)
    num_slots = int(e_flat.shape[0])

    n_tg = (out_dim + 7) // 8
    params = mx.array([out_dim, in_dim, stride_div], dtype=mx.uint32)
    kern = _get_mix_qmv_kernel()
    (out_flat,) = kern(
        inputs=[
            x_2d,
            e_flat,
            is_hot_lut,
            slot_lut,
            hot_w,
            hot_s,
            hot_b,
            cold_w,
            cold_s,
            cold_b,
            params,
        ],
        template=[("T", x.dtype), ("S", hot_s.dtype)],
        grid=(n_tg * 128, num_slots, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(num_slots, out_dim)],
        output_dtypes=[x.dtype],
    )
    return out_flat.reshape(*orig_prefix, top_k, out_dim)
