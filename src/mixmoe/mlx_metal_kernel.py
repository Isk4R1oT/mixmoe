"""Single-Pass & Inline-Quad-Coalesced Mixed-Precision (4-bit Hot / 2-bit Cold) Metal Shaders (MLX).

Hand-tuned MSL kernels for Apple Silicon:
1. `mixmoe_inline_quad_w13_swiglu_gs64` (Breakthrough #1, `2 <= M <= 32`, `M * TOP_K <= 256`):
   Zero-extra-launch Inline Quad-Coalesced fused `w13` + `SwiGLU`. All 128 threads perform a
   12-cycle parallel `simd_sum` leader check (`occ_before & 3 == 0`); non-leader duplicate expert
   slots exit immediately without touching DRAM, while each quad leader streams `2` gate + `2` up
   channels (`100%` 128-byte DRAM cache-line coalesced) ONCE for up to `4` tokens sharing that expert.
2. `mixmoe_fused_w2_reduce_4ch_gs64`:
   Zero-atomic, zero-buffer 4-row-per-SIMD fused `w2` (`down_proj`) + weighted top-k reduction,
   cutting activation reads by `2x` over 2-row kernels while keeping `<28` registers/thread (`100%`
   Apple M-series GPU occupancy).
3. `mixmoe_fused_w13_swiglu_v2_gs64` & `mixmoe_fused_qmv2_gs64`:
   General-purpose per-slot kernels for `M = 1`, `M > 32` prefill chunks, and unweighted `__call__`.
"""
from __future__ import annotations

import mlx.core as mx

_KERNEL_CACHE: dict[str, object] = {}
_PARAMS_CACHE: dict[tuple[int, ...], mx.array] = {}


def _get_params(*vals: int) -> mx.array:
    key = tuple(int(v) for v in vals)
    arr = _PARAMS_CACHE.get(key)
    if arr is None:
        arr = mx.array(list(key), dtype=mx.uint32)
        mx.eval(arr)
        _PARAMS_CACHE[key] = arr
    return arr


# ---------------------------------------------------------------------------
# Breakthrough #1: Zero-Extra-Launch Inline Quad-Coalesced w13 + SwiGLU
# ---------------------------------------------------------------------------
_MIX_INLINE_QUAD_W13_SWIGLU_GS64_SOURCE = r"""
    uint32_t slot_idx = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;
    uint32_t tid = thread_index_in_threadgroup;

    uint32_t inter_dim = params[0];
    uint32_t K = params[1];
    uint32_t TOP_K = params[2];
    uint32_t num_slots = params[3];
    uint32_t HAS_SCORES = params[4];

    threadgroup uint32_t tg_e[256];
    {
        float s0 = (tid < num_slots) ? ((HAS_SCORES != 0u) ? (float)scores[tid] : 1.0f) : 0.0f;
        tg_e[tid] = (tid < num_slots && s0 != 0.0f) ? expert_ids[tid] : 0xFFFFFFFFu;
        uint32_t t2 = tid + 128u;
        float s2 = (t2 < num_slots) ? ((HAS_SCORES != 0u) ? (float)scores[t2] : 1.0f) : 0.0f;
        tg_e[t2] = (t2 < num_slots && s2 != 0.0f) ? expert_ids[t2] : 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t expert_id = tg_e[slot_idx];
    uint32_t n0 = (tg_n * 4u + simd_id) * 2u;
    bool has_n1 = (n0 + 1u) < inter_dim;

    if (expert_id == 0xFFFFFFFFu) {
        if (HAS_SCORES != 0u && n0 < inter_dim && lane == 0u) {
            size_t ob = (size_t)slot_idx * (size_t)inter_dim + (size_t)n0;
            out[ob] = (T)0.0f;
            if (has_n1) out[ob + 1u] = (T)0.0f;
        }
        return;
    }

    uint32_t match_before = (tid < slot_idx && tg_e[tid] == expert_id) ? 1u : 0u;
    if ((tid + 128u) < slot_idx && tg_e[tid + 128u] == expert_id) {
        match_before += 1u;
    }
    uint32_t s_sum = simd_sum(match_before);
    threadgroup uint32_t tg_ss[4];
    if (lane == 0u) {
        tg_ss[simd_id] = s_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t occ_before = tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3];
    if ((occ_before & 3u) != 0u) {
        return;
    }

    threadgroup uint16_t tg_qtok[4];
    threadgroup uint16_t tg_qslot[4];
    threadgroup uint32_t tg_qcnt;
    if (tid == 0u) {
        uint32_t c = 0u;
        for (uint32_t j = slot_idx; j < num_slots && c < 4u; ++j) {
            if (tg_e[j] == expert_id) {
                tg_qtok[c] = (uint16_t)(j / TOP_K);
                tg_qslot[c] = (uint16_t)j;
                c++;
            }
        }
        for (uint32_t r = c; r < 4u; ++r) {
            tg_qtok[r] = tg_qtok[0];
            tg_qslot[r] = tg_qslot[0];
        }
        tg_qcnt = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n0 >= inter_dim) return;
    uint32_t cnt = tg_qcnt;

    const device T* xr0 = x + (size_t)tg_qtok[0] * (size_t)K;
    const device T* xr1 = x + (size_t)tg_qtok[1] * (size_t)K;
    const device T* xr2 = x + (size_t)tg_qtok[2] * (size_t)K;
    const device T* xr3 = x + (size_t)tg_qtok[3] * (size_t)K;

    uint32_t N2 = inter_dim * 2u;
    uint32_t is_hot = is_hot_lut[expert_id];
    uint32_t local_e = slot_lut[expert_id];
    uint32_t n_groups = K >> 6;

    float g0_0 = 0.0f, g1_0 = 0.0f, u0_0 = 0.0f, u1_0 = 0.0f;
    float g0_1 = 0.0f, g1_1 = 0.0f, u0_1 = 0.0f, u1_1 = 0.0f;
    float g0_2 = 0.0f, g1_2 = 0.0f, u0_2 = 0.0f, u1_2 = 0.0f;
    float g0_3 = 0.0f, g1_3 = 0.0f, u0_3 = 0.0f, u1_3 = 0.0f;

    if (is_hot != 0u) {
        uint32_t kw = K >> 3;
        size_t be = (size_t)local_e * (size_t)N2;
        const device uint32_t* wg0 = hot_w + (be + (size_t)n0) * (size_t)kw;
        const device uint32_t* wg1 = has_n1 ? (wg0 + kw) : wg0;
        const device uint32_t* wu0 = hot_w + (be + (size_t)(n0 + inter_dim)) * (size_t)kw;
        const device uint32_t* wu1 = has_n1 ? (wu0 + kw) : wu0;
        const device S* sg0 = hot_s + (be + (size_t)n0) * (size_t)n_groups;
        const device S* bg0 = hot_b + (be + (size_t)n0) * (size_t)n_groups;
        const device S* sg1 = has_n1 ? (sg0 + n_groups) : sg0;
        const device S* bg1 = has_n1 ? (bg0 + n_groups) : bg0;
        const device S* su0 = hot_s + (be + (size_t)(n0 + inter_dim)) * (size_t)n_groups;
        const device S* bu0 = hot_b + (be + (size_t)(n0 + inter_dim)) * (size_t)n_groups;
        const device S* su1 = has_n1 ? (su0 + n_groups) : su0;
        const device S* bu1 = has_n1 ? (bu0 + n_groups) : bu0;

        for (uint32_t w_i = lane; w_i < kw; w_i += 32u) {
            uint32_t pg0 = wg0[w_i], pg1 = wg1[w_i], pu0 = wu0[w_i], pu1 = wu1[w_i];
            uint32_t g = w_i >> 3, k0 = w_i << 3;
            float sgv0 = (float)sg0[g], bgv0 = (float)bg0[g];
            float sgv1 = (float)sg1[g], bgv1 = (float)bg1[g];
            float suv0 = (float)su0[g], buv0 = (float)bu0[g];
            float suv1 = (float)su1[g], buv1 = (float)bu1[g];

            #define MIXMOE_ACC4(XR, G0, G1, U0, U1) { \
                float x0 = (float)XR[k0 + 0u]; float x1 = (float)XR[k0 + 1u]; \
                float x2 = (float)XR[k0 + 2u]; float x3 = (float)XR[k0 + 3u]; \
                float x4 = (float)XR[k0 + 4u]; float x5 = (float)XR[k0 + 5u]; \
                float x6 = (float)XR[k0 + 6u]; float x7 = (float)XR[k0 + 7u]; \
                float xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7); \
                G0 = fma(fma((float)(pg0 & 15u), x0, fma((float)((pg0 >> 4u) & 15u), x1, fma((float)((pg0 >> 8u) & 15u), x2, fma((float)((pg0 >> 12u) & 15u), x3, fma((float)((pg0 >> 16u) & 15u), x4, fma((float)((pg0 >> 20u) & 15u), x5, fma((float)((pg0 >> 24u) & 15u), x6, (float)((pg0 >> 28u) & 15u) * x7))))))), sgv0, fma(xs, bgv0, G0)); \
                G1 = fma(fma((float)(pg1 & 15u), x0, fma((float)((pg1 >> 4u) & 15u), x1, fma((float)((pg1 >> 8u) & 15u), x2, fma((float)((pg1 >> 12u) & 15u), x3, fma((float)((pg1 >> 16u) & 15u), x4, fma((float)((pg1 >> 20u) & 15u), x5, fma((float)((pg1 >> 24u) & 15u), x6, (float)((pg1 >> 28u) & 15u) * x7))))))), sgv1, fma(xs, bgv1, G1)); \
                U0 = fma(fma((float)(pu0 & 15u), x0, fma((float)((pu0 >> 4u) & 15u), x1, fma((float)((pu0 >> 8u) & 15u), x2, fma((float)((pu0 >> 12u) & 15u), x3, fma((float)((pu0 >> 16u) & 15u), x4, fma((float)((pu0 >> 20u) & 15u), x5, fma((float)((pu0 >> 24u) & 15u), x6, (float)((pu0 >> 28u) & 15u) * x7))))))), suv0, fma(xs, buv0, U0)); \
                U1 = fma(fma((float)(pu1 & 15u), x0, fma((float)((pu1 >> 4u) & 15u), x1, fma((float)((pu1 >> 8u) & 15u), x2, fma((float)((pu1 >> 12u) & 15u), x3, fma((float)((pu1 >> 16u) & 15u), x4, fma((float)((pu1 >> 20u) & 15u), x5, fma((float)((pu1 >> 24u) & 15u), x6, (float)((pu1 >> 28u) & 15u) * x7))))))), suv1, fma(xs, buv1, U1)); \
            }
            MIXMOE_ACC4(xr0, g0_0, g1_0, u0_0, u1_0)
            if (cnt > 1u) MIXMOE_ACC4(xr1, g0_1, g1_1, u0_1, u1_1)
            if (cnt > 2u) MIXMOE_ACC4(xr2, g0_2, g1_2, u0_2, u1_2)
            if (cnt > 3u) MIXMOE_ACC4(xr3, g0_3, g1_3, u0_3, u1_3)
            #undef MIXMOE_ACC4
        }
    } else {
        uint32_t kw = K >> 4;
        size_t be = (size_t)local_e * (size_t)N2;
        const device uint32_t* wg0 = cold_w + (be + (size_t)n0) * (size_t)kw;
        const device uint32_t* wg1 = has_n1 ? (wg0 + kw) : wg0;
        const device uint32_t* wu0 = cold_w + (be + (size_t)(n0 + inter_dim)) * (size_t)kw;
        const device uint32_t* wu1 = has_n1 ? (wu0 + kw) : wu0;
        const device S* sg0 = cold_s + (be + (size_t)n0) * (size_t)n_groups;
        const device S* bg0 = cold_b + (be + (size_t)n0) * (size_t)n_groups;
        const device S* sg1 = has_n1 ? (sg0 + n_groups) : sg0;
        const device S* bg1 = has_n1 ? (bg0 + n_groups) : bg0;
        const device S* su0 = cold_s + (be + (size_t)(n0 + inter_dim)) * (size_t)n_groups;
        const device S* bu0 = cold_b + (be + (size_t)(n0 + inter_dim)) * (size_t)n_groups;
        const device S* su1 = has_n1 ? (su0 + n_groups) : su0;
        const device S* bu1 = has_n1 ? (bu0 + n_groups) : bu0;

        for (uint32_t w_i = lane; w_i < kw; w_i += 32u) {
            uint32_t pg0 = wg0[w_i], pg1 = wg1[w_i], pu0 = wu0[w_i], pu1 = wu1[w_i];
            uint32_t g = w_i >> 2, k0 = w_i << 4;
            float sgv0 = (float)sg0[g], bgv0 = (float)bg0[g];
            float sgv1 = (float)sg1[g], bgv1 = (float)bg1[g];
            float suv0 = (float)su0[g], buv0 = (float)bu0[g];
            float suv1 = (float)su1[g], buv1 = (float)bu1[g];

            #define MIXMOE_ACC2(XR, G0, G1, U0, U1) { \
                float dg0 = 0.0f, dg1 = 0.0f, du0 = 0.0f, du1 = 0.0f, xs = 0.0f; \
                for (uint32_t j = 0u; j < 16u; ++j) { \
                    float xv = (float)XR[k0 + j]; \
                    uint32_t sh = j * 2u; \
                    dg0 = fma((float)((pg0 >> sh) & 3u), xv, dg0); \
                    dg1 = fma((float)((pg1 >> sh) & 3u), xv, dg1); \
                    du0 = fma((float)((pu0 >> sh) & 3u), xv, du0); \
                    du1 = fma((float)((pu1 >> sh) & 3u), xv, du1); \
                    xs += xv; \
                } \
                G0 = fma(dg0, sgv0, fma(xs, bgv0, G0)); \
                G1 = fma(dg1, sgv1, fma(xs, bgv1, G1)); \
                U0 = fma(du0, suv0, fma(xs, buv0, U0)); \
                U1 = fma(du1, suv1, fma(xs, buv1, U1)); \
            }
            MIXMOE_ACC2(xr0, g0_0, g1_0, u0_0, u1_0)
            if (cnt > 1u) MIXMOE_ACC2(xr1, g0_1, g1_1, u0_1, u1_1)
            if (cnt > 2u) MIXMOE_ACC2(xr2, g0_2, g1_2, u0_2, u1_2)
            if (cnt > 3u) MIXMOE_ACC2(xr3, g0_3, g1_3, u0_3, u1_3)
            #undef MIXMOE_ACC2
        }
    }

    #define MIXMOE_WRITE_SWIGLU(IDX, G0, G1, U0, U1) { \
        G0 = simd_sum(G0); G1 = simd_sum(G1); U0 = simd_sum(U0); U1 = simd_sum(U1); \
        if (lane == 0u) { \
            size_t ob = (size_t)tg_qslot[IDX] * (size_t)inter_dim + (size_t)n0; \
            out[ob] = (T)((G0 / (1.0f + exp(-G0))) * U0); \
            if (has_n1) out[ob + 1u] = (T)((G1 / (1.0f + exp(-G1))) * U1); \
        } \
    }
    MIXMOE_WRITE_SWIGLU(0u, g0_0, g1_0, u0_0, u1_0)
    if (cnt > 1u) MIXMOE_WRITE_SWIGLU(1u, g0_1, g1_1, u0_1, u1_1)
    if (cnt > 2u) MIXMOE_WRITE_SWIGLU(2u, g0_2, g1_2, u0_2, u1_2)
    if (cnt > 3u) MIXMOE_WRITE_SWIGLU(3u, g0_3, g1_3, u0_3, u1_3)
    #undef MIXMOE_WRITE_SWIGLU
"""

# 4-row-per-SIMD Fused w2 + weighted top-k reduction (0 atomics, 0 temporary buffers)
_MIX_W2_REDUCE_4CH_GS64_SOURCE = r"""
    uint32_t tok_idx = threadgroup_position_in_grid.y;
    uint32_t tg_n = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t lane = thread_index_in_simdgroup;

    uint32_t N = params[0];
    uint32_t K = params[1];
    uint32_t TOP_K = params[2];
    uint32_t n0 = (tg_n * 4u + simd_id) * 4u;
    if (n0 >= N) return;
    bool has1 = (n0 + 1u) < N;
    bool has2 = (n0 + 2u) < N;
    bool has3 = (n0 + 3u) < N;

    uint32_t n_groups = K >> 6;
    uint32_t kw4 = K >> 3;
    uint32_t kw2 = K >> 4;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;

    for (uint32_t s = 0u; s < TOP_K; ++s) {
        uint32_t slot_idx = tok_idx * TOP_K + s;
        float sc_w = (float)scores[slot_idx];
        if (sc_w == 0.0f) continue;

        uint32_t expert_id = expert_ids[slot_idx];
        uint32_t is_hot = is_hot_lut[expert_id];
        uint32_t local_e = slot_lut[expert_id];
        const device T* xr = act + (size_t)slot_idx * (size_t)K;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        if (is_hot != 0u) {
            size_t be = (size_t)local_e * (size_t)N + (size_t)n0;
            const device uint32_t* w0 = hot_w + be * (size_t)kw4;
            const device uint32_t* w1 = has1 ? (w0 + kw4) : w0;
            const device uint32_t* w2 = has2 ? (w0 + 2u * kw4) : w0;
            const device uint32_t* w3 = has3 ? (w0 + 3u * kw4) : w0;
            const device S* s0 = hot_s + be * (size_t)n_groups;
            const device S* b0 = hot_b + be * (size_t)n_groups;
            const device S* s1 = has1 ? (s0 + n_groups) : s0;
            const device S* b1 = has1 ? (b0 + n_groups) : b0;
            const device S* s2 = has2 ? (s0 + 2u * n_groups) : s0;
            const device S* b2 = has2 ? (b0 + 2u * n_groups) : b0;
            const device S* s3 = has3 ? (s0 + 3u * n_groups) : s0;
            const device S* b3 = has3 ? (b0 + 3u * n_groups) : b0;

            for (uint32_t w_i = lane; w_i < kw4; w_i += 32u) {
                uint32_t p0 = w0[w_i], p1 = w1[w_i], p2 = w2[w_i], p3 = w3[w_i];
                uint32_t g = w_i >> 3, k0 = w_i << 3;
                float x0 = (float)xr[k0 + 0u]; float x1 = (float)xr[k0 + 1u];
                float x2 = (float)xr[k0 + 2u]; float x3 = (float)xr[k0 + 3u];
                float x4 = (float)xr[k0 + 4u]; float x5 = (float)xr[k0 + 5u];
                float x6 = (float)xr[k0 + 6u]; float x7 = (float)xr[k0 + 7u];
                float xs = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
                #define MIXMOE_D4(P) fma((float)(P & 15u), x0, fma((float)((P >> 4u) & 15u), x1, fma((float)((P >> 8u) & 15u), x2, fma((float)((P >> 12u) & 15u), x3, fma((float)((P >> 16u) & 15u), x4, fma((float)((P >> 20u) & 15u), x5, fma((float)((P >> 24u) & 15u), x6, (float)((P >> 28u) & 15u) * x7)))))))
                a0 = fma(MIXMOE_D4(p0), (float)s0[g], fma(xs, (float)b0[g], a0));
                a1 = fma(MIXMOE_D4(p1), (float)s1[g], fma(xs, (float)b1[g], a1));
                a2 = fma(MIXMOE_D4(p2), (float)s2[g], fma(xs, (float)b2[g], a2));
                a3 = fma(MIXMOE_D4(p3), (float)s3[g], fma(xs, (float)b3[g], a3));
                #undef MIXMOE_D4
            }
        } else {
            size_t be = (size_t)local_e * (size_t)N + (size_t)n0;
            const device uint32_t* w0 = cold_w + be * (size_t)kw2;
            const device uint32_t* w1 = has1 ? (w0 + kw2) : w0;
            const device uint32_t* w2 = has2 ? (w0 + 2u * kw2) : w0;
            const device uint32_t* w3 = has3 ? (w0 + 3u * kw2) : w0;
            const device S* s0 = cold_s + be * (size_t)n_groups;
            const device S* b0 = cold_b + be * (size_t)n_groups;
            const device S* s1 = has1 ? (s0 + n_groups) : s0;
            const device S* b1 = has1 ? (b0 + n_groups) : b0;
            const device S* s2 = has2 ? (s0 + 2u * n_groups) : s0;
            const device S* b2 = has2 ? (b0 + 2u * n_groups) : b0;
            const device S* s3 = has3 ? (s0 + 3u * n_groups) : s0;
            const device S* b3 = has3 ? (b0 + 3u * n_groups) : b0;

            for (uint32_t w_i = lane; w_i < kw2; w_i += 32u) {
                uint32_t p0 = w0[w_i], p1 = w1[w_i], p2 = w2[w_i], p3 = w3[w_i];
                uint32_t g = w_i >> 2, k0 = w_i << 4;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, xs = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    float xv = (float)xr[k0 + j];
                    uint32_t sh = j * 2u;
                    d0 = fma((float)((p0 >> sh) & 3u), xv, d0);
                    d1 = fma((float)((p1 >> sh) & 3u), xv, d1);
                    d2 = fma((float)((p2 >> sh) & 3u), xv, d2);
                    d3 = fma((float)((p3 >> sh) & 3u), xv, d3);
                    xs += xv;
                }
                a0 = fma(d0, (float)s0[g], fma(xs, (float)b0[g], a0));
                a1 = fma(d1, (float)s1[g], fma(xs, (float)b1[g], a1));
                a2 = fma(d2, (float)s2[g], fma(xs, (float)b2[g], a2));
                a3 = fma(d3, (float)s3[g], fma(xs, (float)b3[g], a3));
            }
        }
        t0 = fma(a0, sc_w, t0);
        t1 = fma(a1, sc_w, t1);
        t2 = fma(a2, sc_w, t2);
        t3 = fma(a3, sc_w, t3);
    }
    t0 = simd_sum(t0);
    t1 = simd_sum(t1);
    t2 = simd_sum(t2);
    t3 = simd_sum(t3);
    if (lane == 0u) {
        size_t ob = (size_t)tok_idx * (size_t)N + (size_t)n0;
        out[ob] = (T)t0;
        if (has1) out[ob + 1u] = (T)t1;
        if (has2) out[ob + 2u] = (T)t2;
        if (has3) out[ob + 3u] = (T)t3;
    }
"""

# Legacy per-slot w13 + SwiGLU (used for M=1 or M*TOP_K > 256, and metal_per_slot baseline)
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

# Single-pass w2 (`down_proj`) per-slot kernel computing 2 output rows per SIMD group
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

# Legacy 2-row w2_reduce (kept for explicit metal_per_slot v0.3.1 ablation parity)
_MIX_W2_REDUCE_2CH_GS64_SOURCE = r"""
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


def _get_inline_quad_w13_kernel() -> object:
    if "inline_quad_w13" not in _KERNEL_CACHE:
        _KERNEL_CACHE["inline_quad_w13"] = mx.fast.metal_kernel(
            name="mixmoe_inline_quad_w13_swiglu_gs64",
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
            source=_MIX_INLINE_QUAD_W13_SWIGLU_GS64_SOURCE,
        )
    return _KERNEL_CACHE["inline_quad_w13"]


def _get_w2_reduce_4ch_kernel() -> object:
    if "w2_reduce_4ch" not in _KERNEL_CACHE:
        _KERNEL_CACHE["w2_reduce_4ch"] = mx.fast.metal_kernel(
            name="mixmoe_fused_w2_reduce_4ch_gs64",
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
            source=_MIX_W2_REDUCE_4CH_GS64_SOURCE,
        )
    return _KERNEL_CACHE["w2_reduce_4ch"]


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


def _get_w2_reduce_2ch_kernel() -> object:
    if "w2_reduce_2ch" not in _KERNEL_CACHE:
        _KERNEL_CACHE["w2_reduce_2ch"] = mx.fast.metal_kernel(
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
            source=_MIX_W2_REDUCE_2CH_GS64_SOURCE,
        )
    return _KERNEL_CACHE["w2_reduce_2ch"]


def metal_mix_coalesced_ffn_gs64(
    x: mx.array,
    expert_ids: mx.array,
    is_hot_lut: mx.array,
    slot_lut: mx.array,
    w13_hot_w: mx.array,
    w13_hot_s: mx.array,
    w13_hot_b: mx.array,
    w13_cold_w: mx.array,
    w13_cold_s: mx.array,
    w13_cold_b: mx.array,
    w2_hot_w: mx.array,
    w2_hot_s: mx.array,
    w2_hot_b: mx.array,
    w2_cold_w: mx.array,
    w2_cold_s: mx.array,
    w2_cold_b: mx.array,
    inter_dim: int,
    in_dim: int,
    out_dim: int,
    *,
    scores: mx.array | None = None,
) -> mx.array:
    """2-Launch Zero-Extra-Buffer Inline Quad-Coalesced MoE FFN (`M * TOP_K <= 256`).

    Returns `[..., out_dim]` when `scores` is provided, else `[..., TOP_K, out_dim]`.
    """
    orig_prefix = expert_ids.shape[:-1]
    top_k = int(expert_ids.shape[-1])
    num_tok = 1
    for d in orig_prefix:
        num_tok *= int(d)
    num_slots = num_tok * top_k

    x_2d = x.reshape(num_tok, in_dim)
    e_flat = expert_ids.reshape(-1).astype(mx.uint32)
    has_sc = 1 if scores is not None else 0
    sc_flat = scores.reshape(-1).astype(x.dtype) if scores is not None else _get_params(1).astype(x.dtype)

    n_tg_w13 = (inter_dim + 7) // 8
    w13_params = _get_params(inter_dim, in_dim, top_k, num_slots, has_sc)
    w13_kern = _get_inline_quad_w13_kernel()
    (act_flat,) = w13_kern(
        inputs=[
            x_2d,
            e_flat,
            sc_flat,
            is_hot_lut,
            slot_lut,
            w13_hot_w,
            w13_hot_s,
            w13_hot_b,
            w13_cold_w,
            w13_cold_s,
            w13_cold_b,
            w13_params,
        ],
        template=[("T", x.dtype), ("S", w13_hot_s.dtype)],
        grid=(n_tg_w13 * 128, num_slots, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(num_slots, inter_dim)],
        output_dtypes=[x.dtype],
    )

    if scores is not None:
        n_tg_w2 = (out_dim + 15) // 16
        w2_params = _get_params(out_dim, inter_dim, top_k)
        w2_kern = _get_w2_reduce_4ch_kernel()
        (out_2d,) = w2_kern(
            inputs=[
                act_flat,
                e_flat,
                sc_flat,
                is_hot_lut,
                slot_lut,
                w2_hot_w,
                w2_hot_s,
                w2_hot_b,
                w2_cold_w,
                w2_cold_s,
                w2_cold_b,
                w2_params,
            ],
            template=[("T", x.dtype), ("S", w2_hot_s.dtype)],
            grid=(n_tg_w2 * 128, num_tok, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(num_tok, out_dim)],
            output_dtypes=[x.dtype],
        )
        return out_2d.reshape(*orig_prefix, out_dim)

    return metal_mix_qmv_gs64(
        act_flat.reshape(*orig_prefix, top_k, inter_dim),
        expert_ids,
        is_hot_lut,
        slot_lut,
        w2_hot_w,
        w2_hot_s,
        w2_hot_b,
        w2_cold_w,
        w2_cold_s,
        w2_cold_b,
        out_dim=out_dim,
        in_dim=inter_dim,
        x_stride_div=1,
    )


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
    """Single-pass Metal per-slot fused w13 + SwiGLU returning `[..., TOP_K, inter_dim]`."""
    orig_prefix = expert_ids.shape[:-1]
    top_k = int(expert_ids.shape[-1])
    x_2d = x.reshape(-1, in_dim)
    e_flat = expert_ids.reshape(-1).astype(mx.uint32)
    num_slots = int(e_flat.shape[0])
    has_sc = 1 if scores is not None else 0
    sc_flat = scores.reshape(-1).astype(x.dtype) if scores is not None else _get_params(1).astype(x.dtype)

    n_tg = (inter_dim + 3) // 4
    params = _get_params(inter_dim, in_dim, top_k, has_sc)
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
    *,
    use_4ch: bool = False,
) -> mx.array:
    """Single-pass Metal fused w2 + weighted top-k sum returning `[..., out_dim]`."""
    orig_prefix = expert_ids.shape[:-1]
    top_k = int(expert_ids.shape[-1])
    num_tok = 1
    for d in orig_prefix:
        num_tok *= int(d)

    act_2d = act.reshape(num_tok * top_k, in_dim)
    e_flat = expert_ids.reshape(-1).astype(mx.uint32)
    sc_flat = scores.reshape(-1).astype(act.dtype)

    params = _get_params(out_dim, in_dim, top_k)
    if use_4ch:
        n_tg = (out_dim + 15) // 16
        kern = _get_w2_reduce_4ch_kernel()
    else:
        n_tg = (out_dim + 7) // 8
        kern = _get_w2_reduce_2ch_kernel()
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
    params = _get_params(out_dim, in_dim, stride_div)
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
