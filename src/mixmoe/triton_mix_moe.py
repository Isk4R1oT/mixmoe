"""Single-Launch Fused Mixed-Precision MoE Kernel (INT4 Hot / INT2 Cold) in OpenAI Triton + PyTorch.

Design highlights:
- Power-of-2 bit packing into `int32`:
  * INT4 Hot bank:  8 values per `int32` (`[N_hot, N, K // 8]`)
  * INT2 Cold bank: 16 values per `int32` (`[N_cold, N, K // 16]`)
- Single Triton kernel launch over `(num_slots, cdiv(N, BLOCK_N))`: each program reads
  `is_hot[expert_id]` and `local_slot[expert_id]` in registers and streams either INT4 or INT2
  weights directly into the fp32 accumulator — 0 CPU syncs, 0 split-kernel overhead, and
  100% `FULL CUDA Graph` safe.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from mixmoe.importance import LayerTierAllocation

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def pack_affine_int(
    weight: Any,
    *,
    bits: int,
    group_size: int = 64,
) -> tuple[Any, Any, Any]:
    """Pack dense weight `[E, N, K]` into affine quantized `(qweight_int32, scales_fp16, zeros_fp16)`.

    Supports `bits in (2, 4)` with `K % group_size == 0` and `group_size % (32 // bits) == 0`.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for pack_affine_int")
    if bits not in (2, 4):
        raise ValueError(f"Only bits in (2, 4) supported, got {bits}")

    w = weight.to(torch.float32)
    e_cnt, n_dim, k_dim = w.shape
    if k_dim % group_size != 0:
        raise ValueError(f"K ({k_dim}) must be divisible by group_size ({group_size})")

    n_groups = k_dim // group_size
    wg = w.reshape(e_cnt, n_dim, n_groups, group_size)
    w_min = wg.amin(dim=-1, keepdim=True)
    w_max = wg.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    scales = torch.clamp((w_max - w_min) / qmax, min=1e-8)
    q = torch.clamp(torch.round((wg - w_min) / scales), 0.0, qmax).to(torch.int32)
    q = q.reshape(e_cnt, n_dim, k_dim)

    vals_per_word = 32 // bits
    q_words = q.reshape(e_cnt, n_dim, k_dim // vals_per_word, vals_per_word)
    shifts = torch.arange(vals_per_word, device=w.device, dtype=torch.int32) * bits
    packed = torch.sum(q_words << shifts, dim=-1, dtype=torch.int32)

    return (
        packed.contiguous(),
        scales.squeeze(-1).to(torch.float16).contiguous(),
        w_min.squeeze(-1).to(torch.float16).contiguous(),
    )


def unpack_affine_int(
    qweight: Any,
    scales: Any,
    zeros: Any,
    *,
    bits: int,
    group_size: int = 64,
) -> Any:
    """Exact dequantization reference matching `pack_affine_int` and `_triton_mix_qmm_kernel`."""
    if torch is None:
        raise RuntimeError("PyTorch is required for unpack_affine_int")
    vals_per_word = 32 // bits
    mask = (1 << bits) - 1
    e_cnt, n_dim, k_words = qweight.shape
    k_dim = k_words * vals_per_word
    shifts = torch.arange(vals_per_word, device=qweight.device, dtype=torch.int32) * bits
    unpacked = ((qweight.unsqueeze(-1) >> shifts) & mask).to(torch.float32)
    unpacked = unpacked.reshape(e_cnt, n_dim, k_dim // group_size, group_size)
    deq = unpacked * scales.to(torch.float32).unsqueeze(-1) + zeros.to(torch.float32).unsqueeze(-1)
    return deq.reshape(e_cnt, n_dim, k_dim).to(torch.float16)


@dataclass
class MixedPrecisionExpertBankTorch:
    """Packed dual-tier INT4 (hot) + INT2 (cold) expert weight bank for PyTorch/Triton."""

    hot_w: Any  # [N_hot, N, K // 8] int32
    hot_s: Any  # [N_hot, N, K // gs] fp16
    hot_z: Any  # [N_hot, N, K // gs] fp16
    cold_w: Any  # [N_cold, N, K // 16] int32
    cold_s: Any  # [N_cold, N, K // gs] fp16
    cold_z: Any  # [N_cold, N, K // gs] fp16
    is_hot: Any  # [E] int32 (0 or 1)
    local_slot: Any  # [E] int32
    out_dim: int
    in_dim: int
    group_size: int

    @classmethod
    def from_dense(
        cls,
        weights: Any,
        allocation: LayerTierAllocation,
        *,
        group_size: int = 64,
    ) -> MixedPrecisionExpertBankTorch:
        """Pack dense `[E, N, K]` weights into INT4 hot + INT2 cold banks."""
        if torch is None:
            raise RuntimeError("PyTorch is required")
        dev = weights.device
        _, n_dim, k_dim = weights.shape

        if allocation.num_hot > 0:
            h_idx = torch.as_tensor(allocation.hot_ids, device=dev, dtype=torch.long)
            hw, hs, hz = pack_affine_int(weights[h_idx], bits=4, group_size=group_size)
        else:
            hw = torch.empty((1, n_dim, k_dim // 8), device=dev, dtype=torch.int32)
            hs = torch.empty((1, n_dim, k_dim // group_size), device=dev, dtype=torch.float16)
            hz = torch.empty((1, n_dim, k_dim // group_size), device=dev, dtype=torch.float16)

        if allocation.num_cold > 0:
            c_idx = torch.as_tensor(allocation.cold_ids, device=dev, dtype=torch.long)
            cw, cs, cz = pack_affine_int(weights[c_idx], bits=2, group_size=group_size)
        else:
            cw = torch.empty((1, n_dim, k_dim // 16), device=dev, dtype=torch.int32)
            cs = torch.empty((1, n_dim, k_dim // group_size), device=dev, dtype=torch.float16)
            cz = torch.empty((1, n_dim, k_dim // group_size), device=dev, dtype=torch.float16)

        is_hot = torch.as_tensor(allocation.is_hot_mask.astype(np.int32), device=dev, dtype=torch.int32)
        local_slot = torch.as_tensor(allocation.local_slot.astype(np.int32), device=dev, dtype=torch.int32)
        return cls(
            hot_w=hw,
            hot_s=hs,
            hot_z=hz,
            cold_w=cw,
            cold_s=cs,
            cold_z=cz,
            is_hot=is_hot,
            local_slot=local_slot,
            out_dim=n_dim,
            in_dim=k_dim,
            group_size=group_size,
        )

    def nbytes(self) -> int:
        tensors = (self.hot_w, self.hot_s, self.hot_z, self.cold_w, self.cold_s, self.cold_z, self.is_hot, self.local_slot)
        return sum(int(t.numel() * t.element_size()) for t in tensors)


def mix_qmm_pytorch(
    x: Any,
    expert_ids: Any,
    bank: MixedPrecisionExpertBankTorch,
) -> Any:
    """Reference PyTorch mixed-precision MoE matmul: `x: [M, K]`, `expert_ids: [M, top_k]` -> `[M, top_k, N]`."""
    m_tok, top_k = expert_ids.shape
    out = torch.empty((m_tok, top_k, bank.out_dim), device=x.device, dtype=x.dtype)
    hot_deq = unpack_affine_int(bank.hot_w, bank.hot_s, bank.hot_z, bits=4, group_size=bank.group_size)
    cold_deq = unpack_affine_int(bank.cold_w, bank.cold_s, bank.cold_z, bits=2, group_size=bank.group_size)

    for m in range(m_tok):
        xm = x[m].to(torch.float32)
        for s in range(top_k):
            e_id = int(expert_ids[m, s].item())
            slot = int(bank.local_slot[e_id].item())
            w_e = hot_deq[slot] if int(bank.is_hot[e_id].item()) else cold_deq[slot]
            out[m, s] = torch.matmul(w_e.to(torch.float32), xm).to(x.dtype)
    return out


if HAS_TRITON:

    @triton.jit
    def _triton_mix_qmm_kernel(
        x_ptr,
        expert_ids_ptr,
        is_hot_ptr,
        local_slot_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        out_ptr,
        N: tl.constexpr,
        K: tl.constexpr,
        TOP_K: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        # Optimized v2 kernel: BLOCK_K == GROUP_SIZE == 64.
        # Loads packed int32 words ONCE (8 words/row for INT4, 4 words/row for INT2 = true 2x HBM cut)
        # and loads 1 scale + 1 zero-point per row per group (zero redundant metadata loads).
        slot_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        tok_idx = slot_idx // TOP_K
        expert_id = tl.load(expert_ids_ptr + slot_idx)
        is_hot = tl.load(is_hot_ptr + expert_id)
        local_slot = tl.load(local_slot_ptr + expert_id)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // 64
        offs_k = tl.arange(0, 64)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        if is_hot != 0:
            # INT4 Hot Bank: 8 int32 words per 64-element group
            k_words: tl.constexpr = K // 8
            w_base = local_slot * (N * k_words)
            s_base = local_slot * (N * n_groups)
            offs_w4 = tl.arange(0, 8)
            shifts4 = tl.arange(0, 8) * 4

            for g in range(0, n_groups):
                x_vec = tl.load(x_ptr + tok_idx * K + g * 64 + offs_k).to(tl.float32)
                x_sum = tl.sum(x_vec, axis=0)
                x_mat = tl.reshape(x_vec, (8, 8))

                w_ptrs = hot_w_ptr + w_base + offs_n[:, None] * k_words + (g * 8 + offs_w4)[None, :]
                packed = tl.load(w_ptrs, mask=mask_n[:, None], other=0)  # [BLOCK_N, 8]
                # Unpack [BLOCK_N, 8, 8] in registers
                q = ((packed[:, :, None] >> shifts4[None, None, :]) & 0xF).to(tl.float32)
                dot_q = tl.sum(tl.sum(q * x_mat[None, :, :], axis=2), axis=1)

                sc = tl.load(hot_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zp = tl.load(hot_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                acc += dot_q * sc + x_sum * zp
        else:
            # INT2 Cold Bank: 4 int32 words per 64-element group (50% HBM traffic vs INT4!)
            k_words2: tl.constexpr = K // 16
            w_base = local_slot * (N * k_words2)
            s_base = local_slot * (N * n_groups)
            offs_w2 = tl.arange(0, 4)
            shifts2 = tl.arange(0, 16) * 2

            for g in range(0, n_groups):
                x_vec = tl.load(x_ptr + tok_idx * K + g * 64 + offs_k).to(tl.float32)
                x_sum = tl.sum(x_vec, axis=0)
                x_mat = tl.reshape(x_vec, (4, 16))

                w_ptrs = cold_w_ptr + w_base + offs_n[:, None] * k_words2 + (g * 4 + offs_w2)[None, :]
                packed = tl.load(w_ptrs, mask=mask_n[:, None], other=0)  # [BLOCK_N, 4]
                # Unpack [BLOCK_N, 4, 16] in registers
                q = ((packed[:, :, None] >> shifts2[None, None, :]) & 0x3).to(tl.float32)
                dot_q = tl.sum(tl.sum(q * x_mat[None, :, :], axis=2), axis=1)

                sc = tl.load(cold_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zp = tl.load(cold_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                acc += dot_q * sc + x_sum * zp

        out_ptrs = out_ptr + slot_idx * N + offs_n
        tl.store(out_ptrs, acc.to(tl.float16), mask=mask_n)

    @triton.jit
    def _triton_mix_w13_swiglu_kernel(
        x_ptr,
        expert_ids_ptr,
        scores_ptr,
        is_hot_ptr,
        local_slot_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        out_ptr,
        INTER: tl.constexpr,
        K: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Single-launch fused w13 (gate+up) + SwiGLU across INT4 Hot / INT2 Cold banks.

        Exits immediately in 1 cycle on zero-score / sentinel slots (`SpecMoE` budgeted drops).
        """
        slot_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER
        sc_slot = tl.load(scores_ptr + slot_idx).to(tl.float32)
        expert_id = tl.load(expert_ids_ptr + slot_idx)
        if sc_slot == 0.0 or expert_id < 0:
            tl.store(out_ptr + slot_idx * INTER + offs_n, tl.zeros((BLOCK_N,), dtype=tl.float16), mask=mask_n)
            return

        tok_idx = slot_idx // TOP_K
        is_hot = tl.load(is_hot_ptr + expert_id)
        local_slot = tl.load(local_slot_ptr + expert_id)
        offs_u = offs_n + INTER
        n2: tl.constexpr = INTER * 2
        n_groups: tl.constexpr = K // 64
        offs_k = tl.arange(0, 64)

        acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)

        if is_hot != 0:
            k_words: tl.constexpr = K // 8
            w_base = local_slot * (n2 * k_words)
            s_base = local_slot * (n2 * n_groups)
            offs_w4 = tl.arange(0, 8)
            shifts4 = tl.arange(0, 8) * 4

            for g in range(0, n_groups):
                x_vec = tl.load(x_ptr + tok_idx * K + g * 64 + offs_k).to(tl.float32)
                x_sum = tl.sum(x_vec, axis=0)
                x_mat = tl.reshape(x_vec, (8, 8))

                col_w = (g * 8 + offs_w4)[None, :]
                pg = tl.load(hot_w_ptr + w_base + offs_n[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
                pu = tl.load(hot_w_ptr + w_base + offs_u[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)

                qg = ((pg[:, :, None] >> shifts4[None, None, :]) & 0xF).to(tl.float32)
                qu = ((pu[:, :, None] >> shifts4[None, None, :]) & 0xF).to(tl.float32)

                dg = tl.sum(tl.sum(qg * x_mat[None, :, :], axis=2), axis=1)
                du = tl.sum(tl.sum(qu * x_mat[None, :, :], axis=2), axis=1)

                sg = tl.load(hot_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zg = tl.load(hot_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                su = tl.load(hot_s_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zu = tl.load(hot_z_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)

                acc_g += dg * sg + x_sum * zg
                acc_u += du * su + x_sum * zu
        else:
            k_words2: tl.constexpr = K // 16
            w_base = local_slot * (n2 * k_words2)
            s_base = local_slot * (n2 * n_groups)
            offs_w2 = tl.arange(0, 4)
            shifts2 = tl.arange(0, 16) * 2

            for g in range(0, n_groups):
                x_vec = tl.load(x_ptr + tok_idx * K + g * 64 + offs_k).to(tl.float32)
                x_sum = tl.sum(x_vec, axis=0)
                x_mat = tl.reshape(x_vec, (4, 16))

                col_w = (g * 4 + offs_w2)[None, :]
                pg = tl.load(cold_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)
                pu = tl.load(cold_w_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)

                qg = ((pg[:, :, None] >> shifts2[None, None, :]) & 0x3).to(tl.float32)
                qu = ((pu[:, :, None] >> shifts2[None, None, :]) & 0x3).to(tl.float32)

                dg = tl.sum(tl.sum(qg * x_mat[None, :, :], axis=2), axis=1)
                du = tl.sum(tl.sum(qu * x_mat[None, :, :], axis=2), axis=1)

                sg = tl.load(cold_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zg = tl.load(cold_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                su = tl.load(cold_s_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zu = tl.load(cold_z_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)

                acc_g += dg * sg + x_sum * zg
                acc_u += du * su + x_sum * zu

        silu_g = acc_g * tl.sigmoid(acc_g)
        tl.store(out_ptr + slot_idx * INTER + offs_n, (silu_g * acc_u).to(tl.float16), mask=mask_n)

    @triton.jit
    def _triton_mix_w2_reduce_kernel(
        act_ptr,
        expert_ids_ptr,
        scores_ptr,
        is_hot_ptr,
        local_slot_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        out_ptr,
        N: tl.constexpr,
        K: tl.constexpr,
        TOP_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Split-K fused w2 (`down_proj`) + weighted top-k reduction directly into fp32 `out[M, N]`."""
        slot_idx = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)

        tok_idx = slot_idx // TOP_K
        score = tl.load(scores_ptr + slot_idx).to(tl.float32)
        expert_id = tl.load(expert_ids_ptr + slot_idx)
        if score == 0.0 or expert_id < 0:
            return
        is_hot = tl.load(is_hot_ptr + expert_id)
        local_slot = tl.load(local_slot_ptr + expert_id)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // 64
        groups_per_split: tl.constexpr = n_groups // SPLIT_K
        g_start = pid_k * groups_per_split
        g_end = g_start + groups_per_split
        offs_k = tl.arange(0, 64)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        if is_hot != 0:
            k_words: tl.constexpr = K // 8
            w_base = local_slot * (N * k_words)
            s_base = local_slot * (N * n_groups)
            offs_w4 = tl.arange(0, 8)
            shifts4 = tl.arange(0, 8) * 4

            for g in range(g_start, g_end):
                x_vec = tl.load(act_ptr + slot_idx * K + g * 64 + offs_k).to(tl.float32)
                x_sum = tl.sum(x_vec, axis=0)
                x_mat = tl.reshape(x_vec, (8, 8))

                w_ptrs = hot_w_ptr + w_base + offs_n[:, None] * k_words + (g * 8 + offs_w4)[None, :]
                packed = tl.load(w_ptrs, mask=mask_n[:, None], other=0)
                q = ((packed[:, :, None] >> shifts4[None, None, :]) & 0xF).to(tl.float32)
                dot_q = tl.sum(tl.sum(q * x_mat[None, :, :], axis=2), axis=1)

                sc = tl.load(hot_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zp = tl.load(hot_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                acc += dot_q * sc + x_sum * zp
        else:
            k_words2: tl.constexpr = K // 16
            w_base = local_slot * (N * k_words2)
            s_base = local_slot * (N * n_groups)
            offs_w2 = tl.arange(0, 4)
            shifts2 = tl.arange(0, 16) * 2

            for g in range(g_start, g_end):
                x_vec = tl.load(act_ptr + slot_idx * K + g * 64 + offs_k).to(tl.float32)
                x_sum = tl.sum(x_vec, axis=0)
                x_mat = tl.reshape(x_vec, (4, 16))

                w_ptrs = cold_w_ptr + w_base + offs_n[:, None] * k_words2 + (g * 4 + offs_w2)[None, :]
                packed = tl.load(w_ptrs, mask=mask_n[:, None], other=0)
                q = ((packed[:, :, None] >> shifts2[None, None, :]) & 0x3).to(tl.float32)
                dot_q = tl.sum(tl.sum(q * x_mat[None, :, :], axis=2), axis=1)

                sc = tl.load(cold_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zp = tl.load(cold_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                acc += dot_q * sc + x_sum * zp

        tl.atomic_add(out_ptr + tok_idx * N + offs_n, acc * score, mask=mask_n)

    @triton.jit
    def _triton_build_expert_bitmask_kernel(
        expert_ids_ptr,
        scores_ptr,
        unique_e_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        u_scores_ptr,
        num_slots,
        M_actual,
        U_MAX: tl.constexpr,
        TOP_K: tl.constexpr,
        MAX_SLOTS: tl.constexpr,
    ) -> None:
        """1-CTA zero-sync bitmask compaction for `M <= 16` (`FULL CUDA Graph` safe, arbitrary `num_experts`)."""
        offs_s = tl.arange(0, MAX_SLOTS)
        valid_s = offs_s < num_slots
        eids = tl.load(expert_ids_ptr + offs_s, mask=valid_s, other=-1).to(tl.int32)
        scs = tl.load(scores_ptr + offs_s, mask=valid_s, other=0.0).to(tl.float32)

        active = valid_s & (eids >= 0) & (scs != 0.0)
        eids_clean = tl.where(active, eids, -1)

        same = (eids_clean[:, None] == eids_clean[None, :]) & active[:, None] & active[None, :]
        earlier = offs_s[None, :] < offs_s[:, None]
        has_earlier = tl.max(tl.where(same & earlier, 1, 0), axis=1) != 0
        is_first = active & (~has_earlier)

        u_rank = tl.cumsum(is_first.to(tl.int32), axis=0) - 1
        u_total = tl.sum(is_first.to(tl.int32), axis=0)
        write_u = is_first & (u_rank < U_MAX)

        tok_j = offs_s // TOP_K
        mask_acc = tl.zeros((MAX_SLOTS,), dtype=tl.int32)

        for m in range(0, M_actual):
            in_m = same & (tok_j[None, :] == m)
            has_m = tl.max(tl.where(in_m, 1, 0), axis=1) != 0
            sc_m = tl.sum(tl.where(in_m, scs[None, :], 0.0), axis=1)
            raw_slot = tl.min(tl.where(in_m, offs_s[None, :], MAX_SLOTS), axis=1)
            slot_m = tl.where(has_m, raw_slot, 0)
            mask_acc = mask_acc | tl.where(has_m, 1 << m, 0)
            tl.store(u_slots_ptr + u_rank * 16 + m, slot_m, mask=write_u)
            tl.store(u_scores_ptr + u_rank * 16 + m, sc_m, mask=write_u)

        tl.store(unique_e_ptr + u_rank, eids_clean, mask=write_u)
        tl.store(tok_mask_ptr + u_rank, mask_acc, mask=write_u)

        tail_mask = (offs_s >= u_total) & (offs_s < U_MAX)
        tl.store(unique_e_ptr + offs_s, -1, mask=tail_mask)
        tl.store(tok_mask_ptr + offs_s, 0, mask=tail_mask)

    @triton.jit
    def _triton_coalesced_tc_w13_swiglu_kernel(
        x_ptr,
        unique_e_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        is_hot_ptr,
        local_slot_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        out_ptr,
        M_actual,
        INTER: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Tensor-Core Bitmask-Coalesced fused `w13 + SwiGLU` (`[16, 64] x [64, BLOCK_N]`, 1x HBM read per unique expert)."""
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        expert_id = tl.load(unique_e_ptr + u_idx)
        if expert_id < 0:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        is_hot = tl.load(is_hot_ptr + expert_id)
        local_slot = tl.load(local_slot_ptr + expert_id)

        offs_m = tl.arange(0, 16)
        tok_active = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        safe_m = tl.where(tok_active, offs_m, 0)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < INTER
        offs_u = offs_n + INTER
        n2: tl.constexpr = INTER * 2
        n_groups: tl.constexpr = K // 64
        offs_k = tl.arange(0, 64)

        acc_g = tl.zeros((16, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((16, BLOCK_N), dtype=tl.float32)

        if is_hot != 0:
            k_words: tl.constexpr = K // 8
            w_base = local_slot * (n2 * k_words)
            s_base = local_slot * (n2 * n_groups)
            offs_w4 = tl.arange(0, 8)
            shifts4 = tl.arange(0, 8) * 4

            for g in range(0, n_groups):
                x_tile = tl.load(
                    x_ptr + safe_m[:, None] * K + (g * 64 + offs_k)[None, :],
                    mask=tok_active[:, None],
                    other=0.0,
                ).to(tl.float16)
                x_sum = tl.sum(x_tile.to(tl.float32), axis=1)

                col_w = (g * 8 + offs_w4)[None, :]
                pg = tl.load(hot_w_ptr + w_base + offs_n[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)
                pu = tl.load(hot_w_ptr + w_base + offs_u[:, None] * k_words + col_w, mask=mask_n[:, None], other=0)

                qg_t = tl.trans(tl.reshape(((pg[:, :, None] >> shifts4[None, None, :]) & 0xF).to(tl.float16), (BLOCK_N, 64)))
                qu_t = tl.trans(tl.reshape(((pu[:, :, None] >> shifts4[None, None, :]) & 0xF).to(tl.float16), (BLOCK_N, 64)))

                dg = tl.dot(x_tile, qg_t)
                du = tl.dot(x_tile, qu_t)

                sg = tl.load(hot_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zg = tl.load(hot_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                su = tl.load(hot_s_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zu = tl.load(hot_z_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)

                acc_g += dg * sg[None, :] + x_sum[:, None] * zg[None, :]
                acc_u += du * su[None, :] + x_sum[:, None] * zu[None, :]
        else:
            k_words2: tl.constexpr = K // 16
            w_base = local_slot * (n2 * k_words2)
            s_base = local_slot * (n2 * n_groups)
            offs_w2 = tl.arange(0, 4)
            shifts2 = tl.arange(0, 16) * 2

            for g in range(0, n_groups):
                x_tile = tl.load(
                    x_ptr + safe_m[:, None] * K + (g * 64 + offs_k)[None, :],
                    mask=tok_active[:, None],
                    other=0.0,
                ).to(tl.float16)
                x_sum = tl.sum(x_tile.to(tl.float32), axis=1)

                col_w = (g * 4 + offs_w2)[None, :]
                pg = tl.load(cold_w_ptr + w_base + offs_n[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)
                pu = tl.load(cold_w_ptr + w_base + offs_u[:, None] * k_words2 + col_w, mask=mask_n[:, None], other=0)

                qg_t = tl.trans(tl.reshape(((pg[:, :, None] >> shifts2[None, None, :]) & 0x3).to(tl.float16), (BLOCK_N, 64)))
                qu_t = tl.trans(tl.reshape(((pu[:, :, None] >> shifts2[None, None, :]) & 0x3).to(tl.float16), (BLOCK_N, 64)))

                dg = tl.dot(x_tile, qg_t)
                du = tl.dot(x_tile, qu_t)

                sg = tl.load(cold_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zg = tl.load(cold_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                su = tl.load(cold_s_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zu = tl.load(cold_z_ptr + s_base + offs_u * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)

                acc_g += dg * sg[None, :] + x_sum[:, None] * zg[None, :]
                acc_u += du * su[None, :] + x_sum[:, None] * zu[None, :]

        act_tile = ((acc_g * tl.sigmoid(acc_g)) * acc_u).to(tl.float16)
        slot_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=tok_active, other=0)
        tl.store(
            out_ptr + slot_m[:, None] * INTER + offs_n[None, :],
            act_tile,
            mask=tok_active[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _triton_coalesced_tc_w2_reduce_kernel(
        act_ptr,
        unique_e_ptr,
        tok_mask_ptr,
        u_slots_ptr,
        u_scores_ptr,
        is_hot_ptr,
        local_slot_ptr,
        hot_w_ptr,
        hot_s_ptr,
        hot_z_ptr,
        cold_w_ptr,
        cold_s_ptr,
        cold_z_ptr,
        out_ptr,
        M_actual,
        N: tl.constexpr,
        K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Tensor-Core Bitmask-Coalesced Split-K `w2 + weighted top-k reduction` (1x HBM read per unique expert)."""
        u_idx = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)

        expert_id = tl.load(unique_e_ptr + u_idx)
        if expert_id < 0:
            return
        tmask = tl.load(tok_mask_ptr + u_idx)
        if tmask == 0:
            return

        is_hot = tl.load(is_hot_ptr + expert_id)
        local_slot = tl.load(local_slot_ptr + expert_id)

        offs_m = tl.arange(0, 16)
        tok_active = (((tmask >> offs_m) & 1) != 0) & (offs_m < M_actual)
        slot_m = tl.load(u_slots_ptr + u_idx * 16 + offs_m, mask=tok_active, other=0)
        sc_m = tl.load(u_scores_ptr + u_idx * 16 + offs_m, mask=tok_active, other=0.0).to(tl.float32)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        n_groups: tl.constexpr = K // 64
        groups_per_split: tl.constexpr = n_groups // SPLIT_K
        g_start = pid_k * groups_per_split
        g_end = g_start + groups_per_split
        offs_k = tl.arange(0, 64)

        acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)

        if is_hot != 0:
            k_words: tl.constexpr = K // 8
            w_base = local_slot * (N * k_words)
            s_base = local_slot * (N * n_groups)
            offs_w4 = tl.arange(0, 8)
            shifts4 = tl.arange(0, 8) * 4

            for g in range(g_start, g_end):
                a_tile = tl.load(
                    act_ptr + slot_m[:, None] * K + (g * 64 + offs_k)[None, :],
                    mask=tok_active[:, None],
                    other=0.0,
                ).to(tl.float16)
                a_sum = tl.sum(a_tile.to(tl.float32), axis=1)

                w_ptrs = hot_w_ptr + w_base + offs_n[:, None] * k_words + (g * 8 + offs_w4)[None, :]
                packed = tl.load(w_ptrs, mask=mask_n[:, None], other=0)
                q_t = tl.trans(tl.reshape(((packed[:, :, None] >> shifts4[None, None, :]) & 0xF).to(tl.float16), (BLOCK_N, 64)))
                dot_q = tl.dot(a_tile, q_t)

                sc = tl.load(hot_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zp = tl.load(hot_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                acc += dot_q * sc[None, :] + a_sum[:, None] * zp[None, :]
        else:
            k_words2: tl.constexpr = K // 16
            w_base = local_slot * (N * k_words2)
            s_base = local_slot * (N * n_groups)
            offs_w2 = tl.arange(0, 4)
            shifts2 = tl.arange(0, 16) * 2

            for g in range(g_start, g_end):
                a_tile = tl.load(
                    act_ptr + slot_m[:, None] * K + (g * 64 + offs_k)[None, :],
                    mask=tok_active[:, None],
                    other=0.0,
                ).to(tl.float16)
                a_sum = tl.sum(a_tile.to(tl.float32), axis=1)

                w_ptrs = cold_w_ptr + w_base + offs_n[:, None] * k_words2 + (g * 4 + offs_w2)[None, :]
                packed = tl.load(w_ptrs, mask=mask_n[:, None], other=0)
                q_t = tl.trans(tl.reshape(((packed[:, :, None] >> shifts2[None, None, :]) & 0x3).to(tl.float16), (BLOCK_N, 64)))
                dot_q = tl.dot(a_tile, q_t)

                sc = tl.load(cold_s_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                zp = tl.load(cold_z_ptr + s_base + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
                acc += dot_q * sc[None, :] + a_sum[:, None] * zp[None, :]

        tl.atomic_add(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            acc * sc_m[:, None],
            mask=tok_active[:, None] & mask_n[None, :],
        )


def triton_mix_qmm(
    x: Any,
    expert_ids: Any,
    bank: MixedPrecisionExpertBankTorch,
    *,
    block_n: int = 32,
    block_k: int = 64,
) -> Any:
    """Single-launch fused INT4/INT2 MoE matmul (`CUDA Graph` safe, falls back to PyTorch on CPU)."""
    if torch is None:
        raise RuntimeError("PyTorch is required")
    if not (HAS_TRITON and x.is_cuda):
        return mix_qmm_pytorch(x, expert_ids, bank)

    x_c = x.contiguous()
    e_c = expert_ids.to(torch.int32).contiguous()
    m_tok, top_k = e_c.shape
    num_slots = m_tok * top_k
    out = torch.empty((m_tok, top_k, bank.out_dim), device=x.device, dtype=torch.float16)

    grid = (num_slots, triton.cdiv(bank.out_dim, block_n))
    _triton_mix_qmm_kernel[grid](
        x_c,
        e_c.reshape(-1),
        bank.is_hot,
        bank.local_slot,
        bank.hot_w,
        bank.hot_s,
        bank.hot_z,
        bank.cold_w,
        bank.cold_s,
        bank.cold_z,
        out.reshape(-1, bank.out_dim),
        N=bank.out_dim,
        K=bank.in_dim,
        TOP_K=top_k,
        GROUP_SIZE=bank.group_size,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )
    return out


def mix_moe_ffn_pytorch(
    x: Any,
    expert_ids: Any,
    scores: Any,
    w13_bank: MixedPrecisionExpertBankTorch,
    w2_bank: MixedPrecisionExpertBankTorch,
) -> Any:
    """Reference PyTorch full MoE FFN (`w13 -> SwiGLU -> w2 -> weighted top-k sum`)."""
    u13 = mix_qmm_pytorch(x, expert_ids, w13_bank)  # [M, top_k, 2*inter]
    inter = w13_bank.out_dim // 2
    act = torch.nn.functional.silu(u13[..., :inter]) * u13[..., inter:]
    m_tok, top_k = expert_ids.shape
    w2_hot = unpack_affine_int(w2_bank.hot_w, w2_bank.hot_s, w2_bank.hot_z, bits=4, group_size=w2_bank.group_size)
    w2_cold = unpack_affine_int(w2_bank.cold_w, w2_bank.cold_s, w2_bank.cold_z, bits=2, group_size=w2_bank.group_size)

    out = torch.zeros((m_tok, w2_bank.out_dim), device=x.device, dtype=torch.float32)
    for m in range(m_tok):
        for s in range(top_k):
            sc_val = float(scores[m, s].item())
            e_id = int(expert_ids[m, s].item())
            if sc_val == 0.0 or e_id < 0:
                continue
            slot = int(w2_bank.local_slot[e_id].item())
            w_e = w2_hot[slot] if int(w2_bank.is_hot[e_id].item()) else w2_cold[slot]
            y_e = torch.matmul(w_e.to(torch.float32), act[m, s].to(torch.float32))
            out[m] += y_e * sc_val
    return out.to(x.dtype)


def triton_mix_moe_ffn(
    x: Any,
    expert_ids: Any,
    scores: Any,
    w13_bank: MixedPrecisionExpertBankTorch,
    w2_bank: MixedPrecisionExpertBankTorch,
    *,
    block_n_w13: int = 32,
    block_n_w2: int | None = None,
    split_k_w2: int | None = None,
    coalesce_experts: bool = True,
) -> Any:
    """Full Fused Triton MoE FFN (`w13+SwiGLU` + `Split-K w2+weighted reduce`), CUDA Graph safe.

    When `coalesce_experts=True` and `2 <= M <= 16` (`M * TOP_K <= 256`), dispatches the
    Bitmask-Coalesced FP16 Tensor-Core path (`[16, 64] x [64, BLOCK_N]` `tl.dot`), loading each
    unique active expert strictly ONCE from HBM with zero token permutation or padding waste.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required")
    if not (HAS_TRITON and x.is_cuda):
        return mix_moe_ffn_pytorch(x, expert_ids, scores, w13_bank, w2_bank)

    x_c = x.contiguous()
    e_c = expert_ids.to(torch.int32).contiguous()
    sc_c = scores.to(torch.float16).contiguous()
    m_tok, top_k = e_c.shape
    num_slots = m_tok * top_k
    inter = w13_bank.out_dim // 2
    num_experts = int(w13_bank.is_hot.shape[0])
    bn_w2_coal = 64 if block_n_w2 is None else block_n_w2
    sk_w2_coal = 1 if split_k_w2 is None else split_k_w2

    if coalesce_experts and 2 <= m_tok <= 16 and num_slots <= 256 and block_n_w13 >= 16 and bn_w2_coal >= 16:
        max_slots = 32 if num_slots <= 32 else (64 if num_slots <= 64 else (128 if num_slots <= 128 else 256))
        u_max = min(num_experts, num_slots)
        unique_e = torch.empty((u_max,), device=x.device, dtype=torch.int32)
        tok_mask = torch.empty((u_max,), device=x.device, dtype=torch.int32)
        u_slots = torch.empty((u_max * 16,), device=x.device, dtype=torch.int32)
        u_scores = torch.empty((u_max * 16,), device=x.device, dtype=torch.float32)

        _triton_build_expert_bitmask_kernel[(1,)](
            e_c.reshape(-1),
            sc_c.reshape(-1),
            unique_e,
            tok_mask,
            u_slots,
            u_scores,
            num_slots,
            m_tok,
            U_MAX=u_max,
            TOP_K=top_k,
            MAX_SLOTS=max_slots,
            num_warps=1 if max_slots <= 32 else 4,
        )

        act = torch.empty((num_slots, inter), device=x.device, dtype=torch.float16)
        grid1_c = (u_max, triton.cdiv(inter, block_n_w13))
        _triton_coalesced_tc_w13_swiglu_kernel[grid1_c](
            x_c,
            unique_e,
            tok_mask,
            u_slots,
            w13_bank.is_hot,
            w13_bank.local_slot,
            w13_bank.hot_w,
            w13_bank.hot_s,
            w13_bank.hot_z,
            w13_bank.cold_w,
            w13_bank.cold_s,
            w13_bank.cold_z,
            act,
            m_tok,
            INTER=inter,
            K=w13_bank.in_dim,
            BLOCK_N=block_n_w13,
        )

        n_groups_w2 = w2_bank.in_dim // 64
        sk = sk_w2_coal if (n_groups_w2 % sk_w2_coal == 0 and sk_w2_coal >= 1) else 1
        out_f32 = torch.zeros((m_tok, w2_bank.out_dim), device=x.device, dtype=torch.float32)
        grid2_c = (u_max, triton.cdiv(w2_bank.out_dim, bn_w2_coal), sk)
        _triton_coalesced_tc_w2_reduce_kernel[grid2_c](
            act,
            unique_e,
            tok_mask,
            u_slots,
            u_scores,
            w2_bank.is_hot,
            w2_bank.local_slot,
            w2_bank.hot_w,
            w2_bank.hot_s,
            w2_bank.hot_z,
            w2_bank.cold_w,
            w2_bank.cold_s,
            w2_bank.cold_z,
            out_f32,
            m_tok,
            N=w2_bank.out_dim,
            K=w2_bank.in_dim,
            SPLIT_K=sk,
            BLOCK_N=bn_w2_coal,
        )
        return out_f32.to(x.dtype)

    bn_w2_slot = 32 if block_n_w2 is None else block_n_w2
    sk_w2_slot = 2 if split_k_w2 is None else split_k_w2

    act = torch.empty((num_slots, inter), device=x.device, dtype=torch.float16)
    grid1 = (num_slots, triton.cdiv(inter, block_n_w13))
    _triton_mix_w13_swiglu_kernel[grid1](
        x_c,
        e_c.reshape(-1),
        sc_c.reshape(-1),
        w13_bank.is_hot,
        w13_bank.local_slot,
        w13_bank.hot_w,
        w13_bank.hot_s,
        w13_bank.hot_z,
        w13_bank.cold_w,
        w13_bank.cold_s,
        w13_bank.cold_z,
        act,
        INTER=inter,
        K=w13_bank.in_dim,
        TOP_K=top_k,
        BLOCK_N=block_n_w13,
    )

    n_groups_w2 = w2_bank.in_dim // 64
    sk = sk_w2_slot if (n_groups_w2 % sk_w2_slot == 0 and sk_w2_slot >= 1) else 1
    out_f32 = torch.zeros((m_tok, w2_bank.out_dim), device=x.device, dtype=torch.float32)
    grid2 = (num_slots, triton.cdiv(w2_bank.out_dim, bn_w2_slot), sk)
    _triton_mix_w2_reduce_kernel[grid2](
        act,
        e_c.reshape(-1),
        sc_c.reshape(-1),
        w2_bank.is_hot,
        w2_bank.local_slot,
        w2_bank.hot_w,
        w2_bank.hot_s,
        w2_bank.hot_z,
        w2_bank.cold_w,
        w2_bank.cold_s,
        w2_bank.cold_z,
        out_f32,
        N=w2_bank.out_dim,
        K=w2_bank.in_dim,
        TOP_K=top_k,
        SPLIT_K=sk,
        BLOCK_N=bn_w2_slot,
    )
    return out_f32.to(x.dtype)
