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
        slot_idx = tl.program_id(0)
        pid_n = tl.program_id(1)

        tok_idx = slot_idx // TOP_K
        expert_id = tl.load(expert_ids_ptr + slot_idx)
        is_hot = tl.load(is_hot_ptr + expert_id)
        local_slot = tl.load(local_slot_ptr + expert_id)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_k = tl.arange(0, BLOCK_K)
        n_groups: tl.constexpr = K // GROUP_SIZE

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        if is_hot != 0:
            # INT4 path: 8 values per int32
            k_words: tl.constexpr = K // 8
            w_base = local_slot * (N * k_words)
            s_base = local_slot * (N * n_groups)
            for k_start in range(0, K, BLOCK_K):
                k_idx = k_start + offs_k
                x_vec = tl.load(x_ptr + tok_idx * K + k_idx).to(tl.float32)

                word_idx = k_idx >> 3
                shift = (k_idx & 7) << 2
                w_ptrs = hot_w_ptr + w_base + offs_n[:, None] * k_words + word_idx[None, :]
                packed = tl.load(w_ptrs, mask=mask_n[:, None], other=0)
                q_val = ((packed >> shift[None, :]) & 0xF).to(tl.float32)

                g_idx = k_idx // GROUP_SIZE
                sc_ptrs = hot_s_ptr + s_base + offs_n[:, None] * n_groups + g_idx[None, :]
                zp_ptrs = hot_z_ptr + s_base + offs_n[:, None] * n_groups + g_idx[None, :]
                sc = tl.load(sc_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
                zp = tl.load(zp_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)

                w_deq = q_val * sc + zp
                acc += tl.sum(w_deq * x_vec[None, :], axis=1)
        else:
            # INT2 path: 16 values per int32 (50% memory traffic vs INT4)
            k_words2: tl.constexpr = K // 16
            w_base = local_slot * (N * k_words2)
            s_base = local_slot * (N * n_groups)
            for k_start in range(0, K, BLOCK_K):
                k_idx = k_start + offs_k
                x_vec = tl.load(x_ptr + tok_idx * K + k_idx).to(tl.float32)

                word_idx = k_idx >> 4
                shift = (k_idx & 15) << 1
                w_ptrs = cold_w_ptr + w_base + offs_n[:, None] * k_words2 + word_idx[None, :]
                packed = tl.load(w_ptrs, mask=mask_n[:, None], other=0)
                q_val = ((packed >> shift[None, :]) & 0x3).to(tl.float32)

                g_idx = k_idx // GROUP_SIZE
                sc_ptrs = cold_s_ptr + s_base + offs_n[:, None] * n_groups + g_idx[None, :]
                zp_ptrs = cold_z_ptr + s_base + offs_n[:, None] * n_groups + g_idx[None, :]
                sc = tl.load(sc_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
                zp = tl.load(zp_ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)

                w_deq = q_val * sc + zp
                acc += tl.sum(w_deq * x_vec[None, :], axis=1)

        out_ptrs = out_ptr + slot_idx * N + offs_n
        tl.store(out_ptrs, acc.to(tl.float16), mask=mask_n)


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
