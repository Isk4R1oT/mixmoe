"""Unit tests for MixMoE INT4/INT2 packing, Triton/PyTorch mixed-precision QMM, and vLLM plugin."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mixmoe.config import MixMoEConfig  # noqa: E402
from mixmoe.importance import allocate_mixed_precision_tiers  # noqa: E402
from mixmoe.triton_mix_moe import (  # noqa: E402
    MixedPrecisionExpertBankTorch,
    mix_moe_ffn_pytorch,
    mix_qmm_pytorch,
    pack_affine_int,
    triton_mix_moe_ffn,
    triton_mix_qmm,
    unpack_affine_int,
)
from mixmoe.vllm_plugin import MixMoEPluginController  # noqa: E402


@pytest.mark.parametrize("bits", [4, 2])
def test_pack_unpack_roundtrip_accuracy(bits: int) -> None:
    torch.manual_seed(0)
    w = torch.randn((4, 32, 128), dtype=torch.float16)
    qw, sc, zp = pack_affine_int(w, bits=bits, group_size=64)
    rec = unpack_affine_int(qw, sc, zp, bits=bits, group_size=64)
    assert rec.shape == w.shape
    # Exact affine quantization guarantee: max abs error <= 0.5 * scale (+ fp16 rounding)
    max_err = float((w.float() - rec.float()).abs().max())
    max_half_step = float(0.5 * sc.float().max()) + 1e-2
    assert max_err <= max_half_step


def test_mixed_precision_bank_memory_savings_and_qmm_parity() -> None:
    torch.manual_seed(1)
    e_cnt, n_dim, k_dim = 16, 64, 128
    w = torch.randn((e_cnt, n_dim, k_dim), dtype=torch.float16)

    scores = [np.linspace(1.0, 16.0, e_cnt)]
    cfg = MixMoEConfig(hot_ratio=0.25, layer_adaptive=False)
    alloc = allocate_mixed_precision_tiers(scores, cfg)[0]
    bank = MixedPrecisionExpertBankTorch.from_dense(w, alloc, group_size=64)

    # Verify real memory savings vs fp16
    fp16_bytes = w.numel() * w.element_size()
    assert bank.nbytes() < fp16_bytes * 0.25

    x = torch.randn((3, k_dim), dtype=torch.float16)
    e_ids = torch.tensor([[0, 1, 14, 15], [2, 5, 12, 13], [3, 4, 11, 15]], dtype=torch.int32)
    y_ref = mix_qmm_pytorch(x, e_ids, bank)
    y_out = triton_mix_qmm(x, e_ids, bank)
    assert y_out.shape == (3, 4, n_dim)
    assert float((y_ref - y_out).abs().max().item()) < 1e-3


def test_full_moe_ffn_triton_pytorch_parity() -> None:
    torch.manual_seed(2)
    e_cnt, h_dim, inter = 8, 128, 64
    w13 = torch.randn((e_cnt, 2 * inter, h_dim), dtype=torch.float16) * 0.05
    w2 = torch.randn((e_cnt, h_dim, inter), dtype=torch.float16) * 0.05
    alloc = allocate_mixed_precision_tiers([np.arange(e_cnt, dtype=np.float64)], MixMoEConfig(hot_ratio=0.25, layer_adaptive=False))[0]
    b13 = MixedPrecisionExpertBankTorch.from_dense(w13, alloc, group_size=64)
    b2 = MixedPrecisionExpertBankTorch.from_dense(w2, alloc, group_size=64)

    x = torch.randn((2, h_dim), dtype=torch.float16)
    e_ids = torch.tensor([[0, 7], [1, 6]], dtype=torch.int32)
    sc = torch.tensor([[0.6, 0.4], [0.7, 0.3]], dtype=torch.float16)
    y_ref = mix_moe_ffn_pytorch(x, e_ids, sc, b13, b2)
    y_out = triton_mix_moe_ffn(x, e_ids, sc, b13, b2)
    assert y_out.shape == (2, h_dim)
    assert float((y_ref - y_out).abs().max().item()) < 1e-3


def test_vllm_plugin_controller_exposes_specmoe_bridge() -> None:
    cfg = MixMoEConfig(hot_ratio=0.25, layer_adaptive=False)
    ctrl = MixMoEPluginController(cfg)
    alloc = allocate_mixed_precision_tiers([np.arange(8, dtype=np.float64)], cfg)[0]
    ctrl.register_layer_allocation(0, alloc)
    prov = ctrl.as_specmoe_budget_provider()
    mask = prov.get_resident_mask(0)
    assert mask is not None
    assert int(mask.sum()) == 2


@pytest.mark.parametrize("m_tok", [2, 4, 8, 12, 16])
def test_coalesced_and_per_slot_ffn_with_sentinel_drops_parity(m_tok: int) -> None:
    torch.manual_seed(100 + m_tok)
    e_cnt, h_dim, inter = 16, 128, 64
    w13 = torch.randn((e_cnt, 2 * inter, h_dim), dtype=torch.float16) * 0.05
    w2 = torch.randn((e_cnt, h_dim, inter), dtype=torch.float16) * 0.05
    alloc = allocate_mixed_precision_tiers(
        [np.arange(1, e_cnt + 1, dtype=np.float64)],
        MixMoEConfig(hot_ratio=0.25, layer_adaptive=False),
    )[0]
    b13 = MixedPrecisionExpertBankTorch.from_dense(w13, alloc, group_size=64)
    b2 = MixedPrecisionExpertBankTorch.from_dense(w2, alloc, group_size=64)

    x = torch.randn((m_tok, h_dim), dtype=torch.float16)
    e_ids = torch.randint(0, e_cnt, (m_tok, 4), dtype=torch.int32)
    sc = torch.softmax(torch.randn((m_tok, 4), dtype=torch.float32), dim=-1).half()
    # Drop last slot with sentinel -1 and weight 0.0 (SpecMoE post-topK budgeting)
    e_ids[:, -1] = -1
    sc[:, -1] = 0.0
    sc = (sc.float() / sc.float().sum(dim=-1, keepdim=True)).half()

    y_ref = mix_moe_ffn_pytorch(x, e_ids, sc, b13, b2)
    y_coal = triton_mix_moe_ffn(x, e_ids, sc, b13, b2, coalesce_experts=True)
    y_slot = triton_mix_moe_ffn(x, e_ids, sc, b13, b2, coalesce_experts=False)
    assert float((y_ref.float() - y_coal.float()).abs().max().item()) < 2e-3
    assert float((y_ref.float() - y_slot.float()).abs().max().item()) < 2e-3
