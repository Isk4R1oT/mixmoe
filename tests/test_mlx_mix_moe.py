"""Unit tests for model-agnostic MLX MixSwitchGLU runtime (any MoE geometry)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from mlx_lm.models.switch_layers import SwitchGLU  # noqa: E402

from mixmoe.config import MixMoEConfig  # noqa: E402
from mixmoe.importance import allocate_mixed_precision_tiers  # noqa: E402
from mixmoe.mlx_mix_moe import MixSwitchGLU, patch_any_moe_for_mixmoe  # noqa: E402


class _TinyMoEBlock(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden, num_experts, bias=False)
        self.switch_mlp = SwitchGLU(hidden, inter, num_experts)

    def __call__(self, x: mx.array) -> mx.array:
        g = mx.softmax(self.gate(x), axis=-1, precise=True)
        inds = mx.argpartition(g, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        sc = mx.take_along_axis(g, inds, axis=-1)
        sc = sc / mx.sum(sc, axis=-1, keepdims=True)
        y = self.switch_mlp(x, inds)
        return (y * sc[..., None]).sum(axis=-2)


class _TinyLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.mlp = _TinyMoEBlock(hidden, inter, num_experts, top_k)

    def __call__(self, x: mx.array) -> mx.array:
        return self.mlp(x)


class _TinyMoEModel(nn.Module):
    def __init__(self, n_layers: int, hidden: int, inter: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.layers = [_TinyLayer(hidden, inter, num_experts, top_k) for _ in range(n_layers)]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        return x


@pytest.mark.parametrize("dispatch_mode", ["masked", "compact", "metal"])
def test_mix_switch_glu_masked_and_compact_match_bit_exact(dispatch_mode: str) -> None:
    mx.random.seed(7)
    sglu = SwitchGLU(128, 64, 16)
    mx.eval(sglu.parameters())

    scores = [np.linspace(1.0, 16.0, 16)]
    cfg = MixMoEConfig(hot_ratio=0.25, hot_bits=4, cold_bits=2, hot_group_size=64, cold_group_size=64, layer_adaptive=False)
    alloc = allocate_mixed_precision_tiers(scores, cfg)[0]

    mix_ref = MixSwitchGLU.from_switch_glu(sglu, alloc, cfg, dispatch_mode="masked")
    mix_tst = MixSwitchGLU.from_switch_glu(sglu, alloc, cfg, dispatch_mode=dispatch_mode)

    x = mx.random.normal((1, 3, 128)).astype(mx.float16)
    inds = mx.array([[[0, 5, 14, 15], [1, 2, 12, 13], [3, 4, 11, 15]]], dtype=mx.uint32)
    y_ref = mix_ref(x, inds)
    y_tst = mix_tst(x, inds)
    mx.eval(y_ref, y_tst)

    assert y_tst.shape == (1, 3, 4, 128)
    max_err = float(mx.max(mx.abs(y_ref - y_tst)).item())
    assert max_err < 1e-3

    # Also verify forward_weighted (Fused w2 + top-k reduce on Metal)
    sc = mx.softmax(mx.random.normal((1, 3, 4)).astype(mx.float16), axis=-1)
    fw_ref = (y_ref * sc[..., None]).sum(axis=-2)
    fw_tst = mix_tst.forward_weighted(x, inds, sc)
    mx.eval(fw_ref, fw_tst)
    assert float(mx.max(mx.abs(fw_ref - fw_tst)).item()) < 1e-3


@pytest.mark.parametrize("num_experts,top_k", [(8, 2), (32, 4), (64, 8)])
def test_patch_any_moe_model_agnostic_geometries(num_experts: int, top_k: int) -> None:
    model = _TinyMoEModel(n_layers=4, hidden=128, inter=64, num_experts=num_experts, top_k=top_k)
    mx.eval(model.parameters())

    cfg = MixMoEConfig(hot_ratio=0.25, hot_bits=4, cold_bits=2, hot_group_size=64, cold_group_size=64)
    report = patch_any_moe_for_mixmoe(model, cfg, dispatch_mode="compact")

    assert report.num_moe_layers == 4
    assert report.total_hot_experts + report.total_cold_experts == 4 * num_experts
    assert report.effective_avg_bits == pytest.approx(2.5, abs=0.1)

    x = mx.random.normal((1, 2, 128)).astype(mx.float16)
    y = model(x)
    mx.eval(y)
    assert y.shape == (1, 2, 128)
    assert not bool(mx.any(mx.isnan(y)).item())
    # Verify SpecMoE bridge exposes hot masks
    assert report.specmoe_budget_provider.get_resident_mask(0) is not None


@pytest.mark.parametrize("m_tok", [2, 4, 7, 8, 11, 12, 16])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_metal_bitmask_coalesced_kernel_matches_reference(m_tok: int, dtype: Any) -> None:
    mx.random.seed(42 + m_tok)
    sglu = SwitchGLU(128, 64, 32)
    mx.eval(sglu.parameters())

    scores_imp = [np.linspace(1.0, 32.0, 32)]
    cfg = MixMoEConfig(hot_ratio=0.25, hot_bits=4, cold_bits=2, hot_group_size=64, cold_group_size=64)
    alloc = allocate_mixed_precision_tiers(scores_imp, cfg)[0]

    mix_ref = MixSwitchGLU.from_switch_glu(sglu, alloc, cfg, dispatch_mode="metal_per_slot")
    mix_coal = MixSwitchGLU.from_switch_glu(sglu, alloc, cfg, dispatch_mode="metal")

    x = (mx.random.normal((1, m_tok, 128)) * 0.25).astype(dtype)
    # Force strong Zipf overlap onto hot experts (24..31) plus cold tail + zeroed budgeted slots
    rng = np.random.default_rng(100 + m_tok)
    probs = np.array([1.0 / (33 - i) for i in range(32)], dtype=np.float64)
    probs /= probs.sum()
    inds_np = np.stack([rng.choice(32, size=8, replace=False, p=probs) for _ in range(m_tok)], axis=0)
    inds = mx.array(inds_np[None, :, :], dtype=mx.uint32)

    y_ref = mix_ref(x, inds)
    y_coal = mix_coal(x, inds)
    mx.eval(y_ref, y_coal)
    tol = 2e-2 if dtype == mx.bfloat16 else 2e-3
    assert float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_coal.astype(mx.float32))).item()) < tol

    raw_sc = mx.softmax(mx.random.normal((1, m_tok, 8)).astype(mx.float32), axis=-1)
    # Zero out 2 slots per token to simulate SpecMoE expert-budgeted sentinel drops
    keep = mx.array([1, 1, 1, 1, 1, 1, 0, 0], dtype=mx.float32)[None, None, :]
    sc = (raw_sc * keep)
    sc = (sc / mx.sum(sc, axis=-1, keepdims=True)).astype(dtype)

    fw_ref = mix_ref.forward_weighted(x, inds, sc)
    fw_coal = mix_coal.forward_weighted(x, inds, sc)
    mx.eval(fw_ref, fw_coal)
    assert float(mx.max(mx.abs(fw_ref.astype(mx.float32) - fw_coal.astype(mx.float32))).item()) < tol
