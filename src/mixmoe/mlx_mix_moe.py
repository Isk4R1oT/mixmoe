"""Model-Agnostic Mixed-Precision Per-Expert MoE Runtime for Apple Silicon (MLX Metal).

Replaces any `mlx-lm` `SwitchGLU` (Qwen3/3.5/3.6, DeepSeek, Mixtral, GPT-OSS, GLM, Llama-4)
with `MixSwitchGLU`: dual-bank Fused `w13` (`hot_bits=4` for hot experts, `cold_bits=2` for
cold experts) using native Apple Silicon `mx.gather_qmm` with zero weight duplication.

100% composable with `SpecMoE` (`patch_any_moe_for_specmoe`) and `ExpertFlow`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mixmoe.config import ExpertImportanceProvider, HotMaskBudgetProvider, MixMoEConfig
from mixmoe.importance import (
    ExpertMassTracker,
    LayerTierAllocation,
    allocate_mixed_precision_tiers,
    compute_proxy_importance,
)


def _dequantize_linear_weight(proj: nn.Module) -> mx.array:
    """Return dense float16/bfloat16 weight tensor `[E, out_dim, in_dim]` from any SwitchLinear."""
    if hasattr(proj, "scales") and hasattr(proj, "bits") and hasattr(proj, "group_size"):
        return mx.dequantize(
            proj.weight,
            proj.scales,
            getattr(proj, "biases", None),
            group_size=proj.group_size,
            bits=proj.bits,
            mode=getattr(proj, "mode", "affine"),
        )
    return proj.weight


def _dequantize_gate_weight(gate: nn.Module) -> np.ndarray | None:
    """Extract dense `[E, hidden_dim]` router gate weight as float32 numpy array."""
    if not hasattr(gate, "weight"):
        return None
    if hasattr(gate, "scales") and hasattr(gate, "bits") and hasattr(gate, "group_size"):
        w = mx.dequantize(
            gate.weight,
            gate.scales,
            getattr(gate, "biases", None),
            group_size=gate.group_size,
            bits=gate.bits,
            mode=getattr(gate, "mode", "affine"),
        )
    else:
        w = gate.weight
    return np.array(w.astype(mx.float32))


class _QuantizedExpertBank(nn.Module):
    """Fused w13 (gate+up) + w2 quantized expert bank for a single precision tier."""

    def __init__(
        self,
        w13: mx.array,
        w2: mx.array,
        *,
        bits: int,
        group_size: int,
        inter_dim: int,
    ) -> None:
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        self.inter_dim = inter_dim
        self.num_experts = int(w13.shape[0])

        q13, s13, b13 = mx.quantize(w13, group_size=group_size, bits=bits)
        q2, s2, b2 = mx.quantize(w2, group_size=group_size, bits=bits)
        self.w13_w = q13
        self.w13_s = s13
        self.w13_b = b13
        self.w2_w = q2
        self.w2_s = s2
        self.w2_b = b2
        self.freeze()

    def forward_slots(self, x_flat: mx.array, slot_ids: mx.array) -> mx.array:
        """Compute SwiGLU FFN for flat inputs `x_flat: [N, 1, 1, H]` and `slot_ids: [N]` -> `[N, 1, H]`."""
        u13 = mx.gather_qmm(
            x_flat,
            self.w13_w,
            self.w13_s,
            self.w13_b,
            rhs_indices=slot_ids,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )
        gate_out = u13[..., : self.inter_dim]
        up_out = u13[..., self.inter_dim :]
        act = nn.silu(gate_out) * up_out
        return mx.gather_qmm(
            act,
            self.w2_w,
            self.w2_s,
            self.w2_b,
            rhs_indices=slot_ids,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )

    def nbytes(self) -> int:
        return int(
            self.w13_w.nbytes
            + self.w13_s.nbytes
            + self.w13_b.nbytes
            + self.w2_w.nbytes
            + self.w2_s.nbytes
            + self.w2_b.nbytes
        )


class MixSwitchGLU(nn.Module):
    """Drop-in mixed-precision replacement for `mlx_lm.models.switch_layers.SwitchGLU`.

    Stores hot experts in `hot_bits` (default 4-bit) and cold experts in `cold_bits` (default 2-bit),
    with fused `w13` (gate + up) projections in both banks.
    """

    def __init__(
        self,
        hot_bank: _QuantizedExpertBank | None,
        cold_bank: _QuantizedExpertBank | None,
        allocation: LayerTierAllocation,
        *,
        dispatch_mode: str = "metal",
    ) -> None:
        super().__init__()
        self.hot_bank = hot_bank
        self.cold_bank = cold_bank
        self.allocation = allocation
        self.dispatch_mode = dispatch_mode
        self.is_hot_lut = mx.array(allocation.is_hot_mask, dtype=mx.bool_)
        self.is_hot_u32 = mx.array(allocation.is_hot_mask.astype(np.uint32), dtype=mx.uint32)
        self.slot_lut = mx.array(allocation.local_slot, dtype=mx.uint32)
        self.inter_dim = (
            hot_bank.inter_dim
            if hot_bank is not None
            else (cold_bank.inter_dim if cold_bank is not None else 0)
        )
        self.out_dim = (
            int(hot_bank.w2_w.shape[1])
            if hot_bank is not None
            else (int(cold_bank.w2_w.shape[1]) if cold_bank is not None else 0)
        )
        self.freeze()

    @classmethod
    def from_switch_glu(
        cls,
        switch_mlp: nn.Module,
        allocation: LayerTierAllocation,
        config: MixMoEConfig,
        *,
        dispatch_mode: str = "metal",
    ) -> MixSwitchGLU:
        """Convert an existing `SwitchGLU` (or fused `SwitchGLU`) layer-by-layer into `MixSwitchGLU`."""
        if hasattr(switch_mlp, "gate_proj") and hasattr(switch_mlp, "up_proj"):
            w_gate = _dequantize_linear_weight(switch_mlp.gate_proj)
            w_up = _dequantize_linear_weight(switch_mlp.up_proj)
            inter_dim = int(w_gate.shape[1])
            w13 = mx.concatenate([w_gate, w_up], axis=1)
        elif hasattr(switch_mlp, "w13"):
            w13 = _dequantize_linear_weight(switch_mlp.w13)
            inter_dim = int(w13.shape[1]) // 2
        else:
            raise AttributeError("Unsupported switch_mlp: expected gate_proj+up_proj or w13")

        down_mod = getattr(switch_mlp, "down_proj", None) or getattr(switch_mlp, "w2", None)
        if down_mod is None:
            raise AttributeError("Unsupported switch_mlp: expected down_proj or w2")
        w2 = _dequantize_linear_weight(down_mod)

        hot_bank: _QuantizedExpertBank | None = None
        if allocation.num_hot > 0:
            h_idx = mx.array(allocation.hot_ids, dtype=mx.int32)
            hot_bank = _QuantizedExpertBank(
                w13[h_idx],
                w2[h_idx],
                bits=config.hot_bits,
                group_size=config.hot_group_size,
                inter_dim=inter_dim,
            )

        cold_bank: _QuantizedExpertBank | None = None
        if allocation.num_cold > 0:
            c_idx = mx.array(allocation.cold_ids, dtype=mx.int32)
            cold_bank = _QuantizedExpertBank(
                w13[c_idx],
                w2[c_idx],
                bits=config.cold_bits,
                group_size=config.cold_group_size,
                inter_dim=inter_dim,
            )

        mod = cls(hot_bank, cold_bank, allocation, dispatch_mode=dispatch_mode)
        mx.eval(mod.parameters())
        return mod

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        # Match mlx_lm SwitchGLU contract:
        # x: [..., H] -> output: [..., K, H] where indices: [..., K]
        orig_prefix = indices.shape[:-1]
        k = int(indices.shape[-1])
        h_dim = int(x.shape[-1])

        # Expand x to [..., 1, 1, H] for gather_qmm compatibility
        if self.cold_bank is None:
            assert self.hot_bank is not None
            x_exp = mx.expand_dims(x, (-2, -3))
            out = self.hot_bank.forward_slots(x_exp, self.slot_lut[indices])
            return out.squeeze(-2)

        if self.hot_bank is None:
            x_exp = mx.expand_dims(x, (-2, -3))
            out = self.cold_bank.forward_slots(x_exp, self.slot_lut[indices])
            return out.squeeze(-2)

        num_tok = int(np.prod(orig_prefix))
        if (
            self.dispatch_mode in ("metal", "metal_per_slot")
            and self.hot_bank.bits == 4
            and self.cold_bank.bits == 2
            and self.hot_bank.group_size == 64
            and self.cold_bank.group_size == 64
        ):
            if self.dispatch_mode == "metal" and num_tok >= 6 and num_tok * k <= 256:
                from mixmoe.mlx_metal_kernel import metal_mix_coalesced_ffn_gs64

                return metal_mix_coalesced_ffn_gs64(
                    x,
                    indices,
                    self.is_hot_u32,
                    self.slot_lut,
                    self.hot_bank.w13_w,
                    self.hot_bank.w13_s,
                    self.hot_bank.w13_b,
                    self.cold_bank.w13_w,
                    self.cold_bank.w13_s,
                    self.cold_bank.w13_b,
                    self.hot_bank.w2_w,
                    self.hot_bank.w2_s,
                    self.hot_bank.w2_b,
                    self.cold_bank.w2_w,
                    self.cold_bank.w2_s,
                    self.cold_bank.w2_b,
                    inter_dim=self.inter_dim,
                    in_dim=h_dim,
                    out_dim=self.out_dim,
                )

            from mixmoe.mlx_metal_kernel import metal_mix_qmv_gs64, metal_mix_w13_swiglu_gs64

            act = metal_mix_w13_swiglu_gs64(
                x,
                indices,
                self.is_hot_u32,
                self.slot_lut,
                self.hot_bank.w13_w,
                self.hot_bank.w13_s,
                self.hot_bank.w13_b,
                self.cold_bank.w13_w,
                self.cold_bank.w13_s,
                self.cold_bank.w13_b,
                inter_dim=self.inter_dim,
                in_dim=h_dim,
            )
            return metal_mix_qmv_gs64(
                act,
                indices,
                self.is_hot_u32,
                self.slot_lut,
                self.hot_bank.w2_w,
                self.hot_bank.w2_s,
                self.hot_bank.w2_b,
                self.cold_bank.w2_w,
                self.cold_bank.w2_s,
                self.cold_bank.w2_b,
                out_dim=self.out_dim,
                in_dim=self.inter_dim,
                x_stride_div=1,
            )

        is_hot = self.is_hot_lut[indices]  # [..., K] bool
        local_slots = self.slot_lut[indices]  # [..., K] uint32

        if self.dispatch_mode == "compact":
            # Exact slot compaction: 0 wasted DRAM reads on inactive tier slots
            n_tok = int(np.prod(orig_prefix))
            x_2d = x.reshape(n_tok, h_dim)
            is_hot_flat = np.array(is_hot.reshape(-1))
            slots_flat = np.array(local_slots.reshape(-1))
            tok_idx = np.repeat(np.arange(n_tok, dtype=np.int32), k)

            hot_pos = np.nonzero(is_hot_flat)[0]
            cold_pos = np.nonzero(~is_hot_flat)[0]
            out_flat = mx.zeros((n_tok * k, h_dim), dtype=x.dtype)

            if hot_pos.size > 0:
                h_tok = mx.array(tok_idx[hot_pos], dtype=mx.int32)
                h_x = x_2d[h_tok][:, None, :]
                h_s = mx.array(slots_flat[hot_pos], dtype=mx.uint32)
                h_y = self.hot_bank.forward_slots(h_x, h_s).reshape(-1, h_dim)
                out_flat = out_flat.at[mx.array(hot_pos, dtype=mx.int32)].add(h_y)

            if cold_pos.size > 0:
                c_tok = mx.array(tok_idx[cold_pos], dtype=mx.int32)
                c_x = x_2d[c_tok][:, None, :]
                c_s = mx.array(slots_flat[cold_pos], dtype=mx.uint32)
                c_y = self.cold_bank.forward_slots(c_x, c_s).reshape(-1, h_dim)
                out_flat = out_flat.at[mx.array(cold_pos, dtype=mx.int32)].add(c_y)

            return out_flat.reshape(*orig_prefix, k, h_dim)

        # Default zero-sync pure-GPU masked path:
        # Inactive slots point to L2-hot anchor slot 0 and are masked out in registers.
        x_exp = mx.expand_dims(x, (-2, -3))
        zero_slot = mx.zeros_like(local_slots)
        hot_slots = mx.where(is_hot, local_slots, zero_slot)
        cold_slots = mx.where(is_hot, zero_slot, local_slots)

        hot_out = self.hot_bank.forward_slots(x_exp, hot_slots).squeeze(-2)
        cold_out = self.cold_bank.forward_slots(x_exp, cold_slots).squeeze(-2)
        return mx.where(is_hot[..., None], hot_out, cold_out)

    def forward_weighted(self, x: mx.array, indices: mx.array, scores: mx.array) -> mx.array:
        """Fused MoE FFN + weighted top-k reduction (`[..., H]`), skipping zero-score slots on Metal."""
        orig_prefix = indices.shape[:-1]
        num_tok = int(np.prod(orig_prefix))
        k = int(indices.shape[-1])
        if (
            self.dispatch_mode in ("metal", "metal_per_slot")
            and num_tok >= 2
            and self.hot_bank is not None
            and self.cold_bank is not None
            and self.hot_bank.bits == 4
            and self.cold_bank.bits == 2
            and self.hot_bank.group_size == 64
            and self.cold_bank.group_size == 64
        ):
            if self.dispatch_mode == "metal" and num_tok >= 6 and num_tok * k <= 256:
                from mixmoe.mlx_metal_kernel import metal_mix_coalesced_ffn_gs64

                return metal_mix_coalesced_ffn_gs64(
                    x,
                    indices,
                    self.is_hot_u32,
                    self.slot_lut,
                    self.hot_bank.w13_w,
                    self.hot_bank.w13_s,
                    self.hot_bank.w13_b,
                    self.cold_bank.w13_w,
                    self.cold_bank.w13_s,
                    self.cold_bank.w13_b,
                    self.hot_bank.w2_w,
                    self.hot_bank.w2_s,
                    self.hot_bank.w2_b,
                    self.cold_bank.w2_w,
                    self.cold_bank.w2_s,
                    self.cold_bank.w2_b,
                    inter_dim=self.inter_dim,
                    in_dim=int(x.shape[-1]),
                    out_dim=self.out_dim,
                    scores=scores,
                )

            from mixmoe.mlx_metal_kernel import metal_mix_w2_reduce_gs64, metal_mix_w13_swiglu_gs64

            act = metal_mix_w13_swiglu_gs64(
                x,
                indices,
                self.is_hot_u32,
                self.slot_lut,
                self.hot_bank.w13_w,
                self.hot_bank.w13_s,
                self.hot_bank.w13_b,
                self.cold_bank.w13_w,
                self.cold_bank.w13_s,
                self.cold_bank.w13_b,
                inter_dim=self.inter_dim,
                in_dim=int(x.shape[-1]),
                scores=scores,
            )
            return metal_mix_w2_reduce_gs64(
                act,
                indices,
                scores,
                self.is_hot_u32,
                self.slot_lut,
                self.hot_bank.w2_w,
                self.hot_bank.w2_s,
                self.hot_bank.w2_b,
                self.cold_bank.w2_w,
                self.cold_bank.w2_s,
                self.cold_bank.w2_b,
                out_dim=self.out_dim,
                in_dim=self.inter_dim,
            )
        y = self(x, indices)
        return (y * scores[..., None]).sum(axis=-2)

    def nbytes(self) -> int:
        total = int(self.is_hot_lut.nbytes + self.slot_lut.nbytes)
        if self.hot_bank is not None:
            total += self.hot_bank.nbytes()
        if self.cold_bank is not None:
            total += self.cold_bank.nbytes()
        return total


def _discover_moe_blocks(model: nn.Module) -> list[tuple[int, nn.Module]]:
    """Model-agnostic discovery of all MoE MLP blocks (`switch_mlp` + `gate`) in any MLX model."""
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    layers = getattr(inner, "layers", [])
    found: list[tuple[int, nn.Module]] = []
    for l_idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        # Unwrap SpecMoE wrapper if already patched
        inner_mlp = getattr(mlp, "orig", mlp) if mlp is not None else None
        if inner_mlp is not None and hasattr(inner_mlp, "switch_mlp") and hasattr(inner_mlp, "gate"):
            found.append((l_idx, inner_mlp))
    return found


def calibrate_mlx_moe_online(
    model: nn.Module,
    tokenizer: Any,
    calibration_texts: list[str],
    *,
    max_tokens_per_text: int = 256,
) -> ExpertMassTracker:
    """Fast (~5-10s) online router-mass calibration on any MLX MoE model."""
    from mlx_lm.models.cache import make_prompt_cache

    blocks = _discover_moe_blocks(model)
    if not blocks:
        raise ValueError("No MoE blocks with `switch_mlp` and `gate` found in model")

    e_counts = [int(getattr(m, "num_experts", m.gate.weight.shape[0])) for _, m in blocks]
    tracker = ExpertMassTracker(num_layers=len(blocks), num_experts_per_layer=e_counts)

    # Temporarily intercept router outputs without modifying model structure
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    layers = getattr(inner, "layers", [])
    saved_mlps: dict[int, nn.Module] = {}

    class _CalibProbe(nn.Module):
        def __init__(self, orig_mlp: nn.Module, moe_idx: int) -> None:
            super().__init__()
            self.orig = orig_mlp
            self.moe_idx = moe_idx
            self.top_k = int(getattr(orig_mlp, "top_k", 8))

        def __call__(self, x: mx.array) -> mx.array:
            g = mx.softmax(self.orig.gate(x), axis=-1, precise=True)
            inds = mx.argpartition(g, kth=-self.top_k, axis=-1)[..., -self.top_k :]
            sc = mx.take_along_axis(g, inds, axis=-1)
            sc = sc / mx.sum(sc, axis=-1, keepdims=True)
            tracker.observe(
                self.moe_idx,
                np.array(inds.reshape(-1)),
                np.array(sc.reshape(-1).astype(mx.float32)),
            )
            return self.orig(x)

    for moe_i, (l_idx, _) in enumerate(blocks):
        saved_mlps[l_idx] = layers[l_idx].mlp
        layers[l_idx].mlp = _CalibProbe(saved_mlps[l_idx], moe_i)

    try:
        for text in calibration_texts:
            ids = tokenizer.encode(text)[:max_tokens_per_text]
            if not ids:
                continue
            cache = make_prompt_cache(model)
            for pos in range(0, len(ids), 64):
                out = model(mx.array([ids[pos : pos + 64]]), cache=cache)
                mx.eval(out, *[c.state for c in cache if hasattr(c, "state")])
    finally:
        for l_idx, orig_m in saved_mlps.items():
            layers[l_idx].mlp = orig_m

    return tracker


@dataclass
class MixMoEPatchReport:
    """Summary of a model-agnostic `patch_any_moe_for_mixmoe` conversion."""

    num_moe_layers: int
    total_hot_experts: int
    total_cold_experts: int
    effective_avg_bits: float
    moe_weight_gib: float
    allocations: list[LayerTierAllocation]
    specmoe_budget_provider: HotMaskBudgetProvider


def patch_any_moe_for_mixmoe(
    model: nn.Module,
    config: MixMoEConfig,
    *,
    importance_provider: ExpertImportanceProvider | None = None,
    dispatch_mode: str = "metal",
) -> MixMoEPatchReport:
    """Convert ANY MLX MoE model in-place (layer-by-layer) to Mixed-Precision `MixSwitchGLU`.

    Returns a `MixMoEPatchReport` including `specmoe_budget_provider` for direct Phase-2
    integration with `SpecMoE`.
    """
    blocks = _discover_moe_blocks(model)
    if not blocks:
        raise ValueError("No MoE blocks (`switch_mlp` + `gate`) found in model")

    # 1. Compute per-layer expert importance scores
    scores_per_layer: list[np.ndarray] = []
    for moe_i, (_, mlp) in enumerate(blocks):
        ext = importance_provider.get_expert_scores(moe_i) if importance_provider is not None else None
        if ext is not None:
            scores_per_layer.append(np.asarray(ext, dtype=np.float64))
        else:
            gw = _dequantize_gate_weight(mlp.gate)
            e_cnt = int(getattr(mlp, "num_experts", gw.shape[0] if gw is not None else 8))
            scores_per_layer.append(compute_proxy_importance(gw, num_experts=e_cnt))

    # 2. Allocate hot/cold tiers globally
    allocations = allocate_mixed_precision_tiers(scores_per_layer, config)

    # 3. Convert layer-by-layer to avoid peak RAM spikes on 24GB unified memory
    total_bytes = 0
    total_hot = 0
    total_cold = 0
    hot_masks: dict[int, mx.array] = {}

    for (l_idx, mlp), alloc in zip(blocks, allocations, strict=True):
        mix_glu = MixSwitchGLU.from_switch_glu(
            mlp.switch_mlp,
            alloc,
            config,
            dispatch_mode=dispatch_mode,
        )
        mlp.switch_mlp = mix_glu
        total_bytes += mix_glu.nbytes()
        total_hot += alloc.num_hot
        total_cold += alloc.num_cold
        hot_masks[l_idx] = mix_glu.is_hot_lut
        mx.clear_cache()

    total_e = max(1, total_hot + total_cold)
    eff_bits = (total_hot * config.hot_bits + total_cold * config.cold_bits) / total_e
    return MixMoEPatchReport(
        num_moe_layers=len(blocks),
        total_hot_experts=total_hot,
        total_cold_experts=total_cold,
        effective_avg_bits=round(eff_bits, 3),
        moe_weight_gib=round(total_bytes / (1024.0**3), 3),
        allocations=allocations,
        specmoe_budget_provider=HotMaskBudgetProvider(hot_masks),
    )


def load_mlx_moe_as_mixmoe(
    model_path: str | Any,
    config: MixMoEConfig,
    *,
    importance_provider: ExpertImportanceProvider | None = None,
    dispatch_mode: str = "metal",
) -> tuple[nn.Module, Any, MixMoEPatchReport]:
    """Streaming lazy loader that converts ANY HuggingFace/MLX MoE checkpoint directly into
    `MixSwitchGLU` layer-by-layer without ever materializing full 4-bit MoE weights in RAM.
    """
    from pathlib import Path

    from mlx_lm.utils import load_model, load_tokenizer

    p = Path(model_path)
    model, _ = load_model(p, lazy=True)
    tok = load_tokenizer(p)
    report = patch_any_moe_for_mixmoe(
        model,
        config,
        importance_provider=importance_provider,
        dispatch_mode=dispatch_mode,
    )
    mx.eval(model.parameters())
    mx.clear_cache()
    return model, tok, report
