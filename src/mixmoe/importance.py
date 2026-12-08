"""Model-agnostic expert importance scoring and global mixed-precision tier allocation.

Works for ANY MoE geometry (`num_experts` from 8 to 512+, arbitrary `top_k`, with or without
shared experts) via either:
1. Calibration-free weight/router proxy (`compute_proxy_importance`), or
2. Fast online router-mass tracking (`ExpertMassTracker`), or
3. External `ExpertImportanceProvider` (e.g. `ExpertFlow` LFU hit counters).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mixmoe.config import MixMoEConfig


@dataclass(frozen=True)
class LayerTierAllocation:
    """Per-layer hot/cold expert assignment and compact slot lookup tables."""

    layer_idx: int
    num_experts: int
    hot_ids: np.ndarray  # [N_hot] int32 sorted
    cold_ids: np.ndarray  # [N_cold] int32 sorted
    is_hot_mask: np.ndarray  # [num_experts] bool
    local_slot: np.ndarray  # [num_experts] int32 (index inside hot or cold bank)

    @property
    def num_hot(self) -> int:
        return int(self.hot_ids.shape[0])

    @property
    def num_cold(self) -> int:
        return int(self.cold_ids.shape[0])


def compute_proxy_importance(
    gate_weight: np.ndarray | None,
    down_weight_norms: np.ndarray | None = None,
    num_experts: int | None = None,
) -> np.ndarray:
    """Calibration-free per-expert importance proxy from router gate and/or expert weight norms.

    Args:
        gate_weight: Router weight matrix of shape `[num_experts, hidden_dim]` (float32/fp16/bf16).
        down_weight_norms: Optional precomputed Frobenius norms `[num_experts]` of `down_proj`.
        num_experts: Fallback expert count if both arrays are None.
    """
    if gate_weight is None and down_weight_norms is None:
        if num_experts is None or num_experts <= 0:
            raise ValueError("Provide gate_weight, down_weight_norms, or positive num_experts")
        return np.ones((num_experts,), dtype=np.float64)

    scores: np.ndarray | None = None
    if gate_weight is not None:
        gw = np.asarray(gate_weight, dtype=np.float64)
        if gw.ndim != 2:
            raise ValueError(f"Expected 2D gate_weight [E, H], got shape {gw.shape}")
        # L2 norm of each expert's router vector measures its routing magnitude / reach
        g_norm = np.linalg.norm(gw, axis=-1)
        g_norm = g_norm / max(1e-12, float(np.mean(g_norm)))
        scores = g_norm

    if down_weight_norms is not None:
        d_norm = np.asarray(down_weight_norms, dtype=np.float64).reshape(-1)
        d_norm = d_norm / max(1e-12, float(np.mean(d_norm)))
        scores = d_norm if scores is None else (scores * d_norm)

    assert scores is not None
    return scores


class ExpertMassTracker:
    """Online accumulator of per-layer router probability mass and activation counts."""

    def __init__(self, num_layers: int, num_experts_per_layer: int | list[int]) -> None:
        if isinstance(num_experts_per_layer, int):
            self._e_counts = [num_experts_per_layer] * num_layers
        else:
            if len(num_experts_per_layer) != num_layers:
                raise ValueError("num_experts_per_layer length must match num_layers")
            self._e_counts = list(num_experts_per_layer)

        self.mass: list[np.ndarray] = [np.zeros((e,), dtype=np.float64) for e in self._e_counts]
        self.counts: list[np.ndarray] = [np.zeros((e,), dtype=np.int64) for e in self._e_counts]

    def observe(self, layer_idx: int, expert_ids: np.ndarray, routing_weights: np.ndarray) -> None:
        ids = np.asarray(expert_ids, dtype=np.int64).reshape(-1)
        wts = np.asarray(routing_weights, dtype=np.float64).reshape(-1)
        valid = (ids >= 0) & (ids < self._e_counts[layer_idx])
        np.add.at(self.counts[layer_idx], ids[valid], 1)
        np.add.at(self.mass[layer_idx], ids[valid], wts[valid])

    def get_expert_scores(self, layer_idx: int) -> np.ndarray:
        return self.mass[layer_idx].copy()

    def coverage_summary(self, allocations: list[LayerTierAllocation]) -> tuple[float, float]:
        """Return `(mean_activation_coverage, mean_mass_coverage)` across all tracked layers."""
        act_covs: list[float] = []
        mass_covs: list[float] = []
        for alloc in allocations:
            c = self.counts[alloc.layer_idx]
            m = self.mass[alloc.layer_idx]
            if c.sum() > 0:
                act_covs.append(float(c[alloc.is_hot_mask].sum() / c.sum()))
            if m.sum() > 0:
                mass_covs.append(float(m[alloc.is_hot_mask].sum() / m.sum()))
        return (
            float(np.mean(act_covs)) if act_covs else 0.0,
            float(np.mean(mass_covs)) if mass_covs else 0.0,
        )


def allocate_mixed_precision_tiers(
    importance_per_layer: list[np.ndarray],
    config: MixMoEConfig,
) -> list[LayerTierAllocation]:
    """Assign each expert in each layer to the Hot (`hot_bits`) or Cold (`cold_bits`) tier.

    Supports heterogeneous `num_experts` across layers and optional boundary-layer boost
    while keeping global average bitwidth anchored to `config.hot_ratio`.
    """
    n_layers = len(importance_per_layer)
    if n_layers == 0:
        return []

    # Compute per-layer target hot counts
    layer_ratios = np.full((n_layers,), config.hot_ratio, dtype=np.float64)
    if config.layer_adaptive and n_layers >= 4 and 0.0 < config.hot_ratio < 1.0:
        # Gently boost first 2 and last 2 MoE layers (higher quantization sensitivity)
        # while trimming middle layers so the global mean ratio stays exact.
        boost = min(config.boundary_boost, 1.0 - config.hot_ratio, config.hot_ratio)
        n_edge = min(2, n_layers // 4)
        n_mid = n_layers - 2 * n_edge
        if n_mid > 0 and boost > 0.0:
            edge_idx = list(range(n_edge)) + list(range(n_layers - n_edge, n_layers))
            mid_idx = list(range(n_edge, n_layers - n_edge))
            layer_ratios[edge_idx] = np.clip(config.hot_ratio + boost, 0.0, 1.0)
            trim = (2 * n_edge * boost) / n_mid
            layer_ratios[mid_idx] = np.clip(config.hot_ratio - trim, 0.0, 1.0)

    allocations: list[LayerTierAllocation] = []
    for l_idx, raw_scores in enumerate(importance_per_layer):
        scores = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
        e_cnt = int(scores.shape[0])
        k_hot = int(round(e_cnt * float(layer_ratios[l_idx])))
        k_hot = max(0, min(e_cnt, k_hot))

        # Stable descending sort by importance score
        order = np.argsort(-scores, kind="mergesort")
        hot_ids = np.sort(order[:k_hot]).astype(np.int32)
        cold_ids = np.sort(order[k_hot:]).astype(np.int32)

        is_hot = np.zeros((e_cnt,), dtype=np.bool_)
        is_hot[hot_ids] = True

        local_slot = np.zeros((e_cnt,), dtype=np.int32)
        local_slot[hot_ids] = np.arange(k_hot, dtype=np.int32)
        local_slot[cold_ids] = np.arange(e_cnt - k_hot, dtype=np.int32)

        allocations.append(
            LayerTierAllocation(
                layer_idx=l_idx,
                num_experts=e_cnt,
                hot_ids=hot_ids,
                cold_ids=cold_ids,
                is_hot_mask=is_hot,
                local_slot=local_slot,
            )
        )

    return allocations
