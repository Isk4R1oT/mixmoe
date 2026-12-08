"""Unit tests for model-agnostic MixMoE importance scoring and tier allocation."""
from __future__ import annotations

import numpy as np
import pytest

from mixmoe.config import MixMoEConfig
from mixmoe.importance import (
    ExpertMassTracker,
    allocate_mixed_precision_tiers,
    compute_proxy_importance,
)


@pytest.mark.parametrize("num_experts", [8, 16, 32, 64, 128, 256, 512])
def test_allocator_works_for_any_moe_expert_count(num_experts: int) -> None:
    rng = np.random.default_rng(42)
    scores = [rng.exponential(scale=1.0, size=num_experts) for _ in range(8)]
    cfg = MixMoEConfig(hot_ratio=0.25, layer_adaptive=True, boundary_boost=0.10)
    allocs = allocate_mixed_precision_tiers(scores, cfg)

    assert len(allocs) == 8
    total_hot = 0
    for a in allocs:
        assert a.num_hot + a.num_cold == num_experts
        assert int(a.is_hot_mask.sum()) == a.num_hot
        # Verify bijection of local slots within each tier
        assert set(a.local_slot[a.hot_ids].tolist()) == set(range(a.num_hot))
        assert set(a.local_slot[a.cold_ids].tolist()) == set(range(a.num_cold))
        total_hot += a.num_hot

    # Global average hot ratio preserved close to 0.25
    assert total_hot / (8 * num_experts) == pytest.approx(0.25, abs=0.02)
    # Boundary layers get >= hot experts than middle layers
    assert allocs[0].num_hot >= allocs[4].num_hot
    assert allocs[-1].num_hot >= allocs[4].num_hot


def test_compute_proxy_importance_combines_gate_and_down_norms() -> None:
    gate_w = np.array([[1.0, 0.0], [3.0, 4.0], [0.5, 0.0]], dtype=np.float32)
    down_n = np.array([1.0, 2.0, 1.0], dtype=np.float32)
    scores = compute_proxy_importance(gate_w, down_n)
    assert scores.shape == (3,)
    assert int(np.argmax(scores)) == 1


def test_expert_mass_tracker_zipf_coverage() -> None:
    tracker = ExpertMassTracker(num_layers=2, num_experts_per_layer=16)
    # Concentrate 90% of mass on experts 0..3
    for l_idx in range(2):
        tracker.observe(l_idx, np.array([0, 1, 2, 3]), np.array([0.30, 0.25, 0.20, 0.15]))
        tracker.observe(l_idx, np.array([4, 5, 6, 7]), np.array([0.025, 0.025, 0.025, 0.025]))

    allocs = allocate_mixed_precision_tiers(
        [tracker.get_expert_scores(0), tracker.get_expert_scores(1)],
        MixMoEConfig(hot_ratio=0.25, layer_adaptive=False),
    )
    act_cov, mass_cov = tracker.coverage_summary(allocs)
    assert act_cov == pytest.approx(0.50)
    assert mass_cov == pytest.approx(0.90)
