"""Unit tests for MixMoEConfig and Phase-2 integration protocols."""
from __future__ import annotations

import pytest

from mixmoe.config import ExpertImportanceProvider, HotMaskBudgetProvider, MixMoEConfig


def test_default_config_and_target_avg_bits() -> None:
    cfg = MixMoEConfig()
    assert cfg.hot_ratio == 0.25
    assert cfg.hot_bits == 4
    assert cfg.cold_bits == 2
    assert cfg.target_avg_bits == pytest.approx(2.5)


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        MixMoEConfig(hot_ratio=1.5)
    with pytest.raises(ValueError):
        MixMoEConfig(hot_bits=2, cold_bits=4)
    with pytest.raises(ValueError):
        MixMoEConfig(hot_group_size=16)


def test_hot_mask_budget_provider_protocol() -> None:
    prov = HotMaskBudgetProvider({0: [True, False, True, False]})
    assert prov.get_resident_mask(0) == [True, False, True, False]
    assert prov.get_resident_mask(1) is None


def test_expert_importance_provider_protocol() -> None:
    class DummyLFU:
        def get_expert_scores(self, layer_idx: int):
            return [1.0, 2.0, 3.0] if layer_idx == 0 else None

    assert isinstance(DummyLFU(), ExpertImportanceProvider)
