"""Zero-fork vLLM plugin (`VLLM_PLUGINS=mixmoe`) for Mixed-Precision Per-Expert MoE Quantization.

Exposes:
- `MixMoEPluginController`: manages per-layer `MixedPrecisionExpertBankTorch` banks and
  publishes `HotMaskBudgetProvider` for Phase-2 `moe-serve` integration with `SpecMoE`.
- `register()`: standard `vllm.general_plugins` entry point.
"""
from __future__ import annotations

import logging
from typing import Any

from mixmoe.config import HotMaskBudgetProvider, MixMoEConfig
from mixmoe.importance import LayerTierAllocation

logger = logging.getLogger("mixmoe.vllm_plugin")


class MixMoEPluginController:
    """Runtime controller attaching MixMoE hot/cold expert banks to any vLLM MoE runner."""

    def __init__(self, config: MixMoEConfig | None = None) -> None:
        self.config = config or MixMoEConfig.from_env()
        self.allocations: dict[int, LayerTierAllocation] = {}
        self._hot_masks: dict[int, Any] = {}

    def register_layer_allocation(self, layer_idx: int, allocation: LayerTierAllocation, hot_mask: Any = None) -> None:
        self.allocations[layer_idx] = allocation
        self._hot_masks[layer_idx] = hot_mask if hot_mask is not None else allocation.is_hot_mask

    def as_specmoe_budget_provider(self) -> HotMaskBudgetProvider:
        """Expose MixMoE's hot-expert masks as a `SpecMoE` `ExpertBudgetProvider`."""
        return HotMaskBudgetProvider(self._hot_masks)


_GLOBAL_CONTROLLER: MixMoEPluginController | None = None


def get_global_controller() -> MixMoEPluginController:
    global _GLOBAL_CONTROLLER
    if _GLOBAL_CONTROLLER is None:
        _GLOBAL_CONTROLLER = MixMoEPluginController()
    return _GLOBAL_CONTROLLER


def register() -> None:
    """vLLM general plugin entry point (`VLLM_PLUGINS=mixmoe`)."""
    cfg = MixMoEConfig.from_env()
    if not cfg.enabled:
        logger.info("MixMoE plugin disabled via MIXMOE_ENABLE=0")
        return
    ctrl = get_global_controller()
    ctrl.config = cfg
    logger.info(
        "MixMoE vLLM plugin registered (hot_ratio=%.2f, hot=%dbit, cold=%dbit, target=%.2f b/w)",
        cfg.hot_ratio,
        cfg.hot_bits,
        cfg.cold_bits,
        cfg.target_avg_bits,
    )
