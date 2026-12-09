"""MixMoE: Model-Agnostic Mixed-Precision Per-Expert Quantization Runtime (4-bit Hot / 2-bit Cold)."""
from __future__ import annotations

from mixmoe.config import ExpertImportanceProvider, HotMaskBudgetProvider, MixMoEConfig
from mixmoe.importance import (
    ExpertMassTracker,
    LayerTierAllocation,
    allocate_mixed_precision_tiers,
    compute_proxy_importance,
)

__all__ = [
    "ExpertImportanceProvider",
    "ExpertMassTracker",
    "HotMaskBudgetProvider",
    "LayerTierAllocation",
    "MixMoEConfig",
    "allocate_mixed_precision_tiers",
    "compute_proxy_importance",
]
__version__ = "0.2.0"
