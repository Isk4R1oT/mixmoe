"""Configuration and Phase-2 `moe-serve` integration protocols for MixMoE."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

CalibrationMode = Literal["proxy", "online"]


@runtime_checkable
class ExpertImportanceProvider(Protocol):
    """Phase-2 integration seam allowing external engines (e.g. `ExpertFlow` LFU cache)
    to supply live per-layer expert importance scores to `MixMoE`.
    """

    def get_expert_scores(self, layer_idx: int) -> Any | None:
        """Return a 1D score array/tensor of shape `[num_experts]` (higher = hotter), or `None`."""
        ...


class HotMaskBudgetProvider:
    """Adapter exposing `MixMoE`'s hot-expert mask as a `SpecMoE` `ExpertBudgetProvider`.

    In `moe-serve`, passing this adapter to `SpecMoE` biases speculative verification budgets
    toward 4-bit high-precision hot experts.
    """

    def __init__(self, hot_masks: dict[int, Any]) -> None:
        self._hot_masks = hot_masks

    def get_resident_mask(self, layer_idx: int) -> Any | None:
        return self._hot_masks.get(layer_idx)


@dataclass
class MixMoEConfig:
    """Model-agnostic configuration for Mixed-Precision Per-Expert Quantization."""

    enabled: bool = True
    hot_ratio: float = 0.25
    hot_bits: int = 4
    cold_bits: int = 2
    hot_group_size: int = 64
    cold_group_size: int = 64
    layer_adaptive: bool = True
    boundary_boost: float = 0.10
    calibration_mode: CalibrationMode = "proxy"
    fuse_w13: bool = True

    def __post_init__(self) -> None:
        if not (0.0 <= self.hot_ratio <= 1.0):
            raise ValueError(f"hot_ratio must be in [0.0, 1.0], got {self.hot_ratio}")
        if self.hot_bits not in (2, 3, 4, 8) or self.cold_bits not in (2, 3, 4, 8):
            raise ValueError(f"Supported bitwidths are (2, 3, 4, 8), got hot={self.hot_bits}, cold={self.cold_bits}")
        if self.hot_bits < self.cold_bits:
            raise ValueError(f"hot_bits ({self.hot_bits}) must be >= cold_bits ({self.cold_bits})")
        if self.hot_group_size not in (32, 64, 128) or self.cold_group_size not in (32, 64, 128):
            raise ValueError("group_size must be one of (32, 64, 128)")
        if self.calibration_mode not in ("proxy", "online"):
            raise ValueError(f"calibration_mode must be 'proxy' or 'online', got {self.calibration_mode!r}")

    @property
    def target_avg_bits(self) -> float:
        return self.hot_ratio * self.hot_bits + (1.0 - self.hot_ratio) * self.cold_bits

    @classmethod
    def from_env(cls) -> MixMoEConfig:
        return cls(
            enabled=os.getenv("MIXMOE_ENABLE", "1").lower() not in ("0", "false", "no"),
            hot_ratio=float(os.getenv("MIXMOE_HOT_RATIO", "0.25")),
            hot_bits=int(os.getenv("MIXMOE_HOT_BITS", "4")),
            cold_bits=int(os.getenv("MIXMOE_COLD_BITS", "2")),
            hot_group_size=int(os.getenv("MIXMOE_HOT_GS", "64")),
            cold_group_size=int(os.getenv("MIXMOE_COLD_GS", "64")),
            layer_adaptive=os.getenv("MIXMOE_LAYER_ADAPTIVE", "1").lower() not in ("0", "false", "no"),
            calibration_mode=os.getenv("MIXMOE_CALIBRATION", "proxy"),  # type: ignore[arg-type]
        )
