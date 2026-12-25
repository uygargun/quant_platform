"""Deprecated execution-model names, kept for backward compatibility.

The engine implements one execution model: fill at the next bar's open.
``ExecutionModel`` is the canonical descriptor from ``models.institutional``,
re-exported unchanged. The four named subclasses never changed any fill and
are deprecated; services accept only the next-open model and reject the
others (``services.config_builder.ensure_supported_execution_model``).
"""
from __future__ import annotations

import warnings

from models.institutional import ExecutionModel

__all__ = [
    "ExecutionModel", "NextOpenExecution", "SpreadExecution",
    "VolumeParticipationExecution", "ImpactExecution",
]


def _deprecated(name: str, hint: str) -> None:
    warnings.warn(f"engine.{name} is deprecated and will be removed; {hint}",
                  DeprecationWarning, stacklevel=3)


class NextOpenExecution(ExecutionModel):
    def __init__(self) -> None:
        _deprecated("NextOpenExecution",
                    "use ExecutionModel() (next-open is the default)")
        super().__init__("next_open", {})


class SpreadExecution(ExecutionModel):
    def __init__(self, spread_bps: float = 0.0) -> None:
        _deprecated("SpreadExecution", "never implemented by the engine; "
                    "use cost_model_type='spread'")
        super().__init__("spread", {"spread_bps": spread_bps})


class VolumeParticipationExecution(ExecutionModel):
    def __init__(self, participation: float = 0.02) -> None:
        _deprecated("VolumeParticipationExecution", "never implemented by the "
                    "engine; use BacktestConfig(volume_limit=...)")
        super().__init__("volume_participation", {"participation": participation})


class ImpactExecution(ExecutionModel):
    def __init__(self, sigma: float = 0.05) -> None:
        _deprecated("ImpactExecution", "never implemented by the engine; "
                    "use cost_model_type='sqrt_impact'")
        super().__init__("impact", {"sigma": sigma})
