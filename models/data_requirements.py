"""Data capabilities a dataset offers, and data requirements components declare.

A-new-1: some components need data a dataset may not have. Today that is
traded volume: FX and spot metals have no consolidated traded volume, and the
FX providers' "volume" is zero-filled (HistData) or quoted bid/ask size
(Dukascopy), neither of which is volume actually exchanged. Components declare
what they need (``data_requirements``); the dataset's capabilities are inferred
once at load time; a mismatch is filtered out where users choose components
and raises where a request or a run arrives. Never degrade silently.

Provenance (source, symbol) is known only at the services boundary
(``services.data_service.load_bundle``). Direct engine or pipeline use
(Backtester, GridOptimizer, ResearchPipeline, Indicator.generate) checks the
data's contents only, so positive quote-size volume passes there: run FX
research through the services, or filter with ``indicators.eligible_pool``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd


class DataField(str, Enum):
    TRADED_VOLUME = "traded_volume"


class DataRequirementError(ValueError):
    """A component needs data the dataset does not provide."""


# Providers whose "volume" is never traded volume (zero-filled or quote size).
NO_TRADED_VOLUME_SOURCES = frozenset({"histdata", "dukascopy"})
# Asset classes without consolidated traded volume (OTC spot).
NO_TRADED_VOLUME_ASSET_CLASSES = frozenset({"fx", "metal"})


@dataclass(frozen=True)
class DataCapabilities:
    """What a dataset provides. ``missing`` maps each absent field to why."""

    available: frozenset[DataField] = frozenset()
    missing: dict[DataField, str] = field(default_factory=dict)

    def has(self, f: DataField) -> bool:
        return f in self.available

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": sorted(f.value for f in self.available),
            "missing": {f.value: why for f, why in self.missing.items()},
        }


def volume_problem(volume: pd.Series | np.ndarray | None) -> str | None:
    """Why a volume column cannot be traded volume, or None if it can be.

    Missing, any NaN, inf or negative value, or no positive value.
    Individual zero bars are kept:
    illiquid instruments have genuine zero-volume bars.
    """
    if volume is None:
        return "no volume column"
    v = np.asarray(volume, dtype=np.float64)
    if v.size == 0:
        return "empty volume column"
    if np.isnan(v).any():
        return "volume contains NaN"
    if np.isinf(v).any():
        return "volume contains inf"
    if (v < 0).any():
        return "volume contains negative values"
    if not (v > 0).any():
        return "no positive volume (zero-filled)"
    return None


# ISO 4217 codes of traded fiat currencies, and spot metal codes.
_FIAT = frozenset({
    "USD", "EUR", "JPY", "GBP", "CHF", "AUD", "CAD", "NZD", "SEK", "NOK", "DKK",
    "PLN", "HUF", "CZK", "TRY", "ZAR", "MXN", "SGD", "HKD", "CNH", "CNY", "KRW",
    "INR", "BRL", "RUB", "ILS", "THB", "TWD", "RON", "ISK",
})
_METALS = frozenset({"XAU", "XAG", "XPT", "XPD"})


def _asset_class(symbol: str) -> str | None:
    """'fx' / 'metal' from the registry, else from a six-letter code pair.

    Handles provider decorations such as "OANDA:EUR_USD" and "EURUSD=X".
    """
    from models.market import SYMBOL_REGISTRY

    s = symbol.upper().split(":")[-1].split("=")[0]
    key = "".join(ch for ch in s if ch.isalnum())
    meta = SYMBOL_REGISTRY.get(key)
    if meta:
        return meta["asset_class"]
    if len(key) == 6 and key[3:] in _FIAT:
        if key[:3] in _METALS:
            return "metal"
        if key[:3] in _FIAT:
            return "fx"
    return None


def infer_capabilities(
    df: pd.DataFrame,
    *,
    source: str | None = None,
    symbol: str | None = None,
) -> DataCapabilities:
    """Infer a dataset's capabilities from its provenance and its contents.

    Traded volume is absent when the source is an FX quote feed, the symbol is
    an FX or metal instrument, or the volume column is unusable. Without
    provenance (plain CSV), positive volume counts as traded (user decision
    2026-12-20); an FX CSV carrying tick volume cannot be detected.
    """
    why = None
    if source and source.lower() in NO_TRADED_VOLUME_SOURCES:
        why = f"source '{source.lower()}' provides no traded volume (zero-filled or quote size)"
    elif symbol and (ac := _asset_class(symbol)) in NO_TRADED_VOLUME_ASSET_CLASSES:
        why = f"{symbol} is {ac}: no consolidated traded volume"
    else:
        problem = volume_problem(df["volume"] if "volume" in df.columns else None)
        if problem:
            why = problem
    if why:
        return DataCapabilities(frozenset(), {DataField.TRADED_VOLUME: why})
    return DataCapabilities(frozenset({DataField.TRADED_VOLUME}))


def check_requirements(
    requirements: dict[str, frozenset[DataField]],
    capabilities: DataCapabilities | None,
) -> None:
    """Raise DataRequirementError if any named component needs a missing field.

    ``requirements`` maps a component description to what it needs.
    ``capabilities`` None means unknown and is not checked.
    """
    if capabilities is None:
        return
    problems = [
        f"{who} requires {f.value}, but {capabilities.missing.get(f, 'it is unavailable')}"
        for who, needs in requirements.items()
        for f in sorted(needs, key=lambda x: x.value)
        if not capabilities.has(f)
    ]
    if problems:
        raise DataRequirementError("; ".join(problems))
