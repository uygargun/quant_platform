"""
Central configuration for the backtesting engine.
All tunable parameters live here — no magic numbers scattered in code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class PositionMode(str, Enum):
    """Position management mode for the execution layer.

    PYRAMIDING:         Default. Signals set the target weight; the engine moves
                        to that weight every bar.  Same-direction signals may
                        increase the position (standard weight-based rebalancing).
    ONE_POSITION_ONLY:  Once a position is open, same-direction signals are
                        ignored.  Only opposite-direction or zero signals
                        cause a trade (flip or close).
    """
    PYRAMIDING = "pyramiding"
    ONE_POSITION_ONLY = "one_position_only"


@dataclass
class BacktestConfig:
    initial_capital: float = 10_000.0

    # Percentage-based costs (primary interface for UI / services)
    commission_pct: float | None = None   # e.g. 0.05 = 0.05%
    slippage_pct: float | None = None     # e.g. 0.02 = 0.02%

    # Legacy bps fields — used by tests & engine internals.
    # If set (non-None), they override commission_pct / slippage_pct.
    commission_bps: float | None = None
    slippage_bps: float | None = None

    risk_free_rate: float = 0.0
    cost_model: object = None  # Optional[CostModel] — lazy import avoids cycle
    risk_manager: object = None  # Optional[RiskManager] — lazy import avoids cycle
    volume_limit: float | None = None  # max fraction of bar volume per fill (e.g. 0.02 = 2%)
    compute_regimes: bool = True
    close_on_end: bool = False
    # 0 = auto-infer from bar spacing; set explicitly for crypto (365) etc.
    periods_per_year: int = 0

    # Position management
    position_mode: PositionMode = PositionMode.PYRAMIDING

    # Stop-loss / take-profit (execution-layer enforced, intrabar OHLC triggering)
    stop_loss_pct: float | None = None    # e.g. 0.03 = 3% stop
    take_profit_pct: float | None = None  # e.g. 0.05 = 5% TP

    # Rebalance band (B-02): an existing position is only traded toward its
    # target when |current weight - target weight| exceeds this fraction of
    # equity; entries, exits and flips always trade. 0 = rebalance every bar.
    rebalance_band: float = 0.05

    # Financing (B-04): annual rates (365.25-day year). Bars are left-labelled,
    # so the balance held from open i to open i+1 is charged for that time,
    # before the fill at open i+1 (the last bar's open-to-close stub is not
    # charged). Short sale proceeds sit in cash and earn credit_rate (a
    # full-rebate model). FX swap points are not modelled. 0 = none.
    # Engine-only for now: not exposed via services/API/CLI/UI.
    debit_rate: float = 0.0         # on negative cash
    credit_rate: float = 0.0        # on positive cash
    short_borrow_rate: float = 0.0  # on short notional (|holdings| * last close)
    # Optional gross leverage limit: targets are scaled so sum|w| <= this.
    max_gross_leverage: float | None = None

    # Internal: the model built from commission + slippage when no explicit
    # cost_model was given. While cost_model IS that object it follows the
    # rates through dataclasses.replace; any other model passed in is kept
    # as given (N-06).
    _rate_cost_model: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        import math

        # N-06: pct and bps given together must agree. dataclasses.replace
        # passes both, so changing one alone used to be ignored silently.
        for pct, bps in (("commission_pct", "commission_bps"), ("slippage_pct", "slippage_bps")):
            vp, vb = getattr(self, pct), getattr(self, bps)
            agree = vp is None or vb is None or math.isclose(vp * 100.0, vb, rel_tol=1e-12,
                                                             abs_tol=1e-12)
            if not agree:
                raise ValueError(
                    f"{pct}={vp} and {bps}={vb} disagree; pass one of them "
                    f"(e.g. dataclasses.replace(cfg, {pct}=..., {bps}=None))"
                )
        for name in ("stop_loss_pct", "take_profit_pct"):  # N-05
            v = getattr(self, name)
            if v is not None and not v > 0:
                raise ValueError(f"{name} must be > 0 (or None), got {v}")
        # Resolve cost fields: bps overrides pct if explicitly given
        if self.commission_bps is not None:
            self.commission_pct = self.commission_bps / 100.0
        elif self.commission_pct is None:
            self.commission_pct = 0.05  # default 0.05%
        if self.slippage_bps is not None:
            self.slippage_pct = self.slippage_bps / 100.0
        elif self.slippage_pct is None:
            self.slippage_pct = 0.02  # default 0.02%

        # Back-fill bps for any code that reads these fields
        self.commission_bps = self.commission_pct * 100.0
        self.slippage_bps = self.slippage_pct * 100.0

        rate_bps = self.commission_bps + self.slippage_bps
        from_rates = self.cost_model is None or self.cost_model is self._rate_cost_model
        if from_rates and (self.cost_model is None or not math.isclose(
                self.cost_model.bps, rate_bps, rel_tol=1e-12, abs_tol=1e-12)):
            from engine.costs import FlatCost
            self.cost_model = FlatCost(bps=rate_bps)
        self._rate_cost_model = self.cost_model if from_rates else None
        if isinstance(self.position_mode, str):
            self.position_mode = PositionMode(self.position_mode)
        if not self.rebalance_band >= 0:
            raise ValueError(f"rebalance_band must be >= 0, got {self.rebalance_band}")
        for name in ("debit_rate", "credit_rate", "short_borrow_rate"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if self.max_gross_leverage is not None and not self.max_gross_leverage > 0:
            raise ValueError(
                f"max_gross_leverage must be > 0 or None, got {self.max_gross_leverage}")


@dataclass
class DataConfig:
    date_column: str = "date"
    required_columns: list[str] = field(
        default_factory=lambda: ["open", "high", "low", "close", "volume"]
    )
    freq: str | None = None  # e.g. "1h", "1d" — None = infer
