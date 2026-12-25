"""
Core backtesting engine — holdings-based accounting with next-open fills.

Execution model:
  - Signal at bar N close → fill at bar N+1 open
  - Compute target shares from signal weight × equity / fill price
  - Track cash, holdings, and equity explicitly per bar
  - Costs are flat bps on trade notional

Supports single-asset (run) and multi-asset (run_multi) backtesting.

Performance:
  When numba is available and the cost model is supported (FlatCost,
  SpreadCost, ZeroCost, VolSlippageCost, SqrtImpactCost), the execution
  loop runs as a compiled Numba kernel — ~15-30x faster than pure Python.
  The original Python path is preserved as a fallback.
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from config import BacktestConfig
from engine import metrics as m
from engine._numba_core import HAS_NUMBA
from models.data_requirements import DataField, DataRequirementError, volume_problem

_log = logging.getLogger(__name__)

_EPS = 1e-10  # threshold for treating a share count as zero

_TRADE_COLUMNS = [
    "entry_time", "exit_time", "side", "avg_entry",
    "exit_price", "shares", "gross_pnl", "cost", "pnl",
]


def _side(shares: float) -> int:
    """Return +1, -1, or 0 with epsilon tolerance."""
    if abs(shares) < _EPS:
        return 0
    return 1 if shares > 0 else -1


@dataclass
class _Pos:
    """Per-asset position state for average cost basis accounting."""
    side: int = 0            # +1 long, -1 short, 0 flat
    shares: float = 0.0     # absolute quantity
    avg: float = 0.0        # volume-weighted average entry price
    accum: float = 0.0      # accumulated costs since position opened
    entry_time: object = None
    holdings: float = 0.0   # signed share count (pos_side * pos_shares)
    traded_notional: float = 0.0  # sum of |fill shares| * price (turnover, B-02)
    costs_paid: float = 0.0       # sum of transaction costs over all fills (C-07)


def _apply_fill(
    pos: _Pos,
    target_shares: float,
    fill_price: float,
    cost: float,
    fill_time: object,
) -> list[dict]:
    """Apply a fill to a position and return any completed trade records.

    Mutates *pos* in place. Returns a list of 0, 1, or 2 trade dicts.
    """
    delta_shares = target_shares - pos.holdings
    if abs(delta_shares) < _EPS:
        return []
    pos.traded_notional += abs(delta_shares) * fill_price
    pos.costs_paid += cost

    trades: list[dict] = []
    old_side = _side(pos.holdings)
    new_side = _side(target_shares)

    if old_side == 0:
        # Case A: flat → new position
        pos.side = new_side
        pos.shares = abs(target_shares)
        pos.avg = fill_price
        pos.accum = cost
        pos.entry_time = fill_time

    elif old_side == new_side:
        if abs(target_shares) >= abs(pos.holdings) - _EPS:
            # Case B: same-side increase (or hold)
            add = abs(delta_shares)
            pos.avg = (
                (pos.avg * pos.shares + fill_price * add)
                / (pos.shares + add)
            )
            pos.shares += add
            pos.accum += cost
        else:
            # Case C: same-side decrease (partial close)
            closed = abs(delta_shares)
            frac = closed / pos.shares
            alloc_cost = pos.accum * frac + cost
            gross_pnl = pos.side * (fill_price - pos.avg) * closed
            trades.append({
                "entry_time": pos.entry_time,
                "exit_time": fill_time,
                "side": "long" if pos.side > 0 else "short",
                "avg_entry": pos.avg,
                "exit_price": fill_price,
                "shares": closed,
                "gross_pnl": gross_pnl,
                "cost": alloc_cost,
                "pnl": gross_pnl - alloc_cost,
            })
            pos.accum *= (1 - frac)
            pos.shares -= closed
            if pos.shares < _EPS:
                pos.side = 0
                pos.shares = 0.0
                pos.avg = 0.0
                pos.accum = 0.0
                pos.entry_time = None

    else:
        # Case D: direction flip (close + open)
        close_notional = pos.shares * fill_price
        open_notional = abs(target_shares) * fill_price
        total_notional = close_notional + open_notional
        close_cost_leg = cost * (close_notional / total_notional)

        # Step 1 — close existing position
        alloc_cost = pos.accum + close_cost_leg
        gross_pnl = pos.side * (fill_price - pos.avg) * pos.shares
        trades.append({
            "entry_time": pos.entry_time,
            "exit_time": fill_time,
            "side": "long" if pos.side > 0 else "short",
            "avg_entry": pos.avg,
            "exit_price": fill_price,
            "shares": pos.shares,
            "gross_pnl": gross_pnl,
            "cost": alloc_cost,
            "pnl": gross_pnl - alloc_cost,
        })
        # Step 2 — open new position
        open_cost = cost - close_cost_leg
        pos.side = new_side
        pos.shares = abs(target_shares)
        pos.avg = fill_price
        pos.accum = open_cost
        pos.entry_time = fill_time

    pos.holdings = target_shares
    return trades


def _open_gap_exit_price(
    pos: _Pos,
    open_: float,
    stop_loss_pct: float | None,
    take_profit_pct: float | None,
) -> float | None:
    """The open, if the bar opens at/beyond the position's SL or TP (A-04)."""
    if abs(pos.holdings) < _EPS:
        return None
    if stop_loss_pct is not None:
        sl_price = pos.avg * (1.0 - pos.side * stop_loss_pct)
        if pos.side * (open_ - sl_price) <= 0:
            return open_
    if take_profit_pct is not None:
        tp_price = pos.avg * (1.0 + pos.side * take_profit_pct)
        if pos.side * (open_ - tp_price) >= 0:
            return open_
    return None


def _reachable_weight(holdings: float, target_weight: float, equity: float,
                      price: float, max_fill: float) -> float | None:
    """Weight a volume-limited order toward ``target_weight`` can reach at
    ``price``, or None when the order fills completely (N-07)."""
    if equity <= 0 or price <= 0:
        return None
    delta = equity * target_weight / price - holdings
    if abs(delta) <= max_fill:
        return None
    return (holdings + np.sign(delta) * max_fill) * price / equity


def _within_band(holdings: float, target_shares: float, target_weight: float,
                 price: float, equity: float, band: float) -> bool:
    """B-02: True if an existing same-side position is within the rebalance
    band (|current weight - target weight| <= band) and should not trade.
    Entries, exits and flips are never within the band."""
    side = _side(holdings)
    if band <= 0 or equity <= 0 or side == 0 or side != _side(target_shares):
        return False
    return abs(holdings * price / equity - target_weight) <= band


def _dt_years(index: pd.Index) -> np.ndarray:
    """Years (365.25-day) from bar i's timestamp to bar i+1's; last = 0 (B-04).

    Bars are left-labelled (timestamp = bar open), so the cash held between the
    fill at open i and the fill at open i+1 is held for exactly dt[i]; the
    final bar's open-to-close stub is not charged.
    """
    n = len(index)
    dt = np.zeros(n, dtype=np.float64)
    if n > 1:
        if not isinstance(index, pd.DatetimeIndex):
            raise ValueError("financing rates need a DatetimeIndex")
        # total_seconds is independent of the index's datetime resolution
        dt[:-1] = (index[1:] - index[:-1]).total_seconds().to_numpy() / (365.25 * 86400.0)
        if (dt[:-1] <= 0).any():
            raise ValueError("financing rates need a strictly increasing index")
    return dt


def _financing_cost(cash: float, short_notional: float, dt: float, cfg) -> float:
    """Financing for one interval (positive = cost): debit interest on
    negative cash, credit interest on positive cash, borrow fee on shorts."""
    rate = cfg.debit_rate if cash < 0 else cfg.credit_rate
    return -cash * rate * dt + short_notional * cfg.short_borrow_rate * dt


def _has_financing(cfg) -> bool:
    return cfg.debit_rate > 0 or cfg.credit_rate > 0 or cfg.short_borrow_rate > 0


def _signal_side(w: float) -> int:
    return 1 if w > _EPS else (-1 if w < -_EPS else 0)


def _intrabar_exit_price(
    pos: _Pos,
    open_: float,
    high: float,
    low: float,
    stop_loss_pct: float | None,
    take_profit_pct: float | None,
) -> float | None:
    """Return the stop-loss/take-profit fill price hit this bar, or None.

    Gap-through (A-04): if the bar opens beyond the stop or the take-profit,
    the order executes at the open, the first traded price (a stop becomes a
    market order; a resting limit gets the better open). This is checked
    first because it happens first in time. Otherwise the level fills
    intrabar, and stop-loss takes priority over take-profit when both would
    trigger within the same bar (conservative assumption).

    The engine loops check the resting levels against the next open BEFORE
    that open's rebalance (B-01, `_open_gap_exit_price`), so here the open-gap
    branch is only a guard: after a fill at the open, the position's levels
    cannot already be crossed by that open (fresh entries have avg = open, and
    add-ons move the average toward the open).
    """
    if abs(pos.holdings) < _EPS:
        return None

    gap = _open_gap_exit_price(pos, open_, stop_loss_pct, take_profit_pct)
    if gap is not None:
        return gap

    if stop_loss_pct is not None:
        if pos.side > 0:
            sl_price = pos.avg * (1.0 - stop_loss_pct)
            if low <= sl_price:
                return sl_price
        else:
            sl_price = pos.avg * (1.0 + stop_loss_pct)
            if high >= sl_price:
                return sl_price

    if take_profit_pct is not None:
        if pos.side > 0:
            tp_price = pos.avg * (1.0 + take_profit_pct)
            if high >= tp_price:
                return tp_price
        else:
            tp_price = pos.avg * (1.0 - take_profit_pct)
            if low <= tp_price:
                return tp_price

    return None


def _open_positions_df(pos: _Pos, timestamp, mark_price: float) -> pd.DataFrame:
    """Return a one-row open-position report, or an empty DataFrame."""
    cols = ["timestamp", "side", "avg_entry", "mark_price", "shares", "unrealized_pnl"]
    if abs(pos.holdings) < _EPS:
        return pd.DataFrame(columns=cols)
    unrealized = pos.side * (mark_price - pos.avg) * pos.shares - pos.accum
    return pd.DataFrame([{
        "timestamp": timestamp,
        "side": "long" if pos.side > 0 else "short",
        "avg_entry": pos.avg,
        "mark_price": mark_price,
        "shares": pos.shares,
        "unrealized_pnl": unrealized,
    }], columns=cols)


@dataclass
class Result:
    equity_curve: pd.Series
    trades: pd.DataFrame
    metrics: dict
    regimes: pd.Series | None = None
    open_positions: pd.DataFrame | None = None
    benchmark_equity: pd.Series | None = None
    periods_per_year: int = 0  # cfg override used for metrics (0 = inferred)
    traded_notional: float = 0.0  # sum of |fill| notional over all fills (B-02)
    financing_paid: float = 0.0   # net financing cost, not in trade P&L (B-04)
    costs_paid: float = 0.0       # sum of transaction costs over all fills (C-07)

    @property
    def effective_cost_bps(self) -> float:
        """Average transaction cost actually paid, in bps of traded notional
        (NaN with no fills). C-07: approval cost checks use this, not a
        configured rate."""
        if self.traded_notional <= 0:
            return float("nan")
        return self.costs_paid / self.traded_notional * 1e4

    def summary(self) -> str:
        lines = ["--- Backtest Results ---"]
        lines.extend(m.format_metric_lines(self.metrics))
        lines.append("-" * 34)

        # Regime breakdown
        if self.regimes is not None:
            from engine.regime import per_regime_metrics
            rb = per_regime_metrics(self.equity_curve, self.regimes,
                                    periods=self.periods_per_year)
            if rb:
                lines.append("\n  Regime Breakdown:")
                lines.append(f"  {'Regime':<16s} {'Bars':>6s} {'Frac':>6s} "
                             f"{'Return':>8s} {'Sharpe':>8s} {'MaxDD':>8s}")
                lines.append("  " + "-" * 56)
                for name, rm in rb.items():
                    lines.append(
                        f"  {name:<16s} {rm.bar_count:>6d} "
                        f"{rm.bar_fraction:>5.0%} "
                        f"{rm.total_return:>+7.2%} "
                        f"{rm.sharpe:>8.2f} "
                        f"{rm.max_drawdown:>+7.2%}"
                    )

        return "\n".join(lines)


def config_data_requirements(cfg: BacktestConfig) -> dict[str, frozenset[DataField]]:
    """Data each engine feature of ``cfg`` needs beyond OHLC (A-new-1)."""
    out: dict[str, frozenset[DataField]] = {}
    if cfg.volume_limit is not None:
        out["volume_limit"] = frozenset({DataField.TRADED_VOLUME})
    needs = getattr(cfg.cost_model, "data_requirements", frozenset())
    if needs:
        out[type(cfg.cost_model).__name__] = needs
    return out


def _check_traded_volume(cfg: BacktestConfig, label: str, volume) -> None:
    """Raise if a volume feature is on and ``volume`` is not traded volume.

    Without this, volume_limit fills nothing and SqrtImpactCost costs nothing
    on zero-filled volume, silently (A-new-1).
    """
    users = [name for name, needs in config_data_requirements(cfg).items()
             if DataField.TRADED_VOLUME in needs]
    if not users:
        return
    problem = volume_problem(volume)
    if problem:
        raise DataRequirementError(
            f"{', '.join(users)} requires traded volume, but {label}: {problem}"
        )


_SCHEDULABLE = ("stop_loss_pct", "take_profit_pct", "position_mode")


def _param_schedule_arrays(cfg: BacktestConfig, schedule: dict | None, n: int):
    """(sl, tp, one_pos) per-bar lists from cfg plus ``schedule`` (B-11).

    Returns None when ``schedule`` is None (no schedule requested). Keys not
    in the schedule take the config value on every bar.
    """
    from config import PositionMode

    if schedule is None:
        return None
    unknown = set(schedule) - set(_SCHEDULABLE)
    if unknown:
        raise ValueError(f"param_schedule keys must be in {_SCHEDULABLE}, got {sorted(unknown)}")
    out = []
    for key in _SCHEDULABLE:
        vals = list(schedule[key]) if key in schedule else [getattr(cfg, key)] * n
        if len(vals) != n:
            raise ValueError(f"param_schedule['{key}'] has {len(vals)} values for {n} bars")
        out.append(vals)
    sl, tp, modes = out
    for v in sl + tp:
        if v is not None and not v > 0:
            raise ValueError(f"scheduled stop_loss_pct/take_profit_pct must be > 0, got {v}")
    one_pos = [PositionMode(m) == PositionMode.ONE_POSITION_ONLY for m in modes]
    return sl, tp, one_pos


class _VolumeGate:
    """B-05: fills need volume (user decision 2026-12-20).

    Active only when the series' volume is usable (some positive volume, no
    NaN/inf/negative); an all-zero series (HistData FX) carries no information
    and every bar stays fillable. When active:
      * a fill on bar j needs volume[j] > 0. That is a feasibility check on
        the fill bar (nothing traded during it), never an input to sizing,
        cost or signals, so no future price information is used;
      * cost and volume_limit use ``ref(r)``, the last positive volume at or
        before the reference bar r (the signal bar for a fill at the next
        open); with none yet the fill waits.
    Known limitation: ``active`` is decided from the whole series, so later
    volume decides whether leading zero-volume bars are blocked (a slice with
    no positive volume trades); prices are never read ahead.
    """

    def __init__(self, vols: np.ndarray):
        vols = np.asarray(vols, dtype=np.float64)
        n = len(vols)
        self.active = n > 0 and volume_problem(vols) is None
        if not self.active:
            self.tradable = np.ones(n, dtype=np.bool_)
            self.ref_ok = np.ones(n, dtype=np.bool_)
            self.ref_vols = vols
            return
        self.tradable = vols > 0
        last = np.maximum.accumulate(np.where(self.tradable, np.arange(n), -1))
        self.ref_ok = last >= 0
        self.ref_vols = np.where(self.ref_ok, vols[np.maximum(last, 0)], 0.0)

    def can_fill(self, fill_bar: int, ref_bar: int) -> bool:
        return bool(self.tradable[fill_bar] and self.ref_ok[ref_bar])

    def next_open_fillable(self) -> np.ndarray:
        """fillable[i]: a fill at open i+1 decided at bar i is allowed."""
        n = len(self.tradable)
        out = np.ones(n, dtype=np.bool_)
        if n > 1:
            out[:-1] = self.tradable[1:] & self.ref_ok[:-1]
        return out


def _prepare_cost_arrays(cost_model, closes: np.ndarray, n: int):
    """Pre-compute per-bar cost parameters for the Numba kernel.

    Returns (cost_mode, cost_rate, sqrt_sigma, sqrt_fixed_adv) or None
    if the cost model is not supported by the fast path.
    """
    from engine.costs import (
        FlatCost,
        PercentageCost,
        SpreadCost,
        SqrtImpactCost,
        VolSlippageCost,
        ZeroCost,
    )

    cost_rate = np.zeros(n, dtype=np.float64)

    if isinstance(cost_model, ZeroCost):
        return 0, cost_rate, 0.0, -1.0

    if isinstance(cost_model, FlatCost):
        cost_rate[:] = cost_model.bps / 10_000
        return 0, cost_rate, 0.0, -1.0

    if isinstance(cost_model, PercentageCost):
        cost_rate[:] = cost_model.rate
        return 0, cost_rate, 0.0, -1.0

    if isinstance(cost_model, SpreadCost):
        cost_rate[:] = (cost_model.spread_bps / 2 + cost_model.commission_bps) / 10_000
        return 0, cost_rate, 0.0, -1.0

    if isinstance(cost_model, VolSlippageCost):
        if cost_model._vol_scalar is None:
            return None  # prepare() not called yet — shouldn't happen
        for i in range(n):
            scalar = float(cost_model._vol_scalar[i])
            rate = (cost_model.base_slippage_bps * scalar
                    + cost_model.commission_bps) / 10_000
            cost_rate[i] = rate
        return 0, cost_rate, 0.0, -1.0

    if isinstance(cost_model, SqrtImpactCost):
        adv = cost_model.adv if cost_model.adv is not None else -1.0
        cost_rate[:] = cost_model.commission_bps / 10_000   # mode 1: commission part
        return 1, cost_rate, cost_model.sigma, adv

    return None  # unknown cost model — fall back to Python


def _prepare_risk_arrays(risk_manager, closes: np.ndarray, n: int):
    """Extract risk manager state into Numba-compatible arrays.

    Returns (risk_enabled, vol_scalars, has_vol_target,
             max_position_weight, dd_points_dd, dd_points_scale).
    """
    empty = np.empty(0, dtype=np.float64)

    if risk_manager is None:
        return False, np.ones(n, dtype=np.float64), False, 1.0, empty, empty

    vol_scalars = (risk_manager._vol_scalars
                   if risk_manager._vol_scalars is not None
                   else np.ones(n, dtype=np.float64))
    has_vol_target = risk_manager._vol_scalars is not None

    # Build sorted drawdown breakpoints with (0, 1.0) anchor
    if risk_manager.dd_thresholds:
        pts = [(0.0, 1.0)] + sorted(risk_manager.dd_thresholds, key=lambda x: x[0])
        dd_points_dd = np.array([p[0] for p in pts], dtype=np.float64)
        dd_points_scale = np.array([p[1] for p in pts], dtype=np.float64)
    else:
        dd_points_dd = empty
        dd_points_scale = empty

    return (True, vol_scalars, has_vol_target,
            risk_manager.max_position_weight, dd_points_dd, dd_points_scale)


def _trades_from_arrays(
    trade_count: int,
    t_entry_bar, t_exit_bar, t_side,
    t_avg_entry, t_exit_price, t_shares,
    t_gross_pnl, t_cost, t_pnl,
    index: pd.Index,
) -> pd.DataFrame:
    """Convert Numba trade arrays back to the standard trades DataFrame."""
    if trade_count == 0:
        return pd.DataFrame(columns=_TRADE_COLUMNS)

    tc = trade_count
    side_labels = np.where(t_side[:tc] > 0, "long", "short")
    return pd.DataFrame({
        "entry_time":  index[t_entry_bar[:tc].astype(int)],
        "exit_time":   index[t_exit_bar[:tc].astype(int)],
        "side":        side_labels,
        "avg_entry":   t_avg_entry[:tc].copy(),
        "exit_price":  t_exit_price[:tc].copy(),
        "shares":      t_shares[:tc].copy(),
        "gross_pnl":   t_gross_pnl[:tc].copy(),
        "cost":        t_cost[:tc].copy(),
        "pnl":         t_pnl[:tc].copy(),
    })


def _check_finite_prices(label: str, *arrays: np.ndarray) -> None:
    """Raise on NaN/inf OHLC (D-04): a NaN fill price passes `<= 0` checks
    (NaN compares False) and silently turns the equity curve NaN."""
    for a in arrays:
        bad = ~np.isfinite(np.asarray(a, dtype=np.float64))
        if bad.any():
            raise ValueError(
                f"{label} contains {int(bad.sum())} non-finite OHLC value(s), "
                f"first at bar {int(np.argmax(bad))}"
            )


class Backtester:

    def __init__(self, cfg: BacktestConfig | None = None):
        self.cfg = cfg or BacktestConfig()
        self._last_open_positions = pd.DataFrame()
        self._last_traded_notional = 0.0
        self._last_costs = 0.0
        self._last_financing = 0.0

    def _can_use_numba(self) -> bool:
        """Check if the fast Numba path is usable for this config."""
        from config import PositionMode

        if not HAS_NUMBA:
            return False
        # close_on_end runs on Numba (E-06): the final liquidation is applied
        # after the kernel, exactly as on the Python path.
        # Features not yet ported to numba kernel
        if self.cfg.position_mode != PositionMode.PYRAMIDING:
            return False
        if self.cfg.stop_loss_pct is not None or self.cfg.take_profit_pct is not None:
            return False
        # Kelly criterion requires Python path (trailing equity lookback)
        rm = self.cfg.risk_manager
        if rm is not None and getattr(rm, "kelly_fraction", 0) > 0:
            return False
        # Portfolio-mode vol targeting depends on the weight (B-08): Python path
        if rm is not None and getattr(rm, "_portfolio_mode", False):
            return False
        # Check cost model is a known type
        cost_info = _prepare_cost_arrays(self.cfg.cost_model, np.empty(0), 0)
        return cost_info is not None

    def _for_this_run(self) -> Backtester:
        """A private Backtester for one run (F-01).

        cost_model.prepare() and risk_manager.prepare() store per-dataset
        arrays on the model objects, and BacktestConfig is shared between
        runs (optimizer threads, walk-forward folds, permutation loops). Each
        run therefore prepares deep copies, so no run sees another run's
        prepared state and the caller's models are left unprepared.
        Cost models and risk managers must therefore be deep-copyable.
        """
        try:
            cost_model = copy.deepcopy(self.cfg.cost_model)
            risk_manager = copy.deepcopy(self.cfg.risk_manager)
        except (TypeError, copy.Error) as exc:
            raise TypeError(
                "cost_model and risk_manager must be deep-copyable: each "
                f"backtest prepares a private copy (F-01). {exc}"
            ) from exc
        # Keep a rate-built cost model linked to the rates (N-06).
        rate_model = cost_model if self.cfg.cost_model is self.cfg._rate_cost_model else None
        return type(self)(replace(self.cfg, cost_model=cost_model, risk_manager=risk_manager,
                                  _rate_cost_model=rate_model))

    def _benchmark_cfg(self) -> BacktestConfig:
        """B-07: buy and hold through the same engine and costs: the
        strategy's cost model, volume limit, financing and close_on_end; no
        risk manager, gross-leverage cap, stops or rebalancing after entry
        (the benchmark is fully invested). A bar with a non-positive open
        raises here even when the strategy itself never trades on it."""
        from config import PositionMode
        return replace(self.cfg, risk_manager=None, stop_loss_pct=None, take_profit_pct=None,
                       max_gross_leverage=None, position_mode=PositionMode.PYRAMIDING,
                       rebalance_band=float("inf"), compute_regimes=False)

    def _benchmark_runner(self) -> Backtester:
        runner = type(self)(self._benchmark_cfg())._for_this_run()
        runner._quiet = True  # its cost-funded negative cash is expected
        return runner

    def run(self, df: pd.DataFrame, signals: pd.DataFrame,
            param_schedule: dict | None = None) -> Result:
        """Run a single-asset backtest.

        ``param_schedule`` (walk-forward, B-11) maps stop_loss_pct,
        take_profit_pct and/or position_mode to one value per bar, replacing
        the config value bar by bar so parameters can switch at a fold
        boundary while positions are carried. Bar i's value governs the
        intrabar SL/TP check on bar i and the rebalance decided at close i;
        the resting SL/TP checked against open i+1 uses bar i+1's value (the
        order in force when that bar opens). Runs on the Python path.
        """
        return self._for_this_run()._run(df, signals, param_schedule)

    def _run(self, df: pd.DataFrame, signals: pd.DataFrame,
             param_schedule: dict | None = None, with_benchmark: bool = True) -> Result:
        _log.info("Backtest started: %d bars, capital=%.0f", len(df), self.cfg.initial_capital)
        if "signal" not in signals.columns:
            raise ValueError("signals DataFrame must contain a 'signal' column")
        if not signals.index.equals(df.index):
            raise ValueError(
                f"signals index ({len(signals)}) does not align with "
                f"price data index ({len(df)})"
            )

        opens = df["open"].values.astype(np.float64)
        highs = df["high"].values.astype(np.float64)
        lows = df["low"].values.astype(np.float64)
        closes = df["close"].values.astype(np.float64)
        vols = df["volume"].values.astype(np.float64)
        sigs = signals["signal"].values.astype(np.float64)
        n = len(df)

        if np.any(np.isnan(sigs)):
            raise ValueError("signals contain NaN values")
        _check_finite_prices("price data", opens, highs, lows, closes)
        _check_traded_volume(self.cfg, "price data", vols)

        cost_model = self.cfg.cost_model
        risk_manager = self.cfg.risk_manager
        if (risk_manager is not None
                and risk_manager.max_leverage < risk_manager.max_position_weight):
            # N-12: adjust() clips to max_position_weight only; max_leverage
            # is applied in adjust_multi (run_multi). Fail rather than ignore it.
            raise ValueError(
                f"N-12: RiskManager.max_leverage ({risk_manager.max_leverage}) < "
                f"max_position_weight ({risk_manager.max_position_weight}), but "
                "single-asset runs do not enforce max_leverage; "
                "set max_position_weight <= max_leverage, or use "
                "BacktestConfig.max_gross_leverage"
            )
        cost_model.prepare(closes, df.index)
        if risk_manager is not None:
            risk_manager.prepare(closes, df.index, self.cfg.periods_per_year, signals=sigs)

        schedule = _param_schedule_arrays(self.cfg, param_schedule, n)
        if schedule is None and self._can_use_numba():
            equity_arr, trades_df = self._run_numba(
                opens, highs, lows, closes, vols, sigs, n, df.index,
            )
        else:
            equity_arr, trades_df = self._run_python(
                opens, closes, highs, lows, vols, sigs, n, df.index, schedule=schedule,
            )
        open_positions = self._last_open_positions

        capital = self.cfg.initial_capital
        equity_curve = pd.Series(equity_arr, index=df.index)

        # --- benchmark: buy and hold, same engine, timing and costs (B-07) ---
        benchmark_equity = None
        if with_benchmark:
            bench = self._benchmark_runner()._run(
                df, pd.DataFrame({"signal": 1.0}, index=df.index), with_benchmark=False)
            benchmark_equity = bench.equity_curve

        # --- metrics ---
        metrics = m.compute_standard_metrics(
            equity_curve, trades_df, capital,
            risk_free=self.cfg.risk_free_rate,
            periods_per_year=self.cfg.periods_per_year,
            benchmark_equity=benchmark_equity,
            traded_notional=self._last_traded_notional,
        )

        # --- regime detection ---
        regimes = None
        if self.cfg.compute_regimes:
            from engine.regime import classify_regimes
            regimes = classify_regimes(df)

        _log.info(
            "Backtest complete: %d trades, return=%.2f%%, sharpe=%.2f",
            metrics["total_trades"], metrics["total_return"] * 100, metrics["sharpe"],
        )
        return Result(
            equity_curve=equity_curve, trades=trades_df,
            metrics=metrics, regimes=regimes,
            open_positions=open_positions,
            benchmark_equity=benchmark_equity,
            periods_per_year=self.cfg.periods_per_year,
            traded_notional=self._last_traded_notional,
            financing_paid=self._last_financing,
            costs_paid=self._last_costs,
        )

    def _run_numba(
        self,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        vols: np.ndarray,
        sigs: np.ndarray,
        n: int,
        index: pd.Index,
    ) -> tuple:
        """Numba-accelerated execution path."""
        from engine._numba_core import backtest_kernel

        capital = self.cfg.initial_capital
        cost_model = self.cfg.cost_model
        risk_manager = self.cfg.risk_manager
        volume_limit = self.cfg.volume_limit

        # Prepare cost arrays
        cost_info = _prepare_cost_arrays(cost_model, closes, n)
        cost_mode, cost_rate, sqrt_sigma, sqrt_fixed_adv = cost_info

        # Prepare risk arrays
        (risk_enabled, vol_scalars, has_vol_target,
         max_position_weight, dd_points_dd, dd_points_scale) = \
            _prepare_risk_arrays(risk_manager, closes, n)

        vol_limit_val = volume_limit if volume_limit is not None else -1.0

        # Pre-allocate output arrays
        equity_out = np.empty(n, dtype=np.float64)
        notional_out = np.zeros(2, dtype=np.float64)   # notional, costs
        pos_out = np.zeros(5, dtype=np.float64)
        fin_out = np.zeros(1, dtype=np.float64)
        max_trades = n
        t_entry_bar = np.empty(max_trades, dtype=np.int64)
        t_exit_bar = np.empty(max_trades, dtype=np.int64)
        t_side = np.empty(max_trades, dtype=np.int64)
        t_avg_entry = np.empty(max_trades, dtype=np.float64)
        t_exit_price = np.empty(max_trades, dtype=np.float64)
        t_shares = np.empty(max_trades, dtype=np.float64)
        t_gross_pnl = np.empty(max_trades, dtype=np.float64)
        t_cost = np.empty(max_trades, dtype=np.float64)
        t_pnl = np.empty(max_trades, dtype=np.float64)

        gate = _VolumeGate(vols)  # B-05
        trade_count = backtest_kernel(
            opens, closes, gate.ref_vols, sigs, n,
            capital,
            cost_mode, cost_rate, sqrt_sigma, sqrt_fixed_adv,
            vol_limit_val, gate.next_open_fillable(),
            risk_enabled, vol_scalars, has_vol_target,
            max_position_weight, dd_points_dd, dd_points_scale,
            float(self.cfg.rebalance_band),
            _dt_years(index) if _has_financing(self.cfg) else np.zeros(n),
            float(self.cfg.debit_rate), float(self.cfg.credit_rate),
            float(self.cfg.short_borrow_rate),
            float(self.cfg.max_gross_leverage) if self.cfg.max_gross_leverage else -1.0,
            equity_out, notional_out, pos_out, fin_out,
            t_entry_bar, t_exit_bar, t_side,
            t_avg_entry, t_exit_price, t_shares,
            t_gross_pnl, t_cost, t_pnl,
        )

        if trade_count < 0:
            bar = -trade_count
            raise ValueError(
                f"Fill price at bar {bar} is {opens[bar]} "
                f"(open price must be positive)"
            )

        trades_df = _trades_from_arrays(
            trade_count,
            t_entry_bar, t_exit_bar, t_side,
            t_avg_entry, t_exit_price, t_shares,
            t_gross_pnl, t_cost, t_pnl,
            index,
        )

        # Final position state -> the same open-position report as the
        # Python path (A-14).
        final = _Pos(side=int(pos_out[0]), shares=float(pos_out[1]),
                     avg=float(pos_out[2]), accum=float(pos_out[3]),
                     holdings=float(pos_out[0] * pos_out[1]),
                     traded_notional=float(notional_out[0]),
                     costs_paid=float(notional_out[1]),
                     entry_time=(index[int(pos_out[4])]
                                 if n and abs(pos_out[0]) > 0 else None))
        # E-06: close_on_end, identical to _run_python: liquidate at the last
        # close with the last bar's reference volume; on a zero-volume last
        # bar (usable volume) the position stays open (B-05).
        if self.cfg.close_on_end and abs(final.holdings) >= _EPS and n > 0:
            if gate.can_fill(n - 1, n - 1):
                fill_price = closes[-1]
                delta_shares = -final.holdings
                notional = abs(delta_shares * fill_price)
                cost = cost_model.compute(notional, fill_price, gate.ref_vols[-1],
                                          bar_idx=n - 1)
                end_trades = _apply_fill(final, 0.0, fill_price, cost, index[-1])
                # equity[-1] = cash + holdings * close; after the sale only the
                # cost is lost.
                equity_out[-1] -= cost
                if end_trades:
                    extra = pd.DataFrame(end_trades)
                    trades_df = (extra if len(trades_df) == 0
                                 else pd.concat([trades_df, extra], ignore_index=True))
            else:
                _log.warning("close_on_end: last bar has zero volume; position left open")
        self._last_open_positions = _open_positions_df(
            final, index[-1] if n else None, closes[-1] if n else 0.0,
        )
        self._last_traded_notional = final.traded_notional
        self._last_costs = final.costs_paid
        self._last_financing = float(fin_out[0])
        return equity_out, trades_df

    def _run_python(
        self,
        opens: np.ndarray,
        closes: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        vols: np.ndarray,
        sigs: np.ndarray,
        n: int,
        index: pd.Index,
        schedule: tuple | None = None,
    ) -> tuple:
        """Original Python execution path (fallback)."""
        capital = self.cfg.initial_capital
        cost_model = self.cfg.cost_model
        risk_manager = self.cfg.risk_manager
        volume_limit = self.cfg.volume_limit
        # Per-bar SL / TP / one-position values (constant without a schedule).
        sl_arr, tp_arr, one_pos_arr = schedule or _param_schedule_arrays(self.cfg, {}, n)
        rebalance_band = self.cfg.rebalance_band

        cash = capital
        pos = _Pos()
        equity_arr = np.empty(n)
        trades: list[dict] = []
        peak_equity = capital
        # B-01: side of the last SL/TP exit; same-direction re-entry is blocked
        # until the signal goes to 0 or flips.
        stopped_side = 0
        financing = 0.0
        dt_years = _dt_years(index) if _has_financing(self.cfg) else np.zeros(n)
        max_gross = self.cfg.max_gross_leverage
        # B-05: no fills on zero-volume bars; a SL/TP triggered where it cannot
        # fill becomes a pending exit, filled at the next fillable open.
        gate = _VolumeGate(vols)
        ref_vols = gate.ref_vols
        pending_exit = False
        # N-08: sign of the last fill if volume_limit cut it (0 otherwise).
        # The rest of that order completes in the same direction even inside
        # the rebalance band (and under ONE_POSITION_ONLY); a target that
        # moves back the other way inside the band supersedes it.
        capped = 0.0

        for i in range(n):
            # 0. Intrabar stop-loss / take-profit check
            exit_price = None if pending_exit else _intrabar_exit_price(
                pos, opens[i], highs[i], lows[i], sl_arr[i], tp_arr[i],
            )
            if exit_price is not None and not gate.can_fill(i, max(i - 1, 0)):
                pending_exit, exit_price = True, None
            if exit_price is not None:
                stopped_side = pos.side
                delta = -pos.holdings
                notional = abs(delta * exit_price)
                vol = ref_vols[max(i - 1, 0)]  # last known volume
                # N-03: intrabar, bar i's close is unknown; cost with bar i-1.
                cost = cost_model.compute(notional, exit_price, vol, bar_idx=max(i - 1, 0))
                fill_time = index[i]
                new_trades = _apply_fill(pos, 0.0, exit_price, cost, fill_time)
                trades.extend(new_trades)
                cash -= delta * exit_price + cost

            # 1. Mark to market at this bar's close
            equity = cash + pos.holdings * closes[i]
            equity_arr[i] = equity
            peak_equity = max(peak_equity, equity)

            # 2. Determine target position for NEXT bar
            if i >= n - 1:
                continue

            # 1b. Financing (B-04) on the balance held from open i to open i+1,
            #     booked before anything fills at open i+1; shorts at close i.
            if dt_years[i] > 0:
                short_notional = -pos.holdings * closes[i] if pos.holdings < 0 else 0.0
                fin = _financing_cost(cash, short_notional, dt_years[i], self.cfg)
                cash -= fin
                financing += fin

            # 2a. Resting SL/TP vs the next open, before that open's rebalance
            #     (B-01): a gap through a level exits at the open. A pending
            #     exit (B-05) fills at the first fillable open.
            fillable = gate.can_fill(i + 1, i)
            if pending_exit:
                gap_price = opens[i + 1] if fillable else None
            else:
                gap_price = _open_gap_exit_price(pos, opens[i + 1], sl_arr[i + 1],
                                                 tp_arr[i + 1])
                if gap_price is not None and not fillable:
                    pending_exit, gap_price = True, None
            if gap_price is not None:
                pending_exit = False
                stopped_side = pos.side
                delta = -pos.holdings
                cost = cost_model.compute(abs(delta * gap_price), gap_price, ref_vols[i],
                                          bar_idx=i)
                trades.extend(_apply_fill(pos, 0.0, gap_price, cost, index[i + 1]))
                cash -= delta * gap_price + cost

            target_weight = sigs[i]

            # 2b. No same-direction re-entry after a SL/TP exit until the signal
            #     goes to 0 or flips (B-01).
            if stopped_side != 0 and _signal_side(sigs[i]) != stopped_side:
                stopped_side = 0
            blocked = stopped_side != 0

            # 3. Risk adjustment
            if risk_manager is not None:
                target_weight = risk_manager.adjust(
                    i, target_weight, equity, peak_equity,
                    equity_curve=equity_arr[:i + 1],
                )
            if blocked:
                target_weight = 0.0
            if max_gross is not None:  # B-04 gross leverage limit
                target_weight = float(np.clip(target_weight, -max_gross, max_gross))

            # 3b. ONE_POSITION_ONLY: skip same-direction signals
            completing_entry = False
            if one_pos_arr[i] and pos.side != 0:
                sig_side = 1 if target_weight > _EPS else (-1 if target_weight < -_EPS else 0)
                if sig_side == pos.side:
                    if capped != pos.side:
                        continue
                    completing_entry = True

            fill_price = opens[i + 1]

            if fill_price <= 0:
                raise ValueError(
                    f"Fill price at bar {i+1} is {fill_price} "
                    f"(open price must be positive)"
                )
            # B-05: no fill on a zero-volume bar; the next fillable open fills
            # toward the latest target (no order book, nothing is carried).
            if not fillable:
                continue

            target_shares = (equity * target_weight) / fill_price
            delta_shares = target_shares - pos.holdings

            if abs(delta_shares) < _EPS:
                capped = 0.0
                continue
            completing = capped != 0 and np.sign(delta_shares) == capped
            if completing_entry and not completing:
                continue
            if not completing and _within_band(pos.holdings, target_shares, target_weight,
                                               fill_price, equity, rebalance_band):
                capped = 0.0
                continue

            # 4. Liquidity constraint — partial fill
            #    Use bar-i volume (last known) to avoid look-ahead bias.
            capped = 0.0
            if volume_limit is not None:
                max_fill = ref_vols[i] * volume_limit
                if abs(delta_shares) > max_fill:
                    sign = 1.0 if delta_shares > 0 else -1.0
                    delta_shares = sign * max_fill
                    target_shares = pos.holdings + delta_shares
                    capped = sign

            notional = abs(delta_shares * fill_price)
            vol = ref_vols[i]
            cost = cost_model.compute(notional, fill_price, vol, bar_idx=i)
            fill_time = index[i + 1]

            new_trades = _apply_fill(pos, target_shares, fill_price, cost, fill_time)
            trades.extend(new_trades)

            cash -= delta_shares * fill_price + cost

            if cash < 0 and not getattr(self, "_quiet", False):
                _log.warning(
                    "Cash went negative (%.2f) at bar %d. "
                    "Strategy may be over-leveraged.",
                    cash, i + 1,
                )

        if self.cfg.close_on_end and abs(pos.holdings) >= _EPS and n > 0:
            if gate.can_fill(n - 1, n - 1):
                fill_price = closes[-1]
                delta_shares = -pos.holdings
                notional = abs(delta_shares * fill_price)
                cost = cost_model.compute(notional, fill_price, ref_vols[-1], bar_idx=n - 1)
                trades.extend(_apply_fill(pos, 0.0, fill_price, cost, index[-1]))
                cash -= delta_shares * fill_price + cost
                equity_arr[-1] = cash
            else:  # B-05: left open, marked at the last close
                _log.warning("close_on_end: last bar has zero volume; position left open")
        if pending_exit and abs(pos.holdings) >= _EPS:
            _log.warning("SL/TP exit still pending at the end (zero-volume bars)")

        trades_df = (
            pd.DataFrame(trades)
            if trades
            else pd.DataFrame(columns=_TRADE_COLUMNS)
        )

        self._last_open_positions = _open_positions_df(
            pos, index[-1] if n else None, closes[-1] if n else 0.0,
        )
        self._last_traded_notional = pos.traded_notional
        self._last_costs = pos.costs_paid
        self._last_financing = financing
        return equity_arr, trades_df

    def _multi_targets(self, i, raw_weights, blocked, locked, equity, peak_equity,
                       equity_arr, max_gross) -> dict[str, float]:
        """Target weights for bar i's rebalance (see run_multi step 3)."""
        rm = self.cfg.risk_manager
        if rm is not None:
            targets = rm.adjust_multi(i, raw_weights, equity, peak_equity,
                                      equity_curve=equity_arr[:i + 1],
                                      blocked=blocked, locked=locked)
        else:
            targets = {n: locked.get(n, 0.0 if n in blocked else w)
                       for n, w in raw_weights.items()}
        if max_gross is not None:  # B-04 gross limit, same locked-aware rule
            tradable = [n for n in targets if n not in locked]
            locked_gross = sum(abs(locked[n]) for n in locked)
            free = sum(abs(targets[n]) for n in tradable)
            if locked_gross + free > max_gross:
                k = max(max_gross - locked_gross, 0.0) / free if free > 0 else 0.0
                targets = {n: (w * k if n in tradable else w) for n, w in targets.items()}
        return targets

    def _skips_rebalance(self, pos, target_weight, equity, fill_price, one_pos,
                         capped) -> str | None:
        """Why run_multi's fill step will leave this held position as it is,
        mirroring it: "one_pos" (ONE_POSITION_ONLY same-side skip), "band"
        (rebalance band), or None (it trades)."""
        if fill_price <= 0:
            return None
        target_shares = (equity * target_weight) / fill_price
        delta = target_shares - pos.holdings
        if abs(delta) < _EPS:
            return None
        completing = capped != 0 and np.sign(delta) == capped
        if one_pos and pos.side != 0:
            sig_side = 1 if target_weight > _EPS else (-1 if target_weight < -_EPS else 0)
            if sig_side == pos.side and not (capped == pos.side and completing):
                return "one_pos"
        if not completing and _within_band(pos.holdings, target_shares, target_weight,
                                           fill_price, equity, self.cfg.rebalance_band):
            return "band"
        return None

    def run_multi(
        self,
        prices: dict[str, pd.DataFrame],
        signals: dict[str, pd.DataFrame],
    ) -> Result:
        """Run a multi-asset backtest with shared cash and independent positions.

        Args:
            prices:  {asset_name: OHLCV DataFrame} — all must share the same index.
            signals: {asset_name: DataFrame with 'signal' column} — same keys as prices.

        Returns:
            Result with portfolio-level equity curve, combined trades, and metrics.
        """
        return self._for_this_run()._run_multi(prices, signals)

    def _run_multi(
        self,
        prices: dict[str, pd.DataFrame],
        signals: dict[str, pd.DataFrame],
        with_benchmark: bool = True,
    ) -> Result:
        _log.info(
            "Multi-asset backtest started: %d assets, capital=%.0f",
            len(prices), self.cfg.initial_capital,
        )
        if set(prices.keys()) != set(signals.keys()):
            raise ValueError(
                f"prices keys {set(prices.keys())} != "
                f"signals keys {set(signals.keys())}"
            )
        if not prices:
            raise ValueError("prices dict must not be empty")

        assets = sorted(prices.keys())
        ref_index = prices[assets[0]].index

        for name in assets:
            if not prices[name].index.equals(ref_index):
                raise ValueError(
                    f"Index of '{name}' does not match '{assets[0]}'"
                )
            if "signal" not in signals[name].columns:
                raise ValueError(
                    f"signals['{name}'] must contain a 'signal' column"
                )
            if not signals[name].index.equals(ref_index):
                raise ValueError(
                    f"signals['{name}'] index does not match price index"
                )

        from config import PositionMode

        capital = self.cfg.initial_capital
        cost_model = self.cfg.cost_model
        risk_manager = self.cfg.risk_manager
        volume_limit = self.cfg.volume_limit
        one_pos = self.cfg.position_mode == PositionMode.ONE_POSITION_ONLY
        stop_loss_pct = self.cfg.stop_loss_pct
        take_profit_pct = self.cfg.take_profit_pct
        n = len(ref_index)

        # Pre-extract arrays
        opens_d: dict[str, np.ndarray] = {}
        highs_d: dict[str, np.ndarray] = {}
        lows_d: dict[str, np.ndarray] = {}
        closes_d: dict[str, np.ndarray] = {}
        vols_d: dict[str, np.ndarray] = {}
        sigs_d: dict[str, np.ndarray] = {}

        for name in assets:
            opens_d[name] = prices[name]["open"].values
            highs_d[name] = prices[name]["high"].values
            lows_d[name] = prices[name]["low"].values
            closes_d[name] = prices[name]["close"].values
            vols_d[name] = prices[name]["volume"].values
            s = signals[name]["signal"].values
            if np.any(np.isnan(s)):
                raise ValueError(f"signals['{name}'] contain NaN values")
            sigs_d[name] = s
            _check_finite_prices(f"prices['{name}']", opens_d[name], highs_d[name],
                                 lows_d[name], closes_d[name])
            _check_traded_volume(self.cfg, f"prices['{name}']", vols_d[name])

        if risk_manager is not None:
            risk_manager.prepare_multi(closes_d, ref_index, self.cfg.periods_per_year,
                                       signals=sigs_d)

        # Prepare per-asset cost models (each asset needs its own state,
        # e.g. VolSlippageCost computes rolling vol from that asset's closes)
        cost_models: dict[str, object] = {}
        for name in assets:
            cm = copy.copy(cost_model)
            cm.prepare(closes_d[name].astype(np.float64), ref_index)
            cost_models[name] = cm

        # --- portfolio-level loop ---
        cash = capital
        positions: dict[str, _Pos] = {name: _Pos() for name in assets}
        equity_arr = np.empty(n)
        trades: list[dict] = []
        peak_equity = capital
        # B-01: per-asset side of the last SL/TP exit (same-direction re-entry
        # blocked until the signal goes to 0 or flips). Notes: the block is
        # applied before the leverage caps (N-07), so a blocked asset reserves
        # no budget; SL/TP exits, like the pre-open gap exit, are not limited by
        # volume_limit; a gap exit followed by a reversal is costed as two
        # fills (exit, then entry), which differs from one flip fill only for
        # convex cost models such as SqrtImpactCost.
        stopped_side: dict[str, int] = {name: 0 for name in assets}
        financing = 0.0
        dt_years = _dt_years(ref_index) if _has_financing(self.cfg) else np.zeros(n)
        max_gross = self.cfg.max_gross_leverage
        # B-05: per-asset volume gate and pending SL/TP exits (see _run_python).
        gates = {name: _VolumeGate(vols_d[name]) for name in assets}
        ref_vols_d = {name: gates[name].ref_vols for name in assets}
        pending_exit: dict[str, bool] = {name: False for name in assets}
        capped: dict[str, float] = {name: 0.0 for name in assets}  # N-08 (see _run_python)

        for i in range(n):
            # 0. Intrabar stop-loss / take-profit check (per-asset)
            for name in assets:
                pos = positions[name]
                exit_price = None if pending_exit[name] else _intrabar_exit_price(
                    pos, opens_d[name][i], highs_d[name][i], lows_d[name][i],
                    stop_loss_pct, take_profit_pct,
                )
                if exit_price is not None and not gates[name].can_fill(i, max(i - 1, 0)):
                    pending_exit[name], exit_price = True, None
                if exit_price is not None:
                    stopped_side[name] = pos.side
                    delta = -pos.holdings
                    notional = abs(delta * exit_price)
                    vol = ref_vols_d[name][max(i - 1, 0)]
                    cost = cost_models[name].compute(notional, exit_price, vol,
                                                     bar_idx=max(i - 1, 0))  # N-03
                    fill_time = ref_index[i]
                    new_trades = _apply_fill(pos, 0.0, exit_price, cost, fill_time)
                    for t in new_trades:
                        t["asset"] = name
                    trades.extend(new_trades)
                    cash -= delta * exit_price + cost

            # 1. Mark to market: equity = cash + sum(holdings_j * close_j)
            mtm = sum(
                positions[name].holdings * closes_d[name][i]
                for name in assets
            )
            equity = cash + mtm
            equity_arr[i] = equity
            peak_equity = max(peak_equity, equity)

            # 2. Fill targets for NEXT bar
            if i >= n - 1:
                continue

            # 1b. Financing (B-04) on the balance held from open i to open i+1.
            if dt_years[i] > 0:
                short_notional = sum(-positions[nm].holdings * closes_d[nm][i]
                                     for nm in assets if positions[nm].holdings < 0)
                fin = _financing_cost(cash, short_notional, dt_years[i], self.cfg)
                cash -= fin
                financing += fin

            # 2a. Resting SL/TP vs the next open, before the rebalance (B-01).
            for name in assets:
                pos = positions[name]
                fillable = gates[name].can_fill(i + 1, i)
                if pending_exit[name]:
                    gap_price = opens_d[name][i + 1] if fillable else None
                else:
                    gap_price = _open_gap_exit_price(pos, opens_d[name][i + 1],
                                                     stop_loss_pct, take_profit_pct)
                    if gap_price is not None and not fillable:
                        pending_exit[name], gap_price = True, None
                if gap_price is not None:
                    pending_exit[name] = False
                    stopped_side[name] = pos.side
                    delta = -pos.holdings
                    cost = cost_models[name].compute(abs(delta * gap_price), gap_price,
                                                     ref_vols_d[name][i], bar_idx=i)
                    new_trades = _apply_fill(pos, 0.0, gap_price, cost, ref_index[i + 1])
                    for t in new_trades:
                        t["asset"] = name
                    trades.extend(new_trades)
                    cash -= delta * gap_price + cost
                # 2b. Re-entry block resets when the signal goes to 0 or flips.
                if (stopped_side[name] != 0
                        and _signal_side(sigs_d[name][i]) != stopped_side[name]):
                    stopped_side[name] = 0

            # 3. Risk adjustment and gross caps (all assets at once). N-07 (user
            #    decision 2026-12-20): stopped-out assets (B-01) are blocked
            #    BEFORE the caps and reserve no budget; holdings that cannot
            #    change at the next open (zero volume, a band or one-position
            #    skip) count at their current exposure and only the other
            #    assets are scaled, so the actual gross stays within the caps.
            #    Exposures are valued at the fill price (open i+1), the price
            #    tradable targets are sized at. A position cut by volume_limit
            #    while reducing counts at the exposure it can actually reach.
            raw_weights = {name: float(sigs_d[name][i]) for name in assets}
            blocked = {name for name in assets if stopped_side[name] != 0}
            exposure = {name: (positions[name].holdings * opens_d[name][i + 1] / equity
                               if equity > 0 else 0.0) for name in assets}
            locked = {name: exposure[name] for name in assets
                      if abs(positions[name].holdings) >= _EPS
                      and not gates[name].can_fill(i + 1, i)}
            partial: set[str] = set()
            real_target: dict[str, float] = {}   # target before a partial lock (B12)
            skip_reason: dict[str, str] = {}
            for _ in range(2 * len(assets) + 1):
                targets = self._multi_targets(i, raw_weights, blocked, locked, equity,
                                              peak_equity, equity_arr, max_gross)
                more = {}
                for name in assets:
                    if name in locked or abs(positions[name].holdings) < _EPS:
                        continue
                    why = self._skips_rebalance(positions[name], targets[name], equity,
                                                opens_d[name][i + 1], one_pos, capped[name])
                    if why:
                        more[name] = exposure[name]
                        skip_reason[name] = why
                if volume_limit is not None:
                    for name in assets:
                        if name in locked or name in more:
                            continue
                        reach = _reachable_weight(positions[name].holdings, targets[name],
                                                  equity, opens_d[name][i + 1],
                                                  ref_vols_d[name][i] * volume_limit)
                        if reach is not None and abs(reach) > abs(targets[name]) + _EPS:
                            more[name] = reach
                            partial.add(name)
                            real_target[name] = targets[name]
                if not more:
                    break
                locked = {**locked, **more}

            # 4. Compute all fills, then execute sells before buys, so sell
            #    proceeds are in cash before buys execute. Buys are NOT
            #    pro-rated: cash can go negative (financed via debit_rate,
            #    bounded only by max_gross_leverage).
            sell_fills: list[tuple] = []  # (name, target, delta, price, cost)
            buy_fills: list[tuple] = []

            for name in assets:
                fill_price = opens_d[name][i + 1]
                if fill_price <= 0:
                    raise ValueError(
                        f"Fill price for '{name}' at bar {i+1} is {fill_price} "
                        f"(open price must be positive)"
                    )
                if not gates[name].can_fill(i + 1, i):  # B-05: latest target later
                    continue

                target_weight = targets[name]
                # B12: a ONE_POSITION_ONLY skip leaves the position AND its capped
                # (N-08) state as they are, as on the single-asset path; letting
                # it reach the zero-delta branch below would reset `capped` and
                # drop the completion of a capped entry.
                if skip_reason.get(name) == "one_pos":
                    continue
                # A band skip resets capped and does not trade, as on the
                # single path. Without this, the locked target (exposure
                # round-tripped through equity / open) can leave a float
                # residual above _EPS at very large share counts and trade a
                # phantom micro-fill (B12 review, condition 2).
                if skip_reason.get(name) == "band":
                    capped[name] = 0.0
                    continue

                # ONE_POSITION_ONLY: skip same-direction signals. B12: judged on
                # the REAL target, not a capped reduction's reachable weight
                # (which is on the position's side), as on the single-asset path.
                pos = positions[name]
                completing_entry = False
                if one_pos and pos.side != 0:
                    side_w = real_target.get(name, target_weight)
                    sig_side = 1 if side_w > _EPS else (-1 if side_w < -_EPS else 0)
                    if sig_side == pos.side:
                        if capped[name] != pos.side:
                            continue
                        completing_entry = True

                target_shares = (equity * target_weight) / fill_price
                delta_shares = target_shares - pos.holdings

                if abs(delta_shares) < _EPS:
                    capped[name] = 0.0
                    continue
                completing = capped[name] != 0 and np.sign(delta_shares) == capped[name]
                if completing_entry and not completing:
                    continue
                # B12: for a volume-capped reduction (partial) target_weight is
                # the weight the capped fill can reach; the band compares the
                # position with the REAL target, as the single-asset and Numba
                # paths do. For partial names this test is always False by
                # construction (step 3 joined them to `partial` only after the
                # same band test on the same target failed); it is kept as the
                # single-asset rule, not as a way to skip such a fill.
                band_w = real_target.get(name, target_weight)
                if not completing and _within_band(pos.holdings,
                                                   (equity * band_w) / fill_price,
                                                   band_w, fill_price, equity,
                                                   self.cfg.rebalance_band):
                    capped[name] = 0.0
                    continue

                # Liquidity constraint — partial fill
                #    Use bar-i volume (last known) to avoid look-ahead bias.
                capped[name] = 0.0
                if volume_limit is not None:
                    max_fill = ref_vols_d[name][i] * volume_limit
                    if abs(delta_shares) > max_fill:
                        sign = 1.0 if delta_shares > 0 else -1.0
                        delta_shares = sign * max_fill
                        target_shares = pos.holdings + delta_shares
                        capped[name] = sign
                    elif name in partial:   # trading to its reachable weight (N-07)
                        capped[name] = 1.0 if delta_shares > 0 else -1.0

                notional = abs(delta_shares * fill_price)
                vol = ref_vols_d[name][i]
                cost = cost_models[name].compute(notional, fill_price, vol, bar_idx=i)
                entry = (name, target_shares, delta_shares, fill_price, cost)
                if delta_shares < 0:
                    sell_fills.append(entry)
                else:
                    buy_fills.append(entry)

            # Execute sells first — frees cash for buys
            for name, target_shares, delta_shares, fill_price, cost in sell_fills:
                fill_time = ref_index[i + 1]
                new_trades = _apply_fill(
                    positions[name], target_shares, fill_price, cost, fill_time,
                )
                for t in new_trades:
                    t["asset"] = name
                trades.extend(new_trades)
                cash -= delta_shares * fill_price + cost

            # Execute buys (sell proceeds already in cash)
            for name, target_shares, delta_shares, fill_price, cost in buy_fills:
                fill_time = ref_index[i + 1]
                new_trades = _apply_fill(
                    positions[name], target_shares, fill_price, cost, fill_time,
                )
                for t in new_trades:
                    t["asset"] = name
                trades.extend(new_trades)
                cash -= delta_shares * fill_price + cost

        # Liquidate every open position at the last close (A-13; same rule as
        # the single-asset path).
        if self.cfg.close_on_end and n > 0:
            for name in assets:
                pos = positions[name]
                if abs(pos.holdings) < _EPS:
                    continue
                if not gates[name].can_fill(n - 1, n - 1):  # B-05: left open
                    _log.warning("close_on_end: '%s' last bar has zero volume; "
                                 "position left open", name)
                    continue
                fill_price = closes_d[name][-1]
                delta_shares = -pos.holdings
                notional = abs(delta_shares * fill_price)
                cost = cost_models[name].compute(notional, fill_price, ref_vols_d[name][-1],
                                                 bar_idx=n - 1)
                new_trades = _apply_fill(pos, 0.0, fill_price, cost, ref_index[-1])
                for t in new_trades:
                    t["asset"] = name
                trades.extend(new_trades)
                cash -= delta_shares * fill_price + cost
            equity_arr[-1] = cash + sum(positions[nm].holdings * closes_d[nm][-1]
                                        for nm in assets)

        if trades:
            trades_df = pd.DataFrame(trades)
        else:
            cols = _TRADE_COLUMNS + ["asset"]
            trades_df = pd.DataFrame(columns=cols)

        equity_curve = pd.Series(equity_arr, index=ref_index)

        # Open positions at the end, one row per asset (A-13).
        op_frames = []
        for name in assets:
            op = _open_positions_df(positions[name], ref_index[-1] if n else None,
                                    closes_d[name][-1] if n else 0.0)
            op["asset"] = name
            op_frames.append(op)
        open_positions = pd.concat(op_frames, ignore_index=True) if any(
            len(f) for f in op_frames) else op_frames[0].iloc[0:0]

        # Benchmark (user decisions 2026-12-19 / B-07 2026-12-20): equal-weight
        # buy & hold (weight 1/N per asset from open[1], never rebalanced),
        # through the same engine, timing and costs as the strategy.
        benchmark_equity = None
        if with_benchmark:
            w = {name: pd.DataFrame({"signal": 1.0 / len(assets)}, index=ref_index)
                 for name in assets}
            bench = self._benchmark_runner()._run_multi(prices, w, with_benchmark=False)
            benchmark_equity = bench.equity_curve

        traded_notional = sum(p.traded_notional for p in positions.values())
        metrics = m.compute_standard_metrics(
            equity_curve, trades_df, capital,
            risk_free=self.cfg.risk_free_rate,
            periods_per_year=self.cfg.periods_per_year,
            benchmark_equity=benchmark_equity,
            traded_notional=traded_notional,
        )

        _log.info(
            "Multi-asset backtest complete: %d trades, return=%.2f%%, sharpe=%.2f",
            metrics["total_trades"], metrics["total_return"] * 100, metrics["sharpe"],
        )
        return Result(equity_curve=equity_curve, trades=trades_df, metrics=metrics,
                      open_positions=open_positions, benchmark_equity=benchmark_equity,
                      periods_per_year=self.cfg.periods_per_year,
                      traded_notional=traded_notional, financing_paid=financing,
                      costs_paid=sum(p.costs_paid for p in positions.values()))
