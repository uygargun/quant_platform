"""
Risk management layer for the backtesting engine.

RiskManager transforms raw strategy signals into risk-adjusted position weights.
Applied per-bar during the backtest loop, between signal generation and execution.

Features:
  - Volatility targeting: scale signals to achieve a target annual portfolio vol
  - Position constraints: per-asset max weight + total leverage cap
  - Drawdown control: piecewise-linear exposure reduction based on live drawdown
  - Multi-asset vol balancing: scale weights inversely to asset volatility
  - Kelly criterion sizing: scale signals by Kelly-optimal fraction of capital

Integration:
  Pass a RiskManager to BacktestConfig(risk_manager=...).
  The Backtester calls prepare()/adjust() automatically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine.metrics import infer_periods

_MAX_VOL_SCALE = 5.0  # cap vol-targeting scalar to prevent blow-up in dead markets


class RiskManager:
    """Risk management layer that adjusts raw signals bar-by-bar.

    The backtester calls ``prepare()``/``prepare_multi()`` and ``adjust*()``
    on a per-run deep copy (F-01), so the instance held by ``BacktestConfig``
    is never prepared and can be shared between runs and threads.

    Args:
        vol_target:          Annualized target vol (e.g. 0.15 for 15%).
                             None = disabled.
        vol_lookback:        Rolling window for vol estimation (bars).
        max_position_weight: Max absolute weight per asset (e.g. 1.0).
        max_leverage:        Max sum(abs(weights)) across portfolio.
        dd_thresholds:       List of (drawdown_pct, scale_factor) breakpoints.
                             Drawdown is positive (0.20 = 20% peak-to-trough).
                             Linear interpolation between (0, 1.0) and breakpoints.
                             Example: [(0.20, 0.5), (0.30, 0.0)]
                                20% DD → 50% exposure, 30% DD → flat.
                             Empty list = disabled.
        vol_balance:         Scale multi-asset weights inversely to their
                             rolling volatility (equalise risk contribution).
        kelly_fraction:      Kelly criterion scaling factor.
                             0 = disabled, 0.5 = half-Kelly (recommended),
                             1.0 = full Kelly.
        kelly_lookback:      Trailing bars for Kelly return estimation.
        vol_target_mode:     "asset" (default): each asset scaled to the target
                             by its own vol (scalar target / sigma_asset; hits
                             the target only for |signal| = 1, and the
                             max_position_weight clamp caps any scale-up).
                             "portfolio" (B-08): the weight vector is scaled
                             so sqrt(w' Sigma w * P) equals the target, Sigma
                             the covariance of returns over vol_lookback bars
                             (single asset: w^2 sigma^2, so the position's own
                             vol hits the target whatever |signal| is).

    Kelly (B-09): estimated from the strategy's unscaled returns, pre-Kelly
    weight[t-1] x asset close-to-close return[t] (before costs), over the
    last kelly_lookback bars; warm-up 1.0; zero variance -> 2.0 if the mean is
    positive, else 0. prepare() must be given the signal series.
    """

    def __init__(
        self,
        vol_target: float | None = None,
        vol_lookback: int = 20,
        max_position_weight: float = 1.0,
        max_leverage: float = 2.0,
        dd_thresholds: list[tuple[float, float]] | None = None,
        vol_balance: bool = False,
        kelly_fraction: float = 0.0,
        kelly_lookback: int = 252,
        vol_target_mode: str = "asset",
    ):
        if vol_target_mode not in ("asset", "portfolio"):
            raise ValueError(
                f"vol_target_mode must be 'asset' or 'portfolio', got {vol_target_mode!r}")
        self.vol_target = vol_target
        self.vol_lookback = vol_lookback
        self.max_position_weight = max_position_weight
        self.max_leverage = max_leverage
        self.dd_thresholds = dd_thresholds or []
        self.vol_balance = vol_balance
        self.kelly_fraction = kelly_fraction
        self.kelly_lookback = max(kelly_lookback, 2)
        self.vol_target_mode = vol_target_mode

        # Internal state — set by prepare() / prepare_multi()
        self._vol_scalars: np.ndarray | None = None
        self._vol_scalars_multi: dict[str, np.ndarray] | None = None
        self._vol_balance_scalars: dict[str, np.ndarray] | None = None
        self._periods_per_year: int = 252
        self._port_sigma: np.ndarray | None = None   # portfolio mode, single (annualized)
        self._port_cov: np.ndarray | None = None     # portfolio mode, multi (n, A, A) per period
        self._assets: list[str] | None = None
        self._kelly: np.ndarray | None = None        # per-bar Kelly scale, single
        self._kelly_multi: np.ndarray | None = None  # per-bar Kelly scale, multi

    # ------------------------------------------------------------------ #
    #  Preparation (called once before the bar loop)                      #
    # ------------------------------------------------------------------ #

    @property
    def _portfolio_mode(self) -> bool:
        return self.vol_target is not None and self.vol_target_mode == "portfolio"

    def prepare(self, closes: np.ndarray, index: pd.Index, periods_per_year: int = 0,
                signals: np.ndarray | None = None):
        """Pre-compute rolling vol scalars (and Kelly scales) for one asset.

        periods_per_year > 0 (BacktestConfig.periods_per_year) overrides the
        inferred annualization factor (B-06). ``signals`` (the raw signal
        series) is required when Kelly is enabled (B-09).
        """
        self._periods_per_year = periods_per_year if periods_per_year > 0 else infer_periods(index)
        closes = np.asarray(closes, dtype=np.float64)
        if self.vol_target is not None:
            if self._portfolio_mode:
                self._port_sigma = self._rolling_sigma(_returns(closes))
            else:
                self._vol_scalars = self._compute_vol_scalars(closes)
        if self.kelly_fraction > 0 and signals is not None:
            sig = np.asarray(signals, dtype=np.float64)
            pre = np.array([self._vol_scale_single(t, sig[t]) * sig[t] for t in range(len(sig))])
            r = np.zeros(len(sig))
            r[1:] = pre[:-1] * _returns(closes)[1:]
            self._kelly = self._kelly_series(r)

    def prepare_multi(
        self, closes_dict: dict[str, np.ndarray], index: pd.Index,
        periods_per_year: int = 0, signals: dict[str, np.ndarray] | None = None,
    ):
        """Pre-compute rolling vol scalars (and Kelly scales) for multi-asset mode."""
        self._periods_per_year = periods_per_year if periods_per_year > 0 else infer_periods(index)
        self._assets = sorted(closes_dict)

        if self.vol_target is not None:
            if self._portfolio_mode:
                rets = np.column_stack([_returns(np.asarray(closes_dict[a], float))
                                        for a in self._assets])
                self._port_cov = self._rolling_cov(rets)
            else:
                self._vol_scalars_multi = {
                    name: self._compute_vol_scalars(c)
                    for name, c in closes_dict.items()
                }

        if self.vol_balance:
            self._vol_balance_scalars = self._compute_balance_scalars(
                closes_dict,
            )

        if self.kelly_fraction > 0 and signals is not None:
            n = len(index)
            rets = {a: _returns(np.asarray(closes_dict[a], float)) for a in self._assets}
            r = np.zeros(n)
            prev = None
            for t in range(n):
                w = self._pre_kelly_multi(t, {a: float(signals[a][t]) for a in self._assets})
                if prev is not None:
                    r[t] = sum(prev[a] * rets[a][t] for a in self._assets)
                prev = w
            self._kelly_multi = self._kelly_series(r)

    # ------------------------------------------------------------------ #
    #  Per-bar adjustment                                                 #
    # ------------------------------------------------------------------ #

    def adjust(
        self,
        bar: int,
        raw_weight: float,
        equity: float,
        peak_equity: float,
        equity_curve: np.ndarray | None = None,
    ) -> float:
        """Adjust a single raw signal weight for risk controls.

        Order: vol target → Kelly → position clamp → drawdown control.
        max_position_weight is a hard limit on the result (A-12): Kelly sizes
        up only to the cap, and drawdown control (which only reduces) is last.
        ``equity_curve`` is accepted for compatibility and no longer used:
        Kelly is estimated from unscaled returns (B-09).
        """
        # 1. Volatility targeting (asset or portfolio mode, B-08)
        w = raw_weight * self._vol_scale_single(bar, raw_weight)

        # 2. Kelly criterion (before the caps, A-12)
        if self.kelly_fraction > 0:
            w *= self._kelly_at(self._kelly, bar)

        # 3. Position constraint (hard limit)
        w = np.clip(w, -self.max_position_weight, self.max_position_weight)

        # 4. Drawdown control
        w *= self._dd_scale(equity, peak_equity)

        return float(w)

    def adjust_multi(
        self,
        bar: int,
        raw_weights: dict[str, float],
        equity: float,
        peak_equity: float,
        equity_curve: np.ndarray | None = None,
        blocked=(),
        locked: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Adjust multi-asset raw signal weights for risk controls.

        Order: vol target / vol balance → Kelly → position clamp → leverage
        cap → drawdown control. max_position_weight and max_leverage are
        hard limits on the result (A-12); drawdown control, which only
        reduces, is the final gate.

        N-07: ``blocked`` assets (stopped out, B-01) are set to 0 first, so
        they reserve no leverage budget. ``locked`` maps assets that cannot
        trade this bar to their current exposure (weight of equity): they are
        returned unchanged, count toward the leverage cap at that exposure,
        and only the other assets are scaled, so the actual gross stays
        within the cap. Drawdown control likewise scales tradable assets only.
        """
        locked = locked or {}
        weights = {n: (0.0 if n in blocked else float(w)) for n, w in raw_weights.items()}
        weights = self._pre_kelly_multi(bar, weights)

        # 3. Kelly criterion (before the caps, A-12)
        if self.kelly_fraction > 0:
            k = self._kelly_at(self._kelly_multi, bar)
            weights = {n: w * k for n, w in weights.items()}

        # 4. Per-asset position constraint (hard limit)
        for name in weights:
            weights[name] = float(np.clip(
                weights[name],
                -self.max_position_weight,
                self.max_position_weight,
            ))

        # 5. Portfolio leverage constraint (hard limit on actual gross)
        tradable = [n for n in weights if n not in locked]
        locked_gross = sum(abs(v) for v in locked.values())
        total_abs = locked_gross + sum(abs(weights[n]) for n in tradable)
        if total_abs > self.max_leverage:
            free = sum(abs(weights[n]) for n in tradable)
            scale = max(self.max_leverage - locked_gross, 0.0) / free if free > 0 else 0.0
            for n in tradable:
                weights[n] *= scale

        # 6. Drawdown control (final gate, tradable assets)
        dd_s = self._dd_scale(equity, peak_equity)
        if dd_s < 1.0:
            for n in tradable:
                weights[n] *= dd_s

        for n, exposure in locked.items():
            weights[n] = float(exposure)
        return weights

    # ------------------------------------------------------------------ #
    #  Internal computations                                              #
    # ------------------------------------------------------------------ #

    def _vol_scale_single(self, bar: int, w: float) -> float:
        """Vol-target multiplier for one asset at ``bar`` (1.0 when off)."""
        if self.vol_target is None:
            return 1.0
        if not self._portfolio_mode:
            return float(self._vol_scalars[bar]) if self._vol_scalars is not None else 1.0
        sigma = self._port_sigma[bar] if self._port_sigma is not None else np.nan
        if not np.isfinite(sigma) or w == 0:
            return 1.0
        return float(min(self.vol_target / (abs(w) * sigma), _MAX_VOL_SCALE))

    def _pre_kelly_multi(self, bar: int, weights: dict[str, float]) -> dict[str, float]:
        """Vol targeting and vol balance: the pre-Kelly weights (B-09)."""
        weights = dict(weights)
        if self._vol_scalars_multi is not None:          # asset mode, per asset
            for name in weights:
                weights[name] *= self._vol_scalars_multi[name][bar]
        if self._vol_balance_scalars is not None:        # cross-asset balance
            for name in weights:
                weights[name] *= self._vol_balance_scalars[name][bar]
        if self._portfolio_mode and self._port_cov is not None:   # portfolio mode, w' S w
            cov = self._port_cov[bar]
            if np.all(np.isfinite(cov)):
                w = np.array([weights.get(a, 0.0) for a in self._assets])
                var = float(w @ cov @ w) * self._periods_per_year
                if var > 1e-20:
                    k = min(self.vol_target / np.sqrt(var), _MAX_VOL_SCALE)
                    weights = {n: v * k for n, v in weights.items()}
        return weights

    def _kelly_at(self, series: np.ndarray | None, bar: int) -> float:
        if series is None:
            raise ValueError(
                "Kelly sizing needs the signal series: call prepare()/prepare_multi() "
                "with signals= (B-09: estimated from unscaled strategy returns)")
        return float(series[bar])

    def _kelly_series(self, r: np.ndarray) -> np.ndarray:
        """Per-bar Kelly scale from unscaled returns r (r[0] unused).

        Bar t uses r[t-lb+1 .. t] (lb = kelly_lookback returns): fraction *
        mean / var (ddof 1) clipped to [0, 2]; t < lb -> 1.0 (warm-up); zero
        variance -> 2.0 if mean > 0 else 0 (user decision 2026-12-20).
        """
        lb = self.kelly_lookback
        out = np.ones(len(r))
        for t in range(lb, len(r)):
            win = r[t - lb + 1:t + 1]
            win = win[np.isfinite(win)]
            if len(win) < 2:
                continue
            mu, var = win.mean(), win.var(ddof=1)
            if var < 1e-16:
                out[t] = 2.0 if mu > 0 else 0.0
            else:
                out[t] = float(np.clip(self.kelly_fraction * mu / var, 0.0, 2.0))
        return out

    def _rolling_sigma(self, rets: np.ndarray) -> np.ndarray:
        """Annualized rolling std over vol_lookback returns; NaN in warm-up."""
        lb = self.vol_lookback
        sd = pd.Series(rets).rolling(lb, min_periods=lb).std(ddof=1).to_numpy().copy()
        sd[np.arange(len(rets)) < lb] = np.nan
        sd = sd * np.sqrt(self._periods_per_year)
        sd[~(sd > 1e-10)] = np.nan
        return sd

    def _rolling_cov(self, rets: np.ndarray) -> np.ndarray:
        """Per-period covariance of returns over the vol_lookback bars ending
        at t (ddof 1), shape (n, A, A); NaN before bar vol_lookback."""
        n, a = rets.shape
        lb = self.vol_lookback
        out = np.full((n, a, a), np.nan)
        for t in range(lb, n):
            out[t] = np.cov(rets[t - lb + 1:t + 1], rowvar=False, ddof=1).reshape(a, a)
        return out

    def _compute_vol_scalars(self, closes: np.ndarray) -> np.ndarray:
        """Per-bar scalar: vol_target / rolling_realized_vol.

        During the warmup period (< vol_lookback bars), scalar is 1.0.
        Capped at _MAX_VOL_SCALE to prevent blow-up in dead markets.
        """
        n = len(closes)
        scalars = np.ones(n)

        rets = np.empty(n)
        rets[0] = 0.0
        rets[1:] = np.diff(closes) / closes[:-1]

        sqrt_periods = np.sqrt(self._periods_per_year)
        lb = self.vol_lookback

        rolling_std = pd.Series(rets).rolling(lb, min_periods=lb).std(ddof=1).values
        realized_vol = rolling_std * sqrt_periods

        # Apply only after warmup and where vol is meaningful
        mask = (np.arange(n) >= lb) & ~np.isnan(realized_vol) & (realized_vol > 1e-10)
        scalars[mask] = np.minimum(self.vol_target / realized_vol[mask], _MAX_VOL_SCALE)

        return scalars

    def _compute_balance_scalars(
        self, closes_dict: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Inverse-vol balance: scale each asset by median_vol / asset_vol.

        This equalises risk contribution across assets:
        volatile assets get smaller weights, stable assets get larger.
        During warmup, scalar is 1.0.
        """
        assets = sorted(closes_dict.keys())
        n = len(next(iter(closes_dict.values())))
        sqrt_periods = np.sqrt(self._periods_per_year)
        lb = self.vol_lookback

        # Vectorized rolling vol per asset
        vol_rows: list[np.ndarray] = []
        for name in assets:
            c = closes_dict[name]
            rets = np.empty(n)
            rets[0] = 0.0
            rets[1:] = np.diff(c) / c[:-1]
            rolling_std = (
                pd.Series(rets).rolling(lb, min_periods=lb)
                .std(ddof=1).fillna(0.0).values
            )
            vol_rows.append(rolling_std * sqrt_periods)

        # Stack into (n_assets, n) matrix for vectorized cross-asset median
        vol_matrix = np.stack(vol_rows)  # (n_assets, n)

        # Per-bar median across assets (ignoring near-zero vols)
        masked = np.where(vol_matrix > 1e-10, vol_matrix, np.nan)
        with np.errstate(all="ignore"):
            bar_medians = np.nanmedian(masked, axis=0)  # (n,)

        # Build scalars: median_vol / asset_vol where valid
        warmup_mask = np.arange(n) >= lb
        scalars: dict[str, np.ndarray] = {}
        for j, name in enumerate(assets):
            s = np.ones(n)
            valid = warmup_mask & (vol_matrix[j] > 1e-10) & ~np.isnan(bar_medians)
            s[valid] = bar_medians[valid] / vol_matrix[j, valid]
            scalars[name] = s

        return scalars

    def _dd_scale(self, equity: float, peak_equity: float) -> float:
        """Piecewise-linear exposure scale based on drawdown.

        Interpolates between (0%, 100%) and configured breakpoints.
        Returns a float in [0, 1].
        """
        if not self.dd_thresholds or peak_equity <= 0:
            return 1.0

        dd = (peak_equity - equity) / peak_equity
        if dd <= 0:
            return 1.0

        # Build piecewise-linear function: (0, 1.0) → (t1, s1) → (t2, s2) → …
        points = [(0.0, 1.0)] + sorted(self.dd_thresholds, key=lambda x: x[0])

        for j in range(len(points) - 1):
            dd0, s0 = points[j]
            dd1, s1 = points[j + 1]
            if dd <= dd1:
                if dd1 == dd0:
                    return s1
                frac = (dd - dd0) / (dd1 - dd0)
                return s0 + frac * (s1 - s0)

        # Beyond last threshold: hold last scale factor
        return points[-1][1]


def _returns(closes: np.ndarray) -> np.ndarray:
    """Close-to-close simple returns, 0 at bar 0."""
    r = np.zeros(len(closes))
    r[1:] = np.diff(closes) / closes[:-1]
    return r
