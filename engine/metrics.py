"""
Standalone performance metrics — pure functions on Series.
Each function: Series in -> float out. No engine coupling.

To add a new metric:
  1. Write a function here (Series -> float)
  2. Add one line to the metrics dict in backtest.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_SECONDS_PER_YEAR = 365.25 * 86400


def infer_periods(index: pd.Index) -> int:
    """Infer the annualization factor as the index's empirical bar rate (B-06):

        periods = (bars - 1) / years elapsed,   1 year = 365.25 days

    This adapts to any calendar: about 6,250 for 24x5 FX hourly, 365 for
    crypto daily, about 252 for equity daily (holidays included). Samples
    shorter than a week overstate it (no weekend inside the span), and FX
    daily counts Sunday-stub bars (see B-13). For explicit control set
    BacktestConfig.periods_per_year.

    The rate uses only the first and last timestamps, so one stray endpoint
    bar far from the rest distorts it. Raises on an unsorted or duplicated
    index (the rate would be silently wrong). Falls back to 252 if inference
    is impossible (non-datetime index, < 2 points).
    """
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return 252
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("infer_periods needs a sorted index without duplicate timestamps")
    span = (index[-1] - index[0]).total_seconds()
    if span <= 0:
        return 252
    return max(1, int(round((len(index) - 1) * _SECONDS_PER_YEAR / span)))


def effective_periods(periods_per_year: int, index: pd.Index) -> int:
    """The annualization factor actually used: the configured value if > 0,
    else infer_periods(index). Pass this to the Sharpe inference functions."""
    return periods_per_year if periods_per_year > 0 else infer_periods(index)


def sharpe(returns: pd.Series, risk_free: float = 0.0, periods: int = 0) -> float:
    """Annualized Sharpe ratio. Infers periods from index if not provided."""
    if periods <= 0:
        periods = infer_periods(returns.index)
    excess = returns - risk_free / periods
    std = excess.std()
    if std == 0 or np.isnan(std):
        return 0.0
    return float(excess.mean() / std * np.sqrt(periods))


def sortino(returns: pd.Series, risk_free: float = 0.0, periods: int = 0) -> float:
    """Annualized Sortino ratio: mean excess return / target downside
    deviation, sqrt(mean(min(r - MAR, 0)^2)) over ALL observations, MAR =
    risk_free / periods (C-03). 0.0 when there is no downside."""
    if periods <= 0:
        periods = infer_periods(returns.index)
    excess = (returns - risk_free / periods).dropna()   # NaN skipped, as in sharpe()
    down_dev = float(np.sqrt(np.mean(np.minimum(excess.to_numpy(), 0.0) ** 2)))
    if down_dev == 0 or np.isnan(down_dev):
        return 0.0
    return float(excess.mean() / down_dev * np.sqrt(periods))


def max_drawdown(equity: pd.Series) -> float:
    """Maximum peak-to-trough drawdown as a negative decimal (e.g. -0.15)."""
    peak = equity.cummax()
    dd = (equity - peak) / peak
    return float(dd.min())


def cagr(equity: pd.Series) -> float:
    """Compound annual growth rate. Assumes DatetimeIndex.

    Returns 0.0 for time spans under 1 day to avoid overflow.
    """
    if len(equity) < 2 or equity.iloc[0] == 0:
        return 0.0
    total_days = (equity.index[-1] - equity.index[0]).total_seconds() / 86400
    if total_days < 1:
        return 0.0
    years = total_days / 365.25
    total_return = equity.iloc[-1] / equity.iloc[0]
    if total_return <= 0:
        return -1.0
    return float(total_return ** (1 / years) - 1)


def win_rate(trade_pnls: pd.Series) -> float:
    """Fraction of trades with positive PnL."""
    if len(trade_pnls) == 0:
        return 0.0
    return float((trade_pnls > 0).sum() / len(trade_pnls))


def profit_factor(trade_pnls: pd.Series) -> float:
    """Gross profit / gross loss. inf if no losing trades."""
    gains = trade_pnls[trade_pnls > 0].sum()
    losses = abs(trade_pnls[trade_pnls < 0].sum())
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / losses)


def avg_trade(trade_pnls: pd.Series) -> float:
    """Mean PnL per trade."""
    if len(trade_pnls) == 0:
        return 0.0
    return float(trade_pnls.mean())


def volatility(returns: pd.Series, periods: int = 0) -> float:
    """Annualized volatility. Infers periods from index if not provided."""
    if periods <= 0:
        periods = infer_periods(returns.index)
    std = returns.std()
    if np.isnan(std):
        return 0.0
    return float(std * np.sqrt(periods))


def skewness(returns: pd.Series) -> float:
    """Sample skewness of returns (Fisher definition, bias=True for consistency)."""
    if len(returns) < 3:
        return 0.0
    return float(returns.skew())


def kurtosis(returns: pd.Series) -> float:
    """Excess kurtosis (normal = 0). Uses Fisher definition."""
    if len(returns) < 4:
        return 0.0
    return float(returns.kurtosis())


# ─── Benchmark-relative metrics ─────────────────────────────────────


def beta(strat_returns: pd.Series, bench_returns: pd.Series) -> float:
    """OLS beta: cov(strat, bench) / var(bench)."""
    if len(strat_returns) < 2 or len(bench_returns) < 2:
        return 0.0
    var_b = bench_returns.var()
    if var_b == 0 or np.isnan(var_b):
        return 0.0
    return float(strat_returns.cov(bench_returns) / var_b)


def alpha(
    strat_returns: pd.Series,
    bench_returns: pd.Series,
    risk_free: float = 0.0,
    periods: int = 0,
) -> float:
    """Annualized Jensen's alpha: E[R_s] - (rf + beta * (E[R_b] - rf))."""
    if periods <= 0:
        periods = infer_periods(strat_returns.index)
    b = beta(strat_returns, bench_returns)
    rf_per_period = risk_free / periods
    excess_strat = strat_returns.mean() - rf_per_period
    excess_bench = bench_returns.mean() - rf_per_period
    alpha_per_period = excess_strat - b * excess_bench
    return float(alpha_per_period * periods)


def tracking_error(
    strat_returns: pd.Series,
    bench_returns: pd.Series,
    periods: int = 0,
) -> float:
    """Annualized tracking error: std(strat - bench) * sqrt(periods)."""
    if len(strat_returns) < 2:
        return 0.0
    if periods <= 0:
        periods = infer_periods(strat_returns.index)
    excess = strat_returns - bench_returns
    te = excess.std()
    if np.isnan(te):
        return 0.0
    return float(te * np.sqrt(periods))


def information_ratio(
    strat_returns: pd.Series,
    bench_returns: pd.Series,
    periods: int = 0,
) -> float:
    """Annualized information ratio: mean(excess) / std(excess) * sqrt(periods)."""
    if len(strat_returns) < 2:
        return 0.0
    if periods <= 0:
        periods = infer_periods(strat_returns.index)
    excess = strat_returns - bench_returns
    te = excess.std()
    if te == 0 or np.isnan(te):
        return 0.0
    return float(excess.mean() / te * np.sqrt(periods))


# ── Standard metric bundle ───────────────────────────────────────────

_SUMMARY_FMT = {
    "total_return":  "{:>+10.2%}",
    "cagr":          "{:>+10.2%}",
    "sharpe":        "{:>10.2f}",
    "sortino":       "{:>10.2f}",
    "max_drawdown":  "{:>+10.2%}",
    "volatility":    "{:>10.2%}",
    "win_rate":      "{:>10.2%}",
    "profit_factor": "{:>10.2f}",
    "avg_trade":     "{:>+10.2f}",
    "total_trades":  "{:>10d}",
    "turnover":      "{:>10.2f}",
}


def round_trip_pnls(trades: pd.DataFrame) -> pd.Series:
    """Net P&L per round trip: fill rows grouped by (asset, entry_time, side)."""
    if len(trades) == 0:
        return pd.Series(dtype=float)
    keys = [c for c in ("asset", "entry_time", "side") if c in trades.columns]
    return trades.groupby(keys, sort=False, dropna=False)["pnl"].sum().reset_index(drop=True)


def compute_standard_metrics(
    equity_curve: pd.Series,
    trades: pd.DataFrame,
    initial_capital: float,
    risk_free: float = 0.0,
    periods_per_year: int = 0,
    benchmark_equity: pd.Series | None = None,
    traded_notional: float | None = None,
) -> dict:
    """Compute the standard metric bundle every engine entry point reports.

    Trade statistics (total_trades, win_rate, profit_factor, avg_trade) are
    computed on ROUND TRIPS (B-02): the fill rows of one position from entry
    until flat or flip share (asset, entry_time, side) and their P&L is summed.
    A position still open at the end counts with its realized part only.
    ``turnover`` (when *traded_notional* is given) = traded notional / mean
    equity, annualized: x P / bars.

    Benchmark-relative metrics (alpha, beta, information ratio, tracking
    error) are included only when *benchmark_equity* is given.
    """
    returns = equity_curve.pct_change().fillna(0.0)
    trade_pnls = round_trip_pnls(trades)
    periods = (
        periods_per_year if periods_per_year > 0
        else infer_periods(equity_curve.index)
    )
    metrics = {
        "total_return":  float(equity_curve.iloc[-1] / initial_capital - 1),
        "cagr":          cagr(equity_curve),
        "sharpe":        sharpe(returns, risk_free, periods=periods),
        "sortino":       sortino(returns, risk_free, periods=periods),
        "max_drawdown":  max_drawdown(equity_curve),
        "volatility":    volatility(returns, periods=periods),
        "win_rate":      win_rate(trade_pnls),
        "profit_factor": profit_factor(trade_pnls),
        "avg_trade":     avg_trade(trade_pnls),
        "total_trades":  len(trade_pnls),
    }
    if traded_notional is not None:
        mean_eq = float(equity_curve.mean()) if len(equity_curve) else 0.0
        metrics["turnover"] = (
            float(traded_notional / mean_eq * periods / len(equity_curve))
            if mean_eq > 0 else 0.0
        )
    if benchmark_equity is not None:
        bench_returns = benchmark_equity.pct_change().fillna(0.0)
        metrics.update({
            "alpha":             alpha(returns, bench_returns, risk_free, periods),
            "beta":              beta(returns, bench_returns),
            "information_ratio": information_ratio(returns, bench_returns, periods),
            "tracking_error":    tracking_error(returns, bench_returns, periods),
        })
    return metrics


def format_metric_lines(metrics: dict, indent: str = "  ") -> list[str]:
    """Format the standard metrics as aligned display lines."""
    lines = []
    for key, template in _SUMMARY_FMT.items():
        if key in metrics:
            label = key.replace("_", " ").title()
            lines.append(f"{indent}{label:<20s}{template.format(metrics[key])}")
    return lines
