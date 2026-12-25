"""
Monte Carlo simulation layer for backtest results.

Takes a backtest Result (equity curve), resamples the returns via
bootstrap or block bootstrap, and produces distributional statistics:
  - final return distribution
  - worst-case drawdown
  - probability of ruin

Plotting: a sample of faded equity paths (``max_paths_kept``) + percentile
bands (5%, 50%, 95%) on the result's bar grid.

Memory (F-03): paths are simulated in chunks of about ``_CHUNK_ELEMENTS``
values; what is kept is n_paths x min(n_bars, max_grid) values for the
percentile bands (8 bytes each: ~1.6 GB at 100,000 paths and the default
2000-bar grid) plus the kept path sample.
"""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd


@dataclass
class MonteCarloResult:
    """Container for Monte Carlo simulation output."""
    # F-03: a SAMPLE of equity paths for plotting, (n_kept, len(grid)): the
    # first max_paths_kept paths at the grid bars. Statistics below use all.
    paths: np.ndarray
    final_returns: np.ndarray       # (n_paths,) total return per path
    max_drawdowns: np.ndarray       # (n_paths,) worst drawdown per path
    prob_ruin: float                # fraction of paths whose max drawdown <= threshold
    percentiles: dict               # {5: Series, ...}: exact, at the grid bars
    initial_capital: float
    # Fraction of paths whose lowest equity <= capital * (1 + threshold) (C-06)
    prob_capital_ruin: float = float("nan")
    # Bar positions (into the equity curve) of `paths` and `percentiles`:
    # every bar when the curve has <= max_grid bars (F-03).
    grid: np.ndarray | None = None

    def summary(self) -> str:
        """Formatted text summary of simulation statistics."""
        fr = self.final_returns
        dd = self.max_drawdowns
        lines = [
            "--- Monte Carlo Simulation ---",
            f"  {'Paths':<24s}{len(fr):>10d}",
            f"  {'Median Final Return':<24s}{np.median(fr):>+10.2%}",
            f"  {'Mean Final Return':<24s}{np.mean(fr):>+10.2%}",
            f"  {'5th Pctl Return':<24s}{np.percentile(fr, 5):>+10.2%}",
            f"  {'95th Pctl Return':<24s}{np.percentile(fr, 95):>+10.2%}",
            f"  {'Worst Final Return':<24s}{np.min(fr):>+10.2%}",
            f"  {'Best Final Return':<24s}{np.max(fr):>+10.2%}",
            f"  {'Median Max Drawdown':<24s}{np.median(dd):>+10.2%}",
            f"  {'Worst Max Drawdown':<24s}{np.min(dd):>+10.2%}",
            f"  {'Prob of Ruin (DD)':<24s}{self.prob_ruin:>10.2%}",
            f"  {'Prob of Capital Ruin':<24s}{self.prob_capital_ruin:>10.2%}",
            "-" * 38,
            "  Conditional dispersion of the realized returns: no parameter",
            "  or selection uncertainty (not the risk of a deployed strategy).",
        ]
        return "\n".join(lines)

    def plot(
        self,
        title: str = "Monte Carlo Simulation",
        figsize: tuple = (14, 8),
        save_path: str | None = None,
    ) -> plt.Figure:
        """Plot the kept sample of equity paths (faded) with percentile bands."""
        return plot_montecarlo(self, title=title, figsize=figsize, save_path=save_path)


def _bootstrap_returns(
    returns: np.ndarray,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """IID bootstrap: resample returns with replacement.

    Returns shape (n_paths, len(returns)).
    """
    n = len(returns)
    idx = rng.integers(0, n, size=(n_paths, n))
    return returns[idx]


def _block_bootstrap_returns(
    returns: np.ndarray,
    n_paths: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Block bootstrap: resample contiguous blocks to preserve autocorrelation.

    Falls back to IID bootstrap if the series is shorter than block_size.
    Returns shape (n_paths, len(returns)).
    """
    n = len(returns)
    if block_size >= n:
        return _bootstrap_returns(returns, n_paths, rng)
    # Circular blocks (C-06): every return is equally likely to be drawn
    # (a plain block bootstrap under-samples both ends of the series).
    n_blocks = int(np.ceil(n / block_size))
    starts = rng.integers(0, n, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_size)[None, None, :]) % n
    idx = idx.reshape(n_paths, n_blocks * block_size)[:, :n]
    return returns[idx]


def _equity_from_returns(returns_2d: np.ndarray, initial_capital: float) -> np.ndarray:
    """Reconstruct equity curves from returns matrix.

    Args:
        returns_2d: (n_paths, n_bars) array of per-bar returns.
        initial_capital: starting equity value.

    Returns:
        (n_paths, n_bars) array of equity values.
    """
    growth = 1.0 + returns_2d
    cum = np.cumprod(growth, axis=1)
    return initial_capital * cum


# Simulated values per chunk of paths (x 8 bytes, a few arrays live at once).
_CHUNK_ELEMENTS = 2_000_000


def _ruin_probabilities(paths: np.ndarray, max_dds: np.ndarray, capital: float,
                        threshold: float) -> tuple[float, float]:
    """(drawdown ruin, capital ruin) shares (C-06): max drawdown from peak
    <= threshold, and lowest equity <= capital * (1 + threshold)."""
    return (float((max_dds <= threshold).mean()),
            float((paths.min(axis=1) <= capital * (1 + threshold)).mean()))


def _max_drawdown_array(paths: np.ndarray) -> np.ndarray:
    """Compute max drawdown for each path (row).

    Returns array of negative decimals (e.g. -0.20).
    """
    peak = np.maximum.accumulate(paths, axis=1)
    dd = (paths - peak) / peak
    return dd.min(axis=1)


def run_montecarlo(
    equity_curve: pd.Series,
    n_paths: int = 1000,
    method: str = "block",
    block_size: int = 20,
    ruin_threshold: float = -0.50,
    seed: int | None = None,
    max_paths_kept: int = 200,
    max_grid: int = 2000,
) -> MonteCarloResult:
    """Run Monte Carlo simulation on a backtest equity curve.

    Paths resample the curve's n-1 realized returns (IID or circular block
    bootstrap) and start at its initial capital (C-06). The result is the
    dispersion conditional on those returns: it carries no parameter or
    selection uncertainty and is not the risk of the deployed strategy.

    Args:
        equity_curve: pd.Series of equity values (from Result.equity_curve).
        n_paths: number of resampled paths to generate.
        method: "bootstrap" for IID, "block" for block bootstrap.
        block_size: block length for block bootstrap (ignored if method="bootstrap").
        ruin_threshold: drawdown level considered "ruin" (e.g. -0.50 = 50% loss).
        seed: random seed for reproducibility.
        max_paths_kept: paths kept in ``result.paths`` for plotting (F-03).
        max_grid: bars kept for ``paths`` / ``percentiles``; every bar when
            the curve is no longer than this, else an even grid incl. the
            first and last bar.

    Memory is bounded (F-03): paths are simulated in chunks; per-path
    statistics (final return, max drawdown, ruin) use every path and bar.

    Returns:
        MonteCarloResult with statistics, a path sample, and percentile bands.
    """
    if not -1.0 <= ruin_threshold < 0.0:
        raise ValueError(
            f"ruin_threshold must be a drawdown level in [-1, 0) (e.g. -0.50), "
            f"got {ruin_threshold}"
        )
    rng = np.random.default_rng(seed)
    initial_capital = float(equity_curve.iloc[0])

    # The n-1 realized returns (C-06: no artificial first 0 in the pool).
    eq = equity_curve.to_numpy(dtype=np.float64)
    if len(eq) < 2:
        raise ValueError("Monte Carlo needs an equity curve of at least 2 bars")
    if (eq < 0).any() or eq[0] <= 0:
        raise ValueError("Monte Carlo needs a non-negative equity curve with positive capital")
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = eq[1:] / eq[:-1] - 1.0
    returns[(eq[:-1] == 0) & (eq[1:] == 0)] = 0.0   # wiped out and staying at 0
    if not np.isfinite(returns).all():
        raise ValueError("Monte Carlo: equity recovers from 0 (infinite return)")

    if method not in ("bootstrap", "block"):
        raise ValueError(f"method must be 'bootstrap' or 'block', got '{method}'")
    if max_grid < 2:
        raise ValueError(f"max_grid must be >= 2 (first and last bar), got {max_grid}")
    if max_paths_kept < 0:
        raise ValueError(f"max_paths_kept must be >= 0, got {max_paths_kept}")

    # F-03: stream over chunks of paths. Drawing the resampling indices chunk
    # by chunk consumes the generator exactly like one (n_paths, n) draw, so
    # a seed gives the same paths and statistics as before; only the grid
    # columns and the first max_paths_kept paths are kept.
    n_bars = len(eq)
    grid = (np.arange(n_bars) if n_bars <= max_grid else
            np.unique(np.linspace(0, n_bars - 1, max_grid).round().astype(np.int64)))
    n_keep = min(n_paths, max_paths_kept)
    chunk = max(1, _CHUNK_ELEMENTS // n_bars)
    final_returns = np.empty(n_paths)
    max_dds = np.empty(n_paths)
    min_equity = np.empty(n_paths)
    at_grid = np.empty((n_paths, len(grid)))
    kept = np.empty((n_keep, len(grid)))
    for lo in range(0, n_paths, chunk):
        m = min(chunk, n_paths - lo)
        if method == "bootstrap":
            resampled = _bootstrap_returns(returns, m, rng)
        else:
            resampled = _block_bootstrap_returns(returns, m, block_size, rng)
        # Every path starts at the capital (C-06)
        paths = np.hstack([np.full((m, 1), initial_capital),
                           _equity_from_returns(resampled, initial_capital)])
        del resampled
        final_returns[lo:lo + m] = paths[:, -1] / initial_capital - 1.0
        max_dds[lo:lo + m] = _max_drawdown_array(paths)
        min_equity[lo:lo + m] = paths.min(axis=1)
        at_grid[lo:lo + m] = paths[:, grid]
        if lo < n_keep:
            kept[lo:min(lo + m, n_keep)] = paths[:n_keep - lo, grid]
        del paths

    prob_ruin = float((max_dds <= ruin_threshold).mean())
    prob_capital_ruin = float((min_equity <= initial_capital * (1 + ruin_threshold)).mean())

    # Percentile bands across all paths, exact at the grid bars
    index = equity_curve.index[grid]
    pcts = (5, 25, 50, 75, 95)
    bands = np.empty((len(pcts), len(grid)))
    step = max(1, _CHUNK_ELEMENTS // max(n_paths, 1))     # columns per block
    for c in range(0, len(grid), step):                     # avoids copying all of at_grid
        bands[:, c:c + step] = np.percentile(at_grid[:, c:c + step], pcts, axis=0)
    percentiles = {p: pd.Series(bands[k], index=index) for k, p in enumerate(pcts)}

    return MonteCarloResult(
        paths=kept,
        final_returns=final_returns,
        max_drawdowns=max_dds,
        prob_ruin=prob_ruin,
        percentiles=percentiles,
        initial_capital=initial_capital,
        prob_capital_ruin=prob_capital_ruin,
        grid=grid,
    )


def plot_montecarlo(
    mc: MonteCarloResult,
    title: str = "Monte Carlo Simulation",
    figsize: tuple = (14, 8),
    save_path: str | None = None,
) -> plt.Figure:
    """Plot Monte Carlo equity paths with percentile bands.

    Three panels:
      1. All equity paths (faded) + percentile bands (5%, 50%, 95%)
      2. Histogram of final returns
      3. Histogram of max drawdowns
    """
    fig, (ax_paths, ax_ret, ax_dd) = plt.subplots(
        3, 1, figsize=figsize,
        gridspec_kw={"height_ratios": [3, 1, 1]},
    )
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # F-03: paths and bands live on mc.grid (bar positions).
    x = mc.grid if mc.grid is not None else np.arange(mc.paths.shape[1])

    # --- Panel 1: equity paths + percentile bands ---
    # Plot the kept sample of paths, faded
    for i in range(mc.paths.shape[0]):
        ax_paths.plot(x, mc.paths[i], color="#1f77b4", alpha=0.03, linewidth=0.5)

    # Percentile bands
    p5 = mc.percentiles[5].values
    p50 = mc.percentiles[50].values
    p95 = mc.percentiles[95].values

    ax_paths.fill_between(x, p5, p95, color="#1f77b4", alpha=0.15, label="5th–95th pctl")
    ax_paths.plot(x, p50, color="#ff7f0e", linewidth=1.8, label="Median")
    ax_paths.plot(x, p5, color="#1f77b4", linewidth=1.0, linestyle="--", label="5th pctl")
    ax_paths.plot(x, p95, color="#1f77b4", linewidth=1.0, linestyle="--", label="95th pctl")

    ax_paths.axhline(mc.initial_capital, color="#aaaaaa", linewidth=0.8, linestyle=":")
    ax_paths.set_ylabel("Equity")
    ax_paths.legend(loc="upper left", framealpha=0.9, fontsize=9)
    ax_paths.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda val, _: f"${val:,.0f}"
    ))
    ax_paths.grid(True, alpha=0.3)

    # --- Panel 2: final return distribution ---
    ax_ret.hist(mc.final_returns, bins=60, color="#2ca02c", alpha=0.7, edgecolor="white",
                linewidth=0.3)
    ax_ret.axvline(0, color="#aaaaaa", linewidth=0.8, linestyle=":")
    median_ret = np.median(mc.final_returns)
    ax_ret.axvline(median_ret, color="#ff7f0e", linewidth=1.5, linestyle="--",
                   label=f"Median: {median_ret:+.1%}")
    ax_ret.set_xlabel("Final Return")
    ax_ret.set_ylabel("Count")
    ax_ret.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax_ret.legend(loc="upper right", fontsize=9)
    ax_ret.grid(True, alpha=0.3)

    # --- Panel 3: max drawdown distribution ---
    ax_dd.hist(mc.max_drawdowns, bins=60, color="#d62728", alpha=0.7, edgecolor="white",
               linewidth=0.3)
    median_dd = np.median(mc.max_drawdowns)
    ax_dd.axvline(median_dd, color="#ff7f0e", linewidth=1.5, linestyle="--",
                  label=f"Median: {median_dd:+.1%}")
    ax_dd.set_xlabel("Max Drawdown")
    ax_dd.set_ylabel("Count")
    ax_dd.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax_dd.legend(loc="upper left", fontsize=9)
    ax_dd.grid(True, alpha=0.3)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
