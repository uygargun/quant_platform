"""
Walk-forward optimisation — rolling out-of-sample validation.

Splits the dataset into rolling (train, test) windows, optimises strategy
parameters on each train window, then runs the next test window with those
parameters.  All test segments are stitched into a single out-of-sample
equity curve so performance is measured on data the optimiser never saw.

Usage:
    wfo = WalkForwardOptimizer(
        strategy_cls=SMACross,
        param_grid={"fast": [5, 10, 15], "slow": [20, 30, 40]},
        df=df,
        cfg=BacktestConfig(),
        train_bars=252,
        test_bars=63,
    )
    result = wfo.run(target="sharpe")
    print(result.summary())
"""
from __future__ import annotations

import dataclasses
import logging
import signal
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import BacktestConfig
from engine import metrics as m
from engine.backtest import Backtester, Result
from engine.optimizer import _CONFIG_PARAMS, GridOptimizer
from strategy.base import BaseStrategy

log = logging.getLogger(__name__)


@dataclass
class WalkForwardWindow:
    """Record for one train/test fold."""
    fold: int
    train_start: object
    train_end: object
    test_start: object
    test_end: object
    best_params: dict
    best_train_metric: float
    test_metrics: dict
    # Per-period Sharpes (annualized / sqrt(P of the train slice)) of every
    # grid trial this fold's optimiser evaluated; pooled for the DSR (A-02).
    train_trial_sharpes_pp: list = field(default_factory=list)


@dataclass
class WalkForwardResult:
    """Aggregate result from all walk-forward folds."""
    equity_curve: pd.Series          # stitched OOS equity
    trades: pd.DataFrame             # combined OOS trades
    metrics: dict                    # metrics on OOS equity
    windows: list[WalkForwardWindow] # per-fold detail
    segment_results: list[Result]    # per-fold Result objects
    _regimes: pd.Series | None = field(default=None, repr=False)
    _df_for_regimes: pd.DataFrame | None = field(default=None, repr=False)
    _target: str = field(default="sharpe", repr=False)
    _maximize: bool = field(default=True, repr=False)
    _periods_per_year: int = field(default=0, repr=False)  # cfg override (0 = inferred)

    @property
    def is_oos_ratio(self) -> float:
        """Median IS→OOS degradation ratio across folds.

        > 0.8 → robust. < 0.5 → likely overfit.
        """
        from engine.validation import is_oos_degradation
        diag = is_oos_degradation(self.windows, target=self._target, maximize=self._maximize)
        return diag["median_ratio"]

    @property
    def param_stability_cv(self) -> dict:
        """Coefficient of variation for each numeric parameter across folds.

        CV > 0.5 → parameter is unstable, optimisation may be fitting noise.
        Categorical / bool / None-valued parameters have no CV and are not
        included; summary() reports their mode share instead.
        """
        from engine.validation import param_stability
        ps = param_stability(self.windows)
        # Numeric params only; categorical ones have no CV (see summary()).
        return {k: v["cv"] for k, v in ps.items() if v["kind"] == "numeric"}

    @property
    def regime_breakdown(self) -> dict:
        """Per-regime metrics on the stitched OOS equity curve.

        Regime classification is deferred until first access (expensive).
        """
        from engine.regime import classify_regimes, per_regime_metrics
        if self._regimes is None and self._df_for_regimes is not None:
            full_regimes = classify_regimes(self._df_for_regimes)
            self._regimes = full_regimes.reindex(self.equity_curve.index)
        if self._regimes is None:
            return {}
        return per_regime_metrics(self.equity_curve, self._regimes,
                                  periods=self._periods_per_year)

    def summary(self) -> str:
        from engine.validation import is_oos_degradation, param_stability

        lines = ["--- Walk-Forward Results (OOS) ---"]
        lines.extend(m.format_metric_lines(self.metrics))
        lines.append(f"  {'Folds':<20s}{len(self.windows):>10d}")
        lines.append("-" * 38)

        # --- IS vs OOS degradation ---
        diag = is_oos_degradation(self.windows, target=self._target, maximize=self._maximize)
        if diag["ratios"]:
            ratio = diag["median_ratio"]
            flag = ""
            if ratio < 0.5:
                flag = "  << LIKELY OVERFIT"
            elif ratio < 0.8:
                flag = "  < CAUTION"
            lines.append("\n  IS→OOS Degradation")
            lines.append(f"    Median ratio:  {ratio:>8.2f}{flag}")
            for i, r in enumerate(diag["ratios"]):
                lines.append(f"    Fold {i}:        {r:>8.2f}")

        # --- Parameter stability ---
        ps = param_stability(self.windows)
        if ps:
            lines.append("\n  Parameter Stability (CV; mode share if categorical)")
            for pname, pinfo in ps.items():
                if pinfo["kind"] == "categorical":
                    lines.append(f"    {pname:<12s} mode={pinfo['mode']}  "
                                 f"({pinfo['mode_share']:.0%} of folds, "
                                 f"{pinfo['n_distinct']} distinct)")
                    continue
                cv = pinfo["cv"]
                flag = "  << UNSTABLE" if cv > 0.5 else ""
                lines.append(f"    {pname:<12s} CV={cv:.2f}  "
                             f"mean={pinfo['mean']:.1f}  "
                             f"std={pinfo['std']:.1f}{flag}")

        # --- Fold detail ---
        lines.append("\n  Fold  Train              Test               Best Params")
        lines.append("  " + "-" * 72)
        for w in self.windows:
            ts = (
                str(w.train_start.date())
                if hasattr(w.train_start, "date")
                else str(w.train_start)
            )
            te = (
                str(w.train_end.date())
                if hasattr(w.train_end, "date")
                else str(w.train_end)
            )
            xs = (
                str(w.test_start.date())
                if hasattr(w.test_start, "date")
                else str(w.test_start)
            )
            xe = (
                str(w.test_end.date())
                if hasattr(w.test_end, "date")
                else str(w.test_end)
            )
            params_str = ", ".join(f"{k}={v}" for k, v in w.best_params.items())
            lines.append(f"  {w.fold:>4d}  {ts}→{te}  {xs}→{xe}  {params_str}")

        # --- Regime breakdown ---
        rb = self.regime_breakdown
        if rb:
            lines.append("\n  Regime Breakdown (OOS):")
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


class WalkForwardOptimizer:
    """Rolling walk-forward optimisation.

    Args:
        strategy_cls: Strategy class to optimise.
        param_grid:   {param_name: [values]} for grid search.
        df:           Full OHLCV DataFrame.
        cfg:          BacktestConfig (costs, risk, etc.).
        train_bars:   Number of bars in each training window.
        test_bars:    Number of bars in each test window.
        step_bars:    Bars to advance between folds (defaults to test_bars,
                      i.e. adjacent test windows). Must be >= test_bars:
                      overlapping test windows are rejected (A-25). A larger
                      step leaves gaps between test windows.
        n_jobs:       Parallel workers for GridOptimizer (per fold).
    """

    def __init__(
        self,
        strategy_cls: type[BaseStrategy],
        param_grid: dict,
        df: pd.DataFrame,
        cfg: BacktestConfig | None = None,
        train_bars: int = 252,
        test_bars: int = 63,
        step_bars: int | None = None,
        embargo_bars: int = 0,
        min_folds: int = 1,
        n_jobs: int = 1,
    ):
        from engine.optimizer import _check_grid
        self.strategy_cls = strategy_cls
        self.param_grid = _check_grid(param_grid)   # fail before the first fold
        self.df = df
        self.cfg = cfg or BacktestConfig()
        self.train_bars = train_bars
        self.test_bars = test_bars
        self.step_bars = step_bars or test_bars
        if self.step_bars < test_bars:
            raise ValueError(
                f"step_bars={self.step_bars} < test_bars={test_bars}: test windows would "
                "overlap; overlapping walk-forward periods are not supported (A-25)"
            )
        self.embargo_bars = max(embargo_bars, 0)
        self.min_folds = max(min_folds, 1)
        self.n_jobs = n_jobs

    def build_windows(self) -> list[dict]:
        """Compute all (train_slice, test_slice) index ranges.

        Returns list of dicts with train_start, train_end, test_start,
        test_end as integer indices into self.df.
        """
        n = len(self.df)
        windows = []
        fold = 0
        start = 0

        while True:
            train_end = start + self.train_bars
            test_start = train_end + self.embargo_bars
            test_end = test_start + self.test_bars

            if train_end > n:
                break
            if test_end > n:
                test_end = n
            if test_start >= test_end:
                break

            windows.append({
                "fold": fold,
                "train_start": start,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
            })
            fold += 1
            start += self.step_bars

        return windows

    def run(self, target: str = "sharpe", maximize: bool = True) -> WalkForwardResult:
        """Execute the walk-forward optimisation.

        1. Each fold optimises on its train slice only -> best params.
        2. The out-of-sample span is ONE backtest per run of adjacent test
           windows (B-11): positions are carried across fold boundaries and
           each fold's params (and stop/position-mode config params, via a
           per-bar schedule) take over at its first test bar.
        3. The OOS signal on bar t is the fold strategy's signal computed on
           all data up to the fold's test end, so folds do not restart
           indicator warm-up (C-01); nothing after the fold is used.
        4. One annualization factor P for the whole run (WF-P).

        A gap between test windows (step_bars > test_bars) ends a run: its
        position is closed at the last test bar before the gap, because the
        gap bars are not test bars. The final run follows cfg.close_on_end.

        Consequences of switching parameters on a carried position: under a
        fold that selects ONE_POSITION_ONLY the size set under the previous
        fold is kept until the signal goes flat or flips; a stop-loss re-entry
        block (B-01) set late in one fold can last through the next; a looser
        stop in the new fold replaces the old level, so an open that gapped
        through only the old level does not exit.

        P is inferred from the full index's timestamps when
        cfg.periods_per_year is 0. A vol-target risk manager annualizes with
        it, so for strict causality set periods_per_year explicitly.
        """
        windows_spec = self.build_windows()
        log.info(
            "Walk-forward: %d bars, train=%d, test=%d, target=%s, %d folds",
            len(self.df), self.train_bars, self.test_bars, target,
            len(windows_spec),
        )
        if not windows_spec:
            raise ValueError(
                f"Not enough data for walk-forward: {len(self.df)} bars, "
                f"need at least {self.train_bars + 1} "
                f"(train_bars={self.train_bars}, test_bars={self.test_bars})"
            )
        if len(windows_spec) < self.min_folds:
            raise ValueError(
                f"Not enough walk-forward folds: {len(windows_spec)} "
                f"< min_folds={self.min_folds}"
            )

        wf_windows: list[WalkForwardWindow] = []
        segment_results: list[Result] = []
        capital = self.cfg.initial_capital

        # Track whether a signal was received so we can abort between folds
        _interrupted = False

        def _on_signal(_signum, _frame):
            nonlocal _interrupted
            _interrupted = True

        # signal.signal() only works from the main thread; skip graceful
        # interrupt handling when called from a worker thread (e.g. Streamlit).
        import threading
        _can_signal = threading.current_thread() is threading.main_thread()

        prev_handler = None
        if _can_signal:
            prev_handler = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _on_signal)

        try:
            return self._run_folds(
                windows_spec, target, maximize, capital, wf_windows,
                segment_results, lambda: _interrupted,
            )
        finally:
            if _can_signal:
                signal.signal(signal.SIGINT, prev_handler)
            if _interrupted:
                raise KeyboardInterrupt("Walk-forward interrupted between folds")

    def _run_folds(
        self,
        windows_spec: list[dict],
        target: str,
        maximize: bool,
        capital: float,
        wf_windows: list[WalkForwardWindow],
        segment_results: list[Result],
        is_interrupted,
    ) -> WalkForwardResult:
        # WF-P: one P for training, OOS and pooling, from the full index.
        p = m.effective_periods(self.cfg.periods_per_year, self.df.index)
        run_cfg = dataclasses.replace(self.cfg, periods_per_year=p)

        folds = []  # (spec, OptimizationResult, trial Sharpes per period)
        for spec in windows_spec:
            if is_interrupted():
                log.info("Walk-forward interrupted at fold %d", spec["fold"])
                break
            log.info("Fold %d/%d: train[%d:%d] test[%d:%d]",
                     spec["fold"], len(windows_spec) - 1,
                     spec["train_start"], spec["train_end"],
                     spec["test_start"], spec["test_end"])
            train_df = self.df.iloc[spec["train_start"]:spec["train_end"]]
            opt = GridOptimizer(
                self.strategy_cls, self.param_grid, train_df,
                cfg=run_cfg, n_jobs=self.n_jobs,
            )
            opt_result = opt.run(target=target, maximize=maximize)
            trial_sharpes_pp: list = []
            if "sharpe" in opt_result.all_runs.columns:
                trial_sharpes_pp = (opt_result.all_runs["sharpe"].astype(float)
                                    / np.sqrt(p)).tolist()
            folds.append((spec, opt_result, trial_sharpes_pp))

        if not folds:
            raise ValueError("No folds completed (interrupted before first fold finished).")

        # Runs of adjacent test windows (a gap starts a new run).
        blocks: list[list] = []
        for f in folds:
            if blocks and f[0]["test_start"] == blocks[-1][-1][0]["test_end"]:
                blocks[-1].append(f)
            else:
                blocks.append([f])

        block_results: list[Result] = []
        for bi, block in enumerate(blocks):
            a, b = block[0][0]["test_start"], block[-1][0]["test_end"]
            span = self.df.iloc[a:b]
            parts, sched, scheduled = [], {k: [] for k in _CONFIG_PARAMS}, set()
            for spec, opt_result, _ in block:
                best = opt_result.best_params
                strat = self.strategy_cls(
                    {k: v for k, v in best.items() if k not in _CONFIG_PARAMS})
                # C-01: warm signals from all data up to the fold's test end.
                sig = strat(self.df.iloc[:spec["test_end"]])["signal"]
                parts.append(sig.iloc[spec["test_start"]:spec["test_end"]])
                for k in _CONFIG_PARAMS:
                    if k in best:
                        scheduled.add(k)
                    sched[k] += [best.get(k, getattr(run_cfg, k))] * (spec["test_end"]
                                                                      - spec["test_start"])
            signals = pd.DataFrame({"signal": pd.concat(parts)}, index=span.index)
            block_cfg = dataclasses.replace(
                run_cfg, initial_capital=capital,
                close_on_end=self.cfg.close_on_end if bi == len(blocks) - 1 else True,
            )
            schedule = {k: sched[k] for k in scheduled} or None
            result = Backtester(block_cfg).run(span, signals, param_schedule=schedule)
            if block_results and result.benchmark_equity is not None:
                # Chain the buy-and-hold benchmark across a gap instead of
                # restarting it at the strategy's rolled capital.
                prev = block_results[-1].benchmark_equity
                if prev is not None:
                    result.benchmark_equity = (result.benchmark_equity
                                               * prev.iloc[-1] / result.benchmark_equity.iloc[0])
            capital = result.equity_curve.iloc[-1]
            block_results.append(result)

            for spec, opt_result, trial_sharpes_pp in block:
                seg = self._fold_view(result, spec["test_start"] - a, spec["test_end"] - a,
                                      block_cfg.initial_capital, p)
                segment_results.append(seg)
                wf_windows.append(WalkForwardWindow(
                    fold=spec["fold"],
                    train_start=self.df.index[spec["train_start"]],
                    train_end=self.df.index[spec["train_end"] - 1],
                    test_start=seg.equity_curve.index[0],
                    test_end=seg.equity_curve.index[-1],
                    best_params=opt_result.best_params,
                    best_train_metric=opt_result.best_metric,
                    test_metrics=seg.metrics,
                    train_trial_sharpes_pp=trial_sharpes_pp,
                ))

        equity_curve = pd.concat([r.equity_curve for r in block_results])
        trades_list = [r.trades for r in block_results if len(r.trades) > 0]
        if trades_list:
            trades = pd.concat(trades_list, ignore_index=True)
        else:
            from engine.backtest import _TRADE_COLUMNS
            trades = pd.DataFrame(columns=_TRADE_COLUMNS)

        metrics = m.compute_standard_metrics(
            equity_curve, trades, self.cfg.initial_capital,
            risk_free=self.cfg.risk_free_rate,
            periods_per_year=p,
            traded_notional=sum(r.traded_notional for r in block_results),
        )

        # --- Regime detection: deferred to .regime_breakdown property ---
        # classify_regimes() is expensive; compute lazily only when accessed.
        return WalkForwardResult(
            equity_curve=equity_curve,
            trades=trades,
            metrics=metrics,
            windows=wf_windows,
            segment_results=segment_results,
            _df_for_regimes=self.df,
            _target=target,
            _maximize=maximize,
            _periods_per_year=p,
        )

    def _fold_view(self, run: Result, lo: int, hi: int, run_capital: float,
                   p: int) -> Result:
        """One fold's view of a continuous OOS run (bars lo..hi-1 of it).

        Metrics are measured on the fold's curve preceded by the equity at
        the bar before the fold (for the run's first fold, the run itself
        starts at its capital), so the first bar of a carried position counts
        in every metric, as in a stand-alone run. Trade rows belong to the fold in which
        they exit; a round trip spanning folds therefore appears in each fold
        where one of its fill rows exits. Traded notional is not split per
        fold (NaN); the run-level metrics carry turnover.
        """
        eq = run.equity_curve.iloc[lo:hi]
        measured = run.equity_curve.iloc[lo - 1:hi] if lo > 0 else eq
        start = measured.iloc[0] if lo > 0 else run_capital
        tr = run.trades
        if len(tr):
            exits = pd.to_datetime(tr["exit_time"])
            tr = tr[(exits >= eq.index[0]) & (exits <= eq.index[-1])].reset_index(drop=True)
        metrics = m.compute_standard_metrics(measured, tr, start,
                                             risk_free=self.cfg.risk_free_rate,
                                             periods_per_year=p)
        bench = run.benchmark_equity.iloc[lo:hi] if run.benchmark_equity is not None else None
        return Result(equity_curve=eq, trades=tr, metrics=metrics, benchmark_equity=bench,
                      periods_per_year=p, traded_notional=float("nan"))
