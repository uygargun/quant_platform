"""
Layer 2 — Research Pipeline.

Runs N trials of: generate combo → BayesianOptimizer → validate → score.
Then selects the top-K approved, decorrelated strategies.

Supports optional holdout split (train/test) so optimisation never
touches the evaluation data.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from config import BacktestConfig
from engine.approval import StrategyValidator
from engine.backtest import Backtester
from engine.bayesian_optimizer import BayesianOptimizer
from engine.metrics import effective_periods, kurtosis, skewness
from engine.optimizer import _CONFIG_PARAMS
from engine.regime import per_regime_metrics, robustness_score
from engine.validation import deflated_sharpe
from engine.walkforward import WalkForwardOptimizer
from models.institutional import TrialAccounting, ValidationConfig
from research.generator import StrategyGenerator

logger = logging.getLogger(__name__)


# ================================================================== #
#  Failure tracking                                                    #
# ================================================================== #

@dataclass
class TrialFailure:
    """Record of a single failed trial — kept for diagnostics."""

    trial_id: int
    error_type: str      # e.g. "ValueError"
    message: str
    traceback: str       # full formatted traceback

    def to_dict(self) -> dict:
        return {
            "trial_id": self.trial_id,
            "error_type": self.error_type,
            "message": self.message,
            "traceback": self.traceback,
        }


class PipelineAbortError(RuntimeError):
    """Raised when the trial failure rate exceeds the configured threshold.

    Carries the partial result so callers can salvage successful trials.
    """

    def __init__(
        self,
        message: str,
        partial_result: ResearchResult,
    ):
        super().__init__(message)
        self.partial_result = partial_result


# ================================================================== #
#  Per-trial result                                                    #
# ================================================================== #

@dataclass
class TrialResult:
    """Outcome of a single research trial."""

    trial_id: int
    indicator_names: list[str]
    best_params: dict
    sharpe: float                 # of the selection evidence (in-sample or WF OOS)
    deflated_sharpe: float | None  # this candidate's own search; None = uncomputable (N-01)
    robustness: float | None      # None = no component tested (A-20)
    approval: object              # ApprovalDecision
    equity_curve: pd.Series
    metrics: dict
    trial_accounting: TrialAccounting = field(default_factory=TrialAccounting)
    is_holdout: bool = False      # True when the evidence above is out-of-sample (WF)
    validation_report: dict | None = None
    # C-02: DSR deflated over every trial of the whole pipeline; approval,
    # robustness and ranking use it. None = uncomputable.
    pipeline_deflated_sharpe: float | None = None
    # C-02: locked final holdout, evaluated once and only for selected
    # strategies; reported, never used for selection or approval.
    holdout_metrics: dict | None = None

    @property
    def decision(self) -> str:
        return self.approval.decision

    def to_dict(self) -> dict:
        return {
            "trial_id": self.trial_id,
            "indicators": self.indicator_names,
            "best_params": _serializable(self.best_params),
            "sharpe": float(self.sharpe),
            "deflated_sharpe": _opt_float(self.deflated_sharpe),
            "pipeline_deflated_sharpe": _opt_float(self.pipeline_deflated_sharpe),
            "robustness": _opt_float(self.robustness),
            "decision": self.decision,
            "confidence": float(self.approval.confidence),
            "reasons": self.approval.reasons,
            "is_holdout": self.is_holdout,
            "trial_accounting": self.trial_accounting.to_dict(),
            "validation_report": self.validation_report,
            "metrics": _serializable(self.metrics),
            "holdout_metrics": _serializable(self.holdout_metrics),
        }


# ================================================================== #
#  Aggregated result                                                   #
# ================================================================== #

@dataclass
class ResearchResult:
    """Full output of the research pipeline."""

    all_trials: list[TrialResult]
    approved: list[TrialResult]
    selected: list[TrialResult]
    failures: list[TrialFailure] = field(default_factory=list)
    n_requested: int = 0
    trial_accounting: TrialAccounting = field(default_factory=TrialAccounting)
    validation_report: dict | None = None

    def summary(self) -> str:
        n_attempted = len(self.all_trials) + len(self.failures)
        lines = [
            f"Research complete: {len(self.all_trials)} trials",
            f"  Approved : {len(self.approved)}",
            f"  Selected : {len(self.selected)}",
        ]
        if self.failures:
            lines.append(
                f"  Failed   : {len(self.failures)}/{n_attempted} "
                f"({len(self.failures) / n_attempted * 100:.0f}%)"
            )
        if self.selected:
            lines.append("")
            lines.append("Selected strategies:")
            for t in self.selected:
                lines.append(
                    f"  #{t.trial_id:>3d}  "
                    f"sharpe={t.sharpe:+.3f}  "
                    f"DSR={_fmt(t.pipeline_deflated_sharpe, '.3f')}  "
                    f"robustness={_fmt(t.robustness, '.1f')}  "
                    f"[{', '.join(t.indicator_names)}]"
                )
                lines.append(f"          params={t.best_params}")
                if t.holdout_metrics is not None:
                    lines.append(f"          holdout sharpe="
                                 f"{t.holdout_metrics.get('sharpe', float('nan')):+.3f}")
        elif self.all_trials:
            # No approved strategies — show best 3 by Sharpe anyway
            lines.append("")
            lines.append("No strategies approved. Best 3 by Sharpe:")
            ranked = sorted(self.all_trials, key=lambda t: t.sharpe, reverse=True)
            for t in ranked[:3]:
                lines.append(
                    f"  #{t.trial_id:>3d}  "
                    f"sharpe={t.sharpe:+.3f}  "
                    f"DSR={_fmt(t.pipeline_deflated_sharpe, '.3f')}  "
                    f"robustness={_fmt(t.robustness, '.1f')}  "
                    f"[{', '.join(t.indicator_names)}]"
                )
                lines.append(f"          params={t.best_params}")
        return "\n".join(lines)

    def failure_summary(self) -> str:
        """Breakdown of failure types for diagnostics."""
        if not self.failures:
            return "No failures."
        counts: dict[str, int] = {}
        for f in self.failures:
            counts[f.error_type] = counts.get(f.error_type, 0) + 1
        lines = [f"Failure breakdown ({len(self.failures)} total):"]
        for etype, count in sorted(counts.items(),
                                   key=lambda x: -x[1]):
            lines.append(f"  {etype}: {count}")
        return "\n".join(lines)

    def to_json(self, path: str | None = None) -> str:
        """Serialise results to JSON. Optionally write to *path*."""
        n_attempted = len(self.all_trials) + len(self.failures)
        payload = {
            "summary": {
                "total_trials": len(self.all_trials),
                "approved": len(self.approved),
                "selected": len(self.selected),
                "failed": len(self.failures),
                "attempted": n_attempted,
            },
            "selected": [t.to_dict() for t in self.selected],
            "approved": [t.to_dict() for t in self.approved],
            "all_trials": [t.to_dict() for t in self.all_trials],
            "failures": [f.to_dict() for f in self.failures],
            "trial_accounting": self.trial_accounting.to_dict(),
            "validation_report": self.validation_report,
        }
        text = json.dumps(payload, indent=2)
        if path:
            with open(path, "w") as f:
                f.write(text)
        return text


# ================================================================== #
#  Pipeline                                                            #
# ================================================================== #

# Minimum number of trials before the failure-rate check kicks in.
# Avoids aborting on a single unlucky trial at the start.
_MIN_TRIALS_BEFORE_ABORT_CHECK = 3


@dataclass
class _TrialWork:
    """One candidate's search output, before pipeline-level deflation."""

    trial_id: int
    indicator_names: list[str]
    strategy_cls: type
    best_params: dict
    eval_result: Any              # Result (in-sample) or WalkForwardResult
    accounting: TrialAccounting
    dsr: float                    # candidate-level DSR
    trial_sharpes: np.ndarray     # annualized Sharpes of the trials searched
    validation_report: dict | None = None


def _dsr_of(result, observed: float, n_trials: int, sharpe_std: float, p: int) -> float:
    """DSR of ``observed`` (the Sharpe of ``result``'s equity) against
    ``n_trials`` trials with Sharpe dispersion ``sharpe_std`` (annualized)."""
    eq = result.equity_curve
    rets = eq.pct_change().fillna(0.0)
    p_eval = (getattr(result, "_periods_per_year", 0) or getattr(result, "periods_per_year", 0)
              or effective_periods(p, eq.index))
    return deflated_sharpe(
        observed_sharpe=observed,
        n_bars=len(eq),
        n_trials=n_trials,
        skew=skewness(rets),
        kurt=kurtosis(rets),
        sharpe_std=sharpe_std,
        periods_per_year=p_eval,
    )


def _opt_float(x) -> float | None:
    return None if x is None else float(x)


def _fmt(x, spec: str) -> str:
    return "n/a" if x is None else format(x, spec)


def walkforward_dsr(wf_result, n_trials: int, cfg_periods_per_year: int) -> float:
    """DSR of a walk-forward's stitched OOS Sharpe (A-02).

    Trial dispersion (user decision 2026-12-19): the pooled per-period Sharpes
    of every grid trial the folds evaluated (``train_trial_sharpes_pp``),
    rescaled to the evaluation P. Skew/kurtosis are those of the OOS returns.
    NaN when fewer than 2 finite trial Sharpes exist and n_trials > 1.
    """
    eq = wf_result.equity_curve
    oos_rets = eq.pct_change().fillna(0.0)
    # WF-P: the walk-forward's own P (one per run), not one re-inferred from
    # the stitched OOS index.
    p_eval = (wf_result._periods_per_year if wf_result._periods_per_year > 0
              else effective_periods(cfg_periods_per_year, eq.index))
    pooled = np.concatenate(
        [np.asarray(w.train_trial_sharpes_pp, float) for w in wf_result.windows]
    ) if wf_result.windows else np.array([])
    pooled = pooled[np.isfinite(pooled)]
    trial_std = (float(np.std(pooled, ddof=1)) * math.sqrt(p_eval)
                 if len(pooled) > 1 else float("nan"))
    return deflated_sharpe(
        observed_sharpe=float(wf_result.metrics.get("sharpe", 0.0)),
        n_bars=len(eq),
        n_trials=n_trials,
        skew=skewness(oos_rets),
        kurt=kurtosis(oos_rets),
        sharpe_std=trial_std,
        periods_per_year=p_eval,
    )


class ResearchPipeline:
    """Automated strategy research: generate -> optimise -> validate -> select.

    Usage:
        pipeline = ResearchPipeline(df, seed=42)
        result = pipeline.run(n_trials=100, top_k=5)
        print(result.summary())
        result.to_json("research_log.json")

    Args:
        max_failure_rate: Abort the run if the fraction of failed trials
            exceeds this threshold (checked after a burn-in period).
            Set to 1.0 to disable aborting. Default: 0.5.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        generator: StrategyGenerator | None = None,
        cfg: BacktestConfig | None = None,
        holdout: float = 0.0,
        rank_weights: tuple[float, float] = (0.6, 0.4),
        return_corr_threshold: float = 0.8,
        seed: int | None = None,
        max_failure_rate: float = 0.5,
        validation_config: ValidationConfig | dict | None = None,
        dataset_lineage_present: bool = False,
        research_mode: bool = False,
        manual_reruns: int = 0,
    ):
        self.df = df
        # WF-P: one annualization factor for the whole pipeline, from the
        # full index (optimiser, walk-forward and holdout all use it).
        base = cfg or BacktestConfig()
        self.cfg = dataclasses.replace(
            base, periods_per_year=effective_periods(base.periods_per_year, df.index))
        self.rank_weights = rank_weights
        self.return_corr_threshold = return_corr_threshold
        self.generator = generator or StrategyGenerator(seed=seed)
        self.max_failure_rate = max_failure_rate
        self.validation_config = ValidationConfig.from_dict(validation_config)
        vc = self.validation_config
        if vc.step_bars is not None and vc.step_bars < vc.test_bars:
            # A-25: fail up front instead of failing every trial.
            raise ValueError(
                f"validation_config.step_bars={vc.step_bars} < test_bars={vc.test_bars}: "
                "overlapping walk-forward periods are not supported"
            )
        self.seed = seed
        self.dataset_lineage_present = dataset_lineage_present
        self.research_mode = research_mode
        self.manual_reruns = manual_reruns

        # C-02: one locked final holdout, given by ``holdout`` or by
        # ``validation_config.locked_final_holdout``.
        for name, frac in (("holdout", holdout),
                           ("validation_config.locked_final_holdout", vc.locked_final_holdout)):
            if not 0 <= frac < 1:
                raise ValueError(f"{name}={frac} must be in [0, 1)")
        if vc.locked_final_holdout > 0:
            if holdout > 0 and holdout != vc.locked_final_holdout:
                raise ValueError(
                    f"holdout={holdout} and validation_config.locked_final_holdout="
                    f"{vc.locked_final_holdout} disagree")
            holdout = vc.locked_final_holdout
        self.holdout = holdout

        # Train / test split
        if 0 < holdout < 1:
            split = int(len(df) * (1 - holdout))
            self._train = df.iloc[:split]
            self._test = df.iloc[split:]
        else:
            self._train = df
            self._test = None

    # ------------------------------------------------------------------ #
    #  public API                                                         #
    # ------------------------------------------------------------------ #

    def run(
        self,
        n_trials: int = 100,
        top_k: int = 5,
        progress: bool = False,
    ) -> ResearchResult:
        """Generate and optimise ``n_trials`` candidates, then (C-02):

        1. deflate each candidate's Sharpe over every trial of the pipeline
           (``pipeline_deflated_sharpe``);
        2. score robustness, approve and rank on that train / walk-forward
           evidence only;
        3. evaluate the locked final holdout once, for the selected
           strategies only (reported in ``holdout_metrics``).
        """
        works: list[_TrialWork] = []
        failures: list[TrialFailure] = []
        aggregate_accounting = TrialAccounting(manual_reruns=self.manual_reruns)

        for i in range(n_trials):
            work, failure = self._run_trial(i)

            if work is not None:
                works.append(work)
                aggregate_accounting.add(work.accounting)
            elif failure is not None:
                failures.append(failure)
                # A failed candidate was still tried (C-08 raw attempted rule).
                aggregate_accounting.add(TrialAccounting(indicator_combinations_attempted=1))

            if progress:
                n_fail = len(failures)
                pct = (i + 1) / n_trials * 100
                fail_str = f"  failed={n_fail}" if n_fail else ""
                print(
                    f"\r  [{pct:5.1f}%] trial {i+1}/{n_trials}  "
                    f"ok={len(works)}{fail_str}",
                    end="", flush=True,
                )

            # Failure-rate abort check
            n_attempted = i + 1
            if (n_attempted >= _MIN_TRIALS_BEFORE_ABORT_CHECK
                    and len(failures) > 0):
                rate = len(failures) / n_attempted
                if rate > self.max_failure_rate:
                    if progress:
                        print()
                    # The locked holdout is not touched by an aborted run.
                    partial = self._assemble(works, failures, n_trials, top_k,
                                             aggregate_accounting, use_holdout=False)
                    raise PipelineAbortError(
                        f"Pipeline aborted: failure rate "
                        f"{rate:.0%} ({len(failures)}/{n_attempted}) "
                        f"exceeds threshold {self.max_failure_rate:.0%}",
                        partial_result=partial,
                    )

        if progress:
            print()  # newline after progress bar

        if failures:
            logger.warning(
                "Research completed with %d/%d trial failures (%.0f%%)",
                len(failures), n_trials,
                len(failures) / n_trials * 100,
            )
        return self._assemble(works, failures, n_trials, top_k, aggregate_accounting)

    def _assemble(self, works, failures, n_trials, top_k, aggregate,
                  use_holdout: bool = True) -> ResearchResult:
        """Pipeline-level deflation, approval, selection, then the locked
        holdout for the selected strategies (C-02)."""
        pooled = (np.concatenate([w.trial_sharpes for w in works])
                  if works else np.array([]))
        pooled = pooled[np.isfinite(pooled)]
        pooled_std = float(np.std(pooled, ddof=1)) if len(pooled) > 1 else float("nan")
        n_total = aggregate.total_effective_trials

        all_trials = [self._finalize(w, n_total, pooled_std) for w in works]
        approved = [t for t in all_trials if t.decision == "APPROVED"]
        selected = self._select(approved, top_k)
        by_id = {w.trial_id: w for w in works}
        if use_holdout:
            for t in selected:
                t.holdout_metrics = self._evaluate_holdout(by_id[t.trial_id])

        return ResearchResult(
            all_trials=all_trials,
            approved=approved,
            selected=selected,
            failures=failures,
            n_requested=n_trials,
            trial_accounting=aggregate,
            validation_report={
                "method": (
                    self.validation_config.method
                    if self.research_mode else "legacy_in_sample"
                ),
                "research_mode": self.research_mode,
                "selection_deflation": {
                    "n_trials": n_total,
                    "trial_sharpe_std": None if math.isnan(pooled_std) else pooled_std,
                },
                "locked_holdout_fraction": self.holdout,
                "holdout_evaluated_for": [t.trial_id for t in selected
                                          if t.holdout_metrics is not None],
            },
        )

    # ------------------------------------------------------------------ #
    #  single trial                                                       #
    # ------------------------------------------------------------------ #

    def _run_trial(
        self, trial_id: int,
    ) -> tuple[_TrialWork | None, TrialFailure | None]:
        """Search one candidate on the training data (never the holdout).
        Returns (work, None) on success or (None, failure) on error. Never
        swallows KeyboardInterrupt or SystemExit."""
        try:
            candidate = self.generator.generate(self._train)
            strategy_cls = candidate.build_strategy_cls()

            # 1. Optimise on train. Trial accounting counts what is actually
            #    tested (N-04): the discrete grid's combinations for
            #    walk-forward, the Bayesian trials attempted otherwise; +1 for
            #    the indicator combination on both paths (C-08 rule).
            accounting = TrialAccounting(indicator_combinations_attempted=1)
            p = self.cfg.periods_per_year

            if self.research_mode:
                vc = self.validation_config
                accounting.parameter_combinations_tested = _grid_size(candidate.grid)
                wfo = WalkForwardOptimizer(
                    strategy_cls,
                    candidate.grid,
                    self._train,
                    cfg=self.cfg,
                    train_bars=vc.train_bars,
                    test_bars=vc.test_bars,
                    step_bars=vc.step_bars,
                    embargo_bars=vc.embargo_bars,
                    min_folds=vc.min_folds,
                )
                eval_result = wfo.run(target="sharpe")
                dsr = walkforward_dsr(eval_result, accounting.total_effective_trials, p)
                best_params = (
                    eval_result.windows[-1].best_params if eval_result.windows else {}
                )
                trial_sharpes = (np.concatenate(
                    [np.asarray(w.train_trial_sharpes_pp, float) for w in eval_result.windows])
                    * math.sqrt(eval_result._periods_per_year or p)
                    if eval_result.windows else np.array([]))
                validation_report = {
                    "method": vc.method,
                    "folds": len(eval_result.windows),
                    "embargo_bars": vc.embargo_bars,
                    "oos_ratio": eval_result.is_oos_ratio,
                }
            else:
                opt = BayesianOptimizer(
                    strategy_cls, candidate.param_grid,
                    self._train, cfg=self.cfg,
                )
                opt_result = opt.run(target="sharpe", n_trials=100, pruning=False,
                                     seed=None if self.seed is None else self.seed + trial_id)
                accounting.add(opt_result.trial_accounting)
                eval_result = opt_result.best_result     # in-sample evidence
                best_params = opt_result.best_params
                trial_sharpes = opt_result.all_runs["sharpe"].to_numpy(float)
                finite = trial_sharpes[np.isfinite(trial_sharpes)]
                dsr = _dsr_of(eval_result, float(opt_result.best_metric),
                              accounting.total_effective_trials,
                              float(np.std(finite, ddof=1)) if len(finite) > 1
                              else float("nan"), p)
                validation_report = {"method": "in_sample"}

            return _TrialWork(
                trial_id=trial_id,
                indicator_names=candidate.indicator_names,
                strategy_cls=strategy_cls,
                best_params=best_params,
                eval_result=eval_result,
                accounting=accounting,
                dsr=dsr,
                trial_sharpes=np.asarray(trial_sharpes, float),
                validation_report=validation_report,
            ), None
        except Exception as e:
            tb = traceback.format_exc()
            logger.warning(
                "Trial %d failed (%s): %s",
                trial_id, type(e).__name__, e,
                exc_info=True,
            )
            failure = TrialFailure(
                trial_id=trial_id,
                error_type=type(e).__name__,
                message=str(e),
                traceback=tb,
            )
            return None, failure

    def _finalize(self, w: _TrialWork, n_total: int, pooled_std: float) -> TrialResult:
        """Robustness and approval of one candidate with the pipeline DSR."""
        res = w.eval_result
        p = self.cfg.periods_per_year
        sharpe = float(res.metrics.get("sharpe", 0.0))
        pdsr = _dsr_of(res, sharpe, n_total, pooled_std, p)

        is_wf = self.research_mode
        rm = (res.regime_breakdown if is_wf     # A-28: WF regimes are lazy
              else per_regime_metrics(res.equity_curve, res.regimes,
                                      periods=res.periods_per_year)
              if res.regimes is not None else None)
        oos_ratio = res.is_oos_ratio if is_wf else float("nan")
        rob = robustness_score(
            deflated_sharpe=pdsr, oos_ratio=oos_ratio, regime_metrics=rm or None,
            commission_bps=getattr(res, "effective_cost_bps", None),
        )

        validate_kwargs: dict = {}
        if not math.isnan(pdsr):
            validate_kwargs["deflated_sharpe"] = pdsr
        if self.research_mode:
            validate_kwargs.update({
                "dataset_lineage_present": self.dataset_lineage_present,
                "trial_accounting_present": True,
                "oos_validation_present": True,
            })
        if is_wf:
            evidence = StrategyValidator.from_walkforward(res, **validate_kwargs)
        else:
            evidence = StrategyValidator.from_result(res, **validate_kwargs)
        evidence.robustness_total = rob.total_score
        decision = StrategyValidator().validate(evidence)

        return TrialResult(
            trial_id=w.trial_id,
            indicator_names=w.indicator_names,
            best_params=w.best_params,
            sharpe=sharpe,
            deflated_sharpe=None if math.isnan(w.dsr) else float(w.dsr),
            robustness=rob.total_score,
            approval=decision,
            equity_curve=res.equity_curve,
            metrics=dict(res.metrics),
            trial_accounting=w.accounting,
            is_holdout=is_wf,
            validation_report=w.validation_report,
            pipeline_deflated_sharpe=None if math.isnan(pdsr) else float(pdsr),
        )

    def _evaluate_holdout(self, w: _TrialWork) -> dict | None:
        """The selected strategy on the locked holdout, exactly (RH-1): its
        config params reach the holdout config, and its signals are computed
        on all data up to the holdout end, then sliced (C-01)."""
        if self._test is None:
            return None
        best = w.best_params
        strategy = w.strategy_cls(
            {k: v for k, v in best.items() if k not in _CONFIG_PARAMS})
        signals = strategy(self.df).iloc[len(self._train):]
        test_cfg = dataclasses.replace(
            self.cfg, **{k: v for k, v in best.items() if k in _CONFIG_PARAMS})
        return dict(Backtester(test_cfg).run(self._test, signals).metrics)

    # ------------------------------------------------------------------ #
    #  selection                                                          #
    # ------------------------------------------------------------------ #

    def _select(
        self, approved: list[TrialResult], top_k: int,
    ) -> list[TrialResult]:
        """Rank approved strategies, then greedily filter correlated ones."""
        if not approved:
            return []

        ranked = sorted(approved, key=self._rank_score, reverse=True)

        selected: list[TrialResult] = []
        for trial in ranked:
            if len(selected) >= top_k:
                break
            if not self._too_correlated(trial, selected):
                selected.append(trial)
        return selected

    def _rank_score(self, trial: TrialResult) -> float:
        """Composite score: weighted robustness + pipeline DSR (C-02).

        An untested robustness or uncomputable DSR earns no credit (0),
        explicitly (N-01)."""
        w_rob, w_dsr = self.rank_weights
        rob_norm = 0.0 if trial.robustness is None else trial.robustness / 100.0
        d = trial.pipeline_deflated_sharpe
        dsr_norm = 0.0 if d is None else min(max(d, 0.0), 1.0)   # A-27: a probability
        return w_rob * rob_norm + w_dsr * dsr_norm

    def _too_correlated(
        self,
        candidate: TrialResult,
        selected: list[TrialResult],
    ) -> bool:
        """Check if candidate's return stream correlates with any selected."""
        if not selected:
            return False
        cand_rets = candidate.equity_curve.pct_change().fillna(0.0)
        for s in selected:
            s_rets = s.equity_curve.pct_change().fillna(0.0)
            common = cand_rets.index.intersection(s_rets.index)
            if len(common) < 10:
                continue
            corr = cand_rets.loc[common].corr(s_rets.loc[common])
            if abs(corr) > self.return_corr_threshold:
                return True
        return False


# ================================================================== #
#  JSON helper                                                         #
# ================================================================== #

def _serializable(obj: Any) -> Any:
    """Recursively convert numpy types for JSON serialisation."""
    if isinstance(obj, dict):
        return {str(k): _serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serializable(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, float) and obj != obj:  # NaN
        return None
    return obj


def _grid_size(grid) -> int:
    """Number of combinations in a discrete grid ({name: [values]} or an
    explicit list of combinations)."""
    if isinstance(grid, list):
        return len(grid)
    total = 1
    for values in grid.values():
        total *= len(values)
    return total
