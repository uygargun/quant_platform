"""Bayesian Optimization tab — Optuna-based smart parameter search."""
from __future__ import annotations

import math
import os

import pandas as pd
import streamlit as st

from strategy import IndicatorComboStrategy
from ui import charts, components
from ui.state import add_history, get_state, slim_output

# Default search spaces shown in the page's text boxes (spec grammar: see
# ``_split_spec``).
_DEFAULT_SPACES: dict[str, dict] = {
    "sma_cross": {"fast": "5,30", "slow": "20,80"},
    "rsi": {"period": "5,30", "oversold": "20,40", "overbought": "60,80"},
    "donchian": {"period": "5,60"},
    "zscore": {"lookback": "5,50", "entry_z": "1.0,3.5,float",
               "exit_z": "0.1,1.5,float"},
}

def render_bayesian_results(
    out: dict,
    target: str,
    top: int,
    key_prefix: str = "bay",
) -> None:
    """Render full Bayesian optimization results (shared with history viewer)."""
    bc1, bc2, bc3, bc4 = st.columns(4)
    with bc1:
        st.markdown(components.card_html("Best Params", str(out["best_params"]),
                                         "neutral"),
                    unsafe_allow_html=True)
    with bc2:
        best_val = out["best_metric"]
        cls = "positive" if best_val > 0 else "negative"
        st.markdown(components.card_html(f"Best {target.title()}",
                                         f"{best_val:.4f}", cls),
                    unsafe_allow_html=True)
    with bc3:
        if out.get("deflated_sharpe") is not None:
            dsr = out["deflated_sharpe"]
            dsr_cls = "positive" if dsr > 0 else "negative"
            st.markdown(components.card_html("Deflated Sharpe",
                                             f"{dsr:.4f}", dsr_cls),
                        unsafe_allow_html=True)
        else:
            st.markdown(components.card_html("Completed",
                                             str(out["n_completed"]),
                                             "neutral"),
                        unsafe_allow_html=True)
    with bc4:
        st.markdown(components.card_html("Trials",
                                         f"{out['n_completed']} / {out['n_trials']}",
                                         "neutral"),
                    unsafe_allow_html=True)

    st.markdown("")

    best_result = out["_internals"]["opt_result"].best_result
    st.plotly_chart(
        charts.equity_chart(
            best_result.equity_curve,
            title=f"Best: {out['best_params']}",
            regimes=best_result.regimes,
            benchmark=best_result.benchmark_equity,
        ),
        use_container_width=True,
        key=f"{key_prefix}_equity",
    )

    # Download report (generated on demand, not per rerun)
    def _report() -> str:
        from services.report_export import ReportExporter
        return ReportExporter().generate_html(
            title=f"Bayesian Optimization Report — Best: {out['best_params']}",
            equity_curve=best_result.equity_curve,
            metrics=best_result.metrics,
            trades=best_result.trades if len(best_result.trades) > 0 else None,
            regimes=best_result.regimes,
            benchmark=best_result.benchmark_equity,
        )

    components.report_download(_report, "bayesian_report.html",
                               key=f"{key_prefix}_report")

    # Convergence chart
    opt_result = out["_internals"]["opt_result"]
    st.plotly_chart(
        charts.convergence_chart(
            opt_result.all_runs, target,
            maximize=not out.get("minimize", False),
        ),
        use_container_width=True,
        key=f"{key_prefix}_convergence",
    )

    # Parameter importance + parallel coordinates
    param_names = list(out["best_params"].keys())
    imp_col, par_col = st.columns(2)
    with imp_col:
        st.plotly_chart(
            charts.param_importance_chart(
                opt_result.all_runs, param_names, target,
            ),
            use_container_width=True,
            key=f"{key_prefix}_importance",
        )
    with par_col:
        st.plotly_chart(
            charts.parallel_coordinates_chart(
                opt_result.all_runs, param_names, target,
            ),
            use_container_width=True,
            key=f"{key_prefix}_parallel",
        )

    if out.get("top_runs"):
        with st.expander(f"Top {top} Runs", expanded=True):
            top_df = pd.DataFrame(out["top_runs"])
            for c in top_df.select_dtypes(include="float").columns:
                top_df[c] = top_df[c].round(4)
            st.dataframe(top_df, use_container_width=True, hide_index=True)


def render(tab, ctx: dict) -> None:
    """Render the Bayesian Optimization tab."""
    bay_svc = ctx["bay_svc"]
    strategy_name = ctx["strategy_name"]
    selected_indicators = ctx["selected_indicators"]

    with tab:
        st.markdown("""
        <div style="margin-bottom:20px;">
            <span style="font-size:1.1rem; font-weight:700; color:#e6edf3;">
                Bayesian Optimization
            </span>
            <br/>
            <span style="font-size:0.85rem; color:#8b949e;">
                Smart parameter search using Tree-structured Parzen Estimators (TPE).
                More efficient than grid search for large parameter spaces.
            </span>
        </div>
        """, unsafe_allow_html=True)

        # ── Parameter space definition ───────────────────────────────
        if strategy_name == "indicator_combo" and selected_indicators:
            space = IndicatorComboStrategy.build_param_space(selected_indicators)
            space_defaults = {}
            for k, vals in space.items():
                if k.startswith("w__"):
                    space_defaults[k] = "0.1,2.0,float"
                elif len(vals) > 1:
                    space_defaults[k] = f"{min(vals)},{max(vals)}"
                else:
                    space_defaults[k] = str(vals[0])
        else:
            space_defaults = _DEFAULT_SPACES.get(strategy_name, {})

        st.caption(
            "`low,high` = range (int unless a bound has decimals; tick **float** "
            "for a float range) · `low,high,step=S` = stepped range · "
            "`v` or `v1,v2,v3` = discrete choices."
        )
        param_space = {}
        if space_defaults:
            bay_cols = st.columns(len(space_defaults))
            for i, (pname, pdefault) in enumerate(space_defaults.items()):
                with bay_cols[i]:
                    raw = st.text_input(pname, value=pdefault,
                                        key=f"bay_space_{pname}")
                    force_float = st.checkbox(
                        "float", value=pdefault.endswith(",float"),
                        key=f"bay_float_{pname}",
                    )
                    try:
                        param_space[pname] = _parse_param_spec(
                            raw, force_float=force_float,
                        )
                    except ValueError as e:
                        st.error(f"{pname}: {e}")
                        st.stop()

        # ── Optimize execution parameters ────────────────────────────
        st.markdown(
            '<div class="section-header">Optimize Execution Parameters</div>',
            unsafe_allow_html=True,
        )
        exec_c1, exec_c2, exec_c3, exec_c4 = st.columns(4)
        with exec_c1:
            bay_opt_sig = st.checkbox("Optimize Signal Mode", value=False,
                                      key="bay_opt_sig")
        with exec_c2:
            bay_opt_pos = st.checkbox("Optimize Position Mode", value=False,
                                      key="bay_opt_pos")
        with exec_c3:
            bay_opt_sl = st.checkbox("Optimize Stop-Loss %", value=False,
                                     key="bay_opt_sl")
        with exec_c4:
            bay_opt_tp = st.checkbox("Optimize Take-Profit %", value=False,
                                     key="bay_opt_tp")

        if bay_opt_sig or bay_opt_pos or bay_opt_sl or bay_opt_tp:
            eg_cols = st.columns(
                sum([bay_opt_sig, bay_opt_pos, bay_opt_sl, bay_opt_tp]) or 1,
            )
            col_idx = 0
            if bay_opt_sig:
                with eg_cols[col_idx]:
                    param_space["signal_mode"] = [
                        "continuous", "binary",
                    ]
                    st.caption("signal_mode: categorical")
                col_idx += 1
            if bay_opt_pos:
                with eg_cols[col_idx]:
                    param_space["position_mode"] = [
                        "pyramiding", "one_position_only",
                    ]
                    st.caption("position_mode: categorical")
                col_idx += 1
            if bay_opt_sl:
                with eg_cols[col_idx]:
                    sl_raw = st.text_input(
                        "Stop-Loss range (%)",
                        value="0.5,10.0,float",
                        key="bay_space_stop_loss",
                        help="Percent. lo,hi = range · lo,hi,step=S = stepped range · "
                             "v1,v2,v3 = discrete choices.",
                    )
                    try:
                        param_space["stop_loss_pct"] = _pct_spec(sl_raw)
                    except ValueError as e:
                        st.error(f"Stop-Loss range: {e}")
                        st.stop()
                col_idx += 1
            if bay_opt_tp:
                with eg_cols[col_idx]:
                    tp_raw = st.text_input(
                        "Take-Profit range (%)",
                        value="1.0,20.0,float",
                        key="bay_space_take_profit",
                        help="Percent. lo,hi = range · lo,hi,step=S = stepped range · "
                             "v1,v2,v3 = discrete choices.",
                    )
                    try:
                        param_space["take_profit_pct"] = _pct_spec(tp_raw)
                    except ValueError as e:
                        st.error(f"Take-Profit range: {e}")
                        st.stop()

        # ── Optimization settings ────────────────────────────────────
        oc1, oc2, oc3 = st.columns(3)
        with oc1:
            bay_target = st.selectbox(
                "Target Metric",
                ["sharpe", "sortino", "total_return",
                 "max_drawdown", "win_rate"],
                key="bay_target",
            )
        with oc2:
            bay_trials = st.number_input(
                "Trials", value=50, min_value=5,
                max_value=10_000, step=10, key="bay_trials",
            )
        with oc3:
            bay_top = st.number_input(
                "Show Top N", value=10, min_value=1,
                max_value=50, key="bay_top",
            )

        oc4, oc5, oc6 = st.columns(3)
        with oc4:
            bay_pruning = st.checkbox("Enable Pruning", value=True,
                                      key="bay_pruning")
        with oc5:
            bay_early = st.number_input(
                "Early Stopping (rounds)", value=0, min_value=0,
                max_value=500, key="bay_early",
                help="0 = disabled",
            )
        with oc6:
            bay_seed = st.number_input("Seed", value=42, min_value=0,
                                       key="bay_seed")

        oc7, oc8 = st.columns(2)
        with oc7:
            bay_timeout = st.number_input(
                "Timeout (seconds)", value=0, min_value=0,
                max_value=3600, key="bay_timeout",
                help="0 = no limit",
            )
        with oc8:
            bay_n_jobs = st.number_input(
                "Parallel Jobs", value=1, min_value=1,
                max_value=16, key="bay_n_jobs",
                help="1 = sequential",
            )

        col_info, col_btn = st.columns([1, 1])
        with col_info:
            st.caption(f"{bay_trials} trials planned")
        with col_btn:
            run_bay = st.button("Run Bayesian Optimization", type="primary",
                                use_container_width=True, key="btn_bayesian")

        if run_bay:
            from services import BayesianOptimizationRequest
            req = BayesianOptimizationRequest(
                strategy_name=strategy_name,
                data_path=ctx["data_path"],
                param_space=param_space,
                capital=ctx["capital"],
                commission=ctx["commission"],
                slippage=ctx["slippage"],
                position_mode=ctx["position_mode"],
                stop_loss_pct=ctx["stop_loss_pct"],
                take_profit_pct=ctx["take_profit_pct"],
                target=bay_target,
                minimize=bay_target == "max_drawdown",
                n_trials=bay_trials,
                timeout=bay_timeout if bay_timeout > 0 else None,
                pruning=bay_pruning,
                early_stopping_rounds=bay_early if bay_early > 0 else None,
                n_jobs=bay_n_jobs,
                top=bay_top,
                seed=bay_seed,
                cost_model_type=ctx["cost_model_type"],
                cost_model_params=ctx["cost_model_params"],
                risk_manager_params=ctx["risk_manager_params"],
                risk_free_rate=ctx["risk_free_rate"],
                close_on_end=ctx["close_on_end"],
                compute_regimes=ctx["compute_regimes"],
                volume_limit=ctx["volume_limit"],
                periods_per_year=ctx["periods_per_year"],
            )
            with st.spinner(f"Running {bay_trials} Bayesian trials..."):
                try:
                    out = bay_svc.run(
                        req, overrides=ctx.get("strategy_overrides"),
                    )
                except (ValueError, FileNotFoundError, ImportError) as e:
                    st.error(str(e))
                    st.stop()
            st.session_state["bay_result"] = out
            st.session_state["bay_param_space"] = param_space

            best_eq = out["_internals"]["opt_result"].best_result.equity_curve
            best_metrics = out["_internals"]["opt_result"].best_result.metrics
            add_history(
                "optimization",
                label=f"[Bayesian] {strategy_name} · {out['n_completed']} trials · "
                      f"target={bay_target} · {os.path.basename(ctx['data_path'])}",
                metrics=best_metrics,
                equity_curve=best_eq,
                full_output=slim_output(
                    out, {"opt_result": out["_internals"]["opt_result"]},
                ),
                opt_target=bay_target,
                opt_top=bay_top,
                opt_param_grid={},
            )

        if get_state("bay_result") is not None:
            out = st.session_state["bay_result"]
            st.markdown("---")
            render_bayesian_results(
                out,
                get_state("bay_target", "sharpe"),
                get_state("bay_top", 10),
            )
        elif not run_bay:
            components.empty_state(
                "brain",
                "Define parameter ranges and click "
                "<b>Run Bayesian Optimization</b>",
            )


def _split_spec(raw: str):
    """Tokenise a spec: (values, step, float_marker).

    Grammar (N-10, user decision 2026-12-21; the page caption's meaning):
        "lo,hi"               range (int if both are ints, else float)
        "lo,hi,float"         float range
        "lo,hi,step=S"        stepped range (add ",float" for a float range)
        "v" or "v1,v2,v3..."  discrete choices (categorical), never low/high/step
    """
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("empty parameter spec")
    is_float = parts[-1].lower() == "float"
    if is_float:
        parts = parts[:-1]
    step = None
    if parts and parts[-1].lower().startswith("step="):
        try:
            step = float(parts[-1].split("=", 1)[1])
        except ValueError as exc:
            raise ValueError(f"{raw!r}: step must be a number") from exc
        parts = parts[:-1]
    if any(p.lower().startswith("step=") or p.lower() == "float" for p in parts):
        raise ValueError(f"{raw!r}: 'step=' and 'float' go at the end: lo,hi,step=S[,float]")
    if (is_float or step is not None) and len(parts) != 2:
        raise ValueError(f"{raw!r}: 'float' and 'step=' need exactly two bounds lo,hi")
    return parts, step, is_float


def _num(v: str):
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"{v!r} is not a finite number")
    return int(f) if v.lstrip("+-").isdigit() else f


def _check_step(raw: str, lo: float, hi: float, step: float | None) -> None:
    """A step must be finite, > 0 and divide hi - lo exactly (Optuna would
    otherwise silently lower the upper bound)."""
    if step is None:
        return
    if not math.isfinite(step) or step <= 0:
        raise ValueError(f"{raw!r}: step must be a positive finite number")
    n = (hi - lo) / step
    if n < 1 or abs(n - round(n)) > 1e-9 * max(1.0, abs(n)):
        raise ValueError(f"{raw!r}: step {step:g} must divide hi - lo = {hi - lo:g}")


def _check_choices(raw: str, choices: list) -> list:
    if len(set(choices)) != len(choices):
        raise ValueError(f"{raw!r}: duplicate choices (they would skew sampling)")
    return choices


def _pct_spec(raw: str):
    """Stop-loss / take-profit spec in percent -> optimizer space in fractions.

    Same grammar as ``_parse_param_spec`` (always float): "lo,hi" ->
    (lo/100, hi/100, "float"); "lo,hi,step=S" -> (lo/100, hi/100, S/100,
    "float"); one or 3+ values -> [v/100, ...] (one value = one fixed
    choice). An int range of fractions
    such as (0.01, 0.1) sampled only 0 (B10a review). Values must be finite
    and > 0, lo < hi, the step must divide hi - lo, choices must be
    distinct; anything else raises ValueError.
    """
    parts, step, _ = _split_spec(raw)
    try:
        vals = [float(_num(p)) for p in parts]
    except ValueError as exc:
        raise ValueError(f"{raw!r}: values must be finite numbers (percent)") from exc
    if any(v <= 0 for v in vals):
        raise ValueError(f"{raw!r}: percentages must be positive")
    if len(vals) == 2:
        if vals[0] >= vals[1]:
            raise ValueError(f"{raw!r}: a range needs lo < hi")
        _check_step(raw, vals[0], vals[1], step)
        return (vals[0] / 100.0, vals[1] / 100.0) + (
            (step / 100.0,) if step is not None else ()) + ("float",)
    return [v / 100.0 for v in _check_choices(raw, vals)]   # one value = one choice


def _parse_param_spec(raw: str, *, force_float: bool = False):
    """Parse a parameter spec string into a param_space value.

    Grammar: see ``_split_spec``. Ranges -> (lo, hi[, step]) for ints or
    (lo, hi[, step], "float"); choices -> [v, ...]. *force_float* (the page's
    float checkbox) makes ranges float ranges and numeric choices floats.
    Invalid specs raise ValueError (no silent fallback).
    """
    parts, step, is_float = _split_spec(raw)
    try:
        nums = [_num(p) for p in parts]
    except ValueError:
        nums = None
    if len(parts) == 2 and (nums is not None):
        lo, hi = nums
        if lo >= hi:
            raise ValueError(f"{raw!r}: a range needs lo < hi")
        _check_step(raw, lo, hi, step)
        as_float = is_float or force_float or any(isinstance(v, float) for v in nums) or (
            step is not None and not float(step).is_integer())
        if as_float:
            return (float(lo), float(hi)) + (
                (float(step),) if step is not None else ()) + ("float",)
        return (lo, hi) + ((int(step),) if step is not None else ())
    if is_float or step is not None:
        raise ValueError(f"{raw!r}: 'float' and 'step=' need numeric bounds")
    if nums is None:
        if any(p.lower() in ("nan", "inf", "+inf", "-inf", "infinity") for p in parts):
            raise ValueError(f"{raw!r}: values must be finite numbers")
        return _check_choices(raw, parts)              # string choices
    return _check_choices(raw, [float(v) for v in nums] if force_float else nums)
