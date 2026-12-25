"""Backtest engine CLI — runs backtests, optimization, Monte Carlo, and research.

For the unified platform CLI (includes data layer commands), use:
    qp <command> [options]

Usage:
  python main.py run sma_cross data/sample.csv
  python main.py run rsi data/btc_1h.csv --param period=14 --param oversold=25
  python main.py run sma_cross data/btc_daily_2025.csv --capital 50000 --commission 0.1 --plot
  python main.py run sma_cross data/btc_daily_2025.csv --validate --json --save-json out.json
  python main.py optimize sma_cross data/btc_daily_2025.csv \\
    --grid fast=5,10,15,20 --grid slow=20,30,40,50
  python main.py montecarlo sma_cross data/btc_daily_2025.csv \\
    --param fast=3 --param slow=5 --paths 1000
  python main.py research data/btc_daily_2025.csv --trials 100 --top-k 5 --json
  python main.py list
"""
import argparse
import json
import sys

from engine.notices import BACKTEST_NOTICE_IDS, RESEARCH_NOTICE_IDS
from services import (
    STRATEGIES,
    BacktestRequest,
    BacktestService,
    MonteCarloRequest,
    MonteCarloService,
    OptimizationRequest,
    OptimizationService,
    ResearchConfig,
    ResearchService,
    list_strategies,
)
from storage.integration import get_store
from storage.run_status import HISTORY_SCAN_LIMIT

# ---- arg parsing helpers ----

def _to_numeric(s: str):
    """Try int, then float, then return the raw string."""
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            continue
    return s


def _parse_param(s: str) -> tuple:
    """Parse 'key=value' into (key, numeric_value)."""
    key, val = s.split("=", 1)
    return key, _to_numeric(val)


def _parse_grid(s: str) -> tuple:
    """Parse 'key=1,2,3' into (key, [1, 2, 3])."""
    key, vals = s.split("=", 1)
    return key, [_to_numeric(v) for v in vals.split(",")]


# ---- output helpers ----

def _output_json(data, args) -> None:
    """Handle --json and --save-json flags."""
    # Support typed response objects that implement keys()/items()
    if hasattr(data, "keys") and not isinstance(data, dict):
        data = dict(data)
    text = json.dumps(data, indent=2, default=str)
    if args.json:
        print("\n" + text)
    save_path = getattr(args, "save_json", None)
    if save_path:
        with open(save_path, "w") as f:
            f.write(text)
        print(f"JSON saved to {save_path}")


def _print_notices(ids) -> None:
    """Print informational limitation notices (text only; see engine.notices)."""
    from engine.notices import research_notices
    print()
    for n in research_notices(*ids):
        print(f"NOTE: {n['text']}")


# ---- commands ----

def cmd_run(args):
    """Run a single backtest."""
    params = dict(_parse_param(p) for p in args.param) if args.param else {}
    req = BacktestRequest(
        strategy_name=args.strategy,
        data_path=args.data,
        params=params,
        capital=args.capital,
        commission=args.commission,
        slippage=args.slippage,
        validate=args.validate,
    )
    try:
        output = BacktestService(STRATEGIES).run(req)
    except ValueError as e:
        print(str(e))
        sys.exit(1)

    print(output["summary"])

    if output.get("validation_summary"):
        print(output["validation_summary"])
        _print_notices(BACKTEST_NOTICE_IDS)

    if args.json or getattr(args, "save_json", None):
        _output_json(output["metrics"], args)

    internals = output["_internals"]
    if args.interactive:
        from engine.visualizer import BacktestVisualizer
        title = f"{args.strategy} | {args.data}"
        viz = BacktestVisualizer(
            internals["result"],
            prices=internals["prices"],
            signals=internals["signals"],
            approval=internals["decision"],
        )
        fig = viz.plot_interactive(title=title)
        if args.save and args.save.endswith(".html"):
            fig.write_html(args.save)
        elif args.save:
            fig.write_image(args.save)
        else:
            fig.show()
    elif args.plot:
        from engine.plot import plot_result
        title = f"{args.strategy} | {args.data}"
        plot_result(internals["result"].equity_curve, title=title, save_path=args.save)
        if not args.save:
            import matplotlib.pyplot as plt
            plt.show()


def cmd_optimize(args):
    """Grid search over parameter ranges."""
    param_grid = dict(_parse_grid(g) for g in args.grid)

    total = 1
    for v in param_grid.values():
        total *= len(v)
    print(f"Running {total} combinations...")

    req = OptimizationRequest(
        strategy_name=args.strategy,
        data_path=args.data,
        param_grid=param_grid,
        capital=args.capital,
        commission=args.commission,
        slippage=args.slippage,
        target=args.target,
        minimize=args.minimize,
        n_jobs=args.jobs,
        top=args.top,
    )
    try:
        output = OptimizationService(STRATEGIES).run(req)
    except ValueError as e:
        print(str(e))
        sys.exit(1)

    print(f"\nBest params: {output['best_params']}")
    print(f"Best {output['target']}: {output['best_metric']:.4f}")
    if output.get("deflated_sharpe") is not None:
        print(f"Deflated Sharpe Ratio: {output['deflated_sharpe']:.4f}")
    print()
    print(output["best_result_summary"])

    if output.get("top_runs_text"):
        print(f"\nTop {args.top} runs:")
        print(output["top_runs_text"])

    if args.json or getattr(args, "save_json", None):
        json_data = {
            "best_params": output["best_params"],
            "best_metric": output["best_metric"],
            "target": output["target"],
        }
        if output.get("deflated_sharpe") is not None:
            json_data["deflated_sharpe"] = output["deflated_sharpe"]
        _output_json(json_data, args)

    if args.plot:
        from engine.plot import plot_result
        opt_result = output["_internals"]["opt_result"]
        title = f"Best: {opt_result.best_params}"
        plot_result(opt_result.best_result.equity_curve, title=title, save_path=args.save)
        if not args.save:
            import matplotlib.pyplot as plt
            plt.show()


def cmd_montecarlo(args):
    """Run a backtest then Monte Carlo simulation on the result."""
    params = dict(_parse_param(p) for p in args.param) if args.param else {}
    req = MonteCarloRequest(
        strategy_name=args.strategy,
        data_path=args.data,
        params=params,
        capital=args.capital,
        commission=args.commission,
        slippage=args.slippage,
        n_paths=args.paths,
        method=args.method,
        block_size=args.block_size,
        ruin_threshold=args.ruin / 100.0,
        seed=args.seed,
    )
    try:
        output = MonteCarloService(STRATEGIES).run(req)
    except ValueError as e:
        print(str(e))
        sys.exit(1)

    print(output["backtest_summary"])
    print()
    print(output["montecarlo_summary"])

    if args.json or getattr(args, "save_json", None):
        _output_json(output["stats"], args)

    if args.plot:
        mc = output["_internals"]["mc"]
        title = f"Monte Carlo | {args.strategy} | {args.data} ({args.paths} paths)"
        mc.plot(title=title, save_path=args.save)
        if not args.save:
            import matplotlib.pyplot as plt
            plt.show()


def cmd_research(args):
    """Auto-research: generate, optimise, validate, and select strategies."""
    cfg = ResearchConfig(
        data_path=args.data,
        capital=args.capital,
        commission=args.commission,
        slippage=args.slippage,
        trials=args.trials,
        top_k=args.top_k,
        holdout=args.holdout,
        min_indicators=args.min_indicators,
        max_indicators=args.max_indicators,
        indicator_corr=args.indicator_corr,
        strategy_corr=args.strategy_corr,
        max_grid=args.max_grid,
        seed=args.seed,
    )

    print(f"Running {cfg.trials} trials"
          f" (holdout={cfg.holdout}%, top_k={cfg.top_k})...")

    output = ResearchService().run(cfg)

    print()
    print(output["summary"])

    for t in output["selected"]:
        print(f"\n--- Trial #{t['trial_id']} detail ---")
        print(f"  Indicators : {', '.join(t['indicator_names'])}")
        print(f"  Params     : {t['best_params']}")
        def _f(x, spec):
            return "n/a" if x is None else format(x, spec)

        print(f"  Sharpe     : {t['sharpe']:+.4f}"
              + ("  (walk-forward OOS)" if t["is_holdout"] else "  (in-sample)"))
        print(f"  DSR        : {_f(t['pipeline_deflated_sharpe'], '.4f')} (pipeline), "
              f"{_f(t['deflated_sharpe'], '.4f')} (candidate)")
        rob = t["robustness"]
        print(f"  Robustness : {'n/a' if rob is None else f'{rob:.1f}/100'}")
        print(f"  Decision   : {t['decision']}")
        if t["holdout_sharpe"] is not None:
            print(f"  Holdout    : sharpe {t['holdout_sharpe']:+.4f} (locked, reported only)")

    _print_notices(RESEARCH_NOTICE_IDS)

    if args.json or args.save_json:
        research_result = output["_internals"]["research_result"]
        if args.save_json:
            research_result.to_json(args.save_json)
            print(f"\nJSON log saved to {args.save_json}")
        if args.json:
            text = research_result.to_json()
            print("\n" + text)


def cmd_list(args):
    """List available strategies."""
    output = list_strategies()
    if getattr(args, "json", False) or getattr(args, "save_json", None):
        _output_json(output, args)
    else:
        print("Available strategies:")
        for name, doc in output["strategies"].items():
            print(f"  {name:<15s} {doc}")


def cmd_history(args):
    """Browse persisted run history.

    By default only REPRODUCIBLE runs are listed (the manifest permits a
    rebuild; the data is re-verified when reproducing); ``--all`` lists every
    run with a Status column. A footer on stderr says how many were hidden.
    """
    from storage.run_status import SCAN_LIMIT_WARNING, select_visible

    store = get_store()
    if store is None:
        print("Persistence is disabled (BACKTEST_NO_PERSIST=1).")
        sys.exit(1)

    show_all = getattr(args, "all", False)
    scan_limit = HISTORY_SCAN_LIMIT     # fixed cap, the same as the UI
    kwargs = {"limit": scan_limit, "order": "desc"}
    if args.type:
        kwargs["run_type"] = args.type
    if args.strategy:
        kwargs["strategy"] = args.strategy

    visible, summary = select_visible(store.query(**kwargs), limit=args.limit,
                                      include_hidden=show_all, scan_limit=scan_limit)

    def _footer():
        n_hidden = summary["hidden_legacy"] + summary["hidden_not_reproducible"]
        if n_hidden:
            print(f"{n_hidden} hidden ({summary['hidden_legacy']} legacy, "
                  f"{summary['hidden_not_reproducible']} not reproducible); "
                  f"use --all to show", file=sys.stderr)
        if summary["scan_limit_reached"]:
            print(SCAN_LIMIT_WARNING, file=sys.stderr)

    if getattr(args, "json", False):
        rows = []
        for r, status in visible:
            row = {
                "run_id": r.run_id,
                "type": r.run_type,
                "created_at": r.created_at,
                "strategy": r.strategy,
                "data_path": r.data_path,
            }
            if r.metrics:
                for k in ("sharpe", "total_return", "max_drawdown"):
                    if k in r.metrics:
                        row[k] = r.metrics[k]
            if r.tags:
                row["tags"] = r.tags
            row["status"] = status.status
            row["status_label"] = status.label
            row["status_reasons"] = list(status.reasons)
            rows.append(row)
        print(json.dumps(rows, indent=2, default=str))
        _footer()
        return

    if not visible:
        print("No runs found.")
        _footer()
        return

    # Table format
    fmt = "{:<18s} {:<14s} {:<14s} {:<20s} {:>8s} {:>10s}"
    header = fmt.format("Run ID", "Type", "Strategy", "Created", "Sharpe", "Return")
    if show_all:
        header += "  Status"
    print(header)
    print("-" * (120 if show_all else 90))
    for r, status in visible:
        sharpe = ""
        ret = ""
        if r.metrics:
            if "sharpe" in r.metrics:
                sharpe = f"{r.metrics['sharpe']:+.2f}"
            if "total_return" in r.metrics:
                ret = f"{r.metrics['total_return']:+.2%}"
        strategy = r.strategy or "-"
        created = r.created_at[:19]
        line = fmt.format(r.run_id, r.run_type, strategy, created, sharpe, ret)
        if show_all:
            line += f"  {status.label}"
        print(line)
    _footer()


# Exit codes of `reproduce`.
_REPRO_EXIT = {"IDENTICAL": 0, "DIFFERENT": 1, "ERROR": 2, "REFUSED": 3,
               "INCOMPLETE": 4, "FAILED": 5}


def cmd_reproduce(args):
    """Re-run a saved run from its manifest and compare the result exactly.

    Exit codes: 0 IDENTICAL, 1 DIFFERENT, 2 usage / persistence disabled /
    run not found, 3 REFUSED, 4 INCOMPLETE, 5 FAILED (an unexpected error in
    the rebuild, execution or comparison step). The original record is never
    modified; the reproduction is saved as a new run.

    With ``--json`` everything the re-run prints (e.g. research progress) goes
    to stderr, and stdout carries exactly one JSON object.
    """
    import contextlib

    real_stdout = sys.stdout
    as_json = getattr(args, "json", False)
    redirect = (contextlib.redirect_stdout(sys.stderr) if as_json
                else contextlib.nullcontext())
    with redirect:
        _reproduce(args, as_json, real_stdout)


def _reproduce(args, as_json: bool, real_stdout) -> None:
    import services.reproduce as rp
    from services.reproduce import CODE_STATE_NOTE, NotReproducibleError
    from storage.run_status import REPRODUCIBLE, classify_run

    payload = {"run_id": args.run_id, "new_run_id": None, "verdict": None,
               "exit_code": None, "status": None, "refusal_reasons": [],
               "compared": {}, "differences": [], "notes": [CODE_STATE_NOTE],
               "failed_step": None, "error": None}

    def _finish(verdict, message=None, record=None):
        code = _REPRO_EXIT[verdict]
        payload["verdict"] = verdict
        payload["exit_code"] = code
        if as_json:
            if message:
                payload["notes"].append(message)
            print(json.dumps(payload, indent=2, default=str), file=real_stdout)
        else:
            print(f"Reproduce {args.run_id}: {verdict}")
            if message:
                print(message)
            for r in payload["refusal_reasons"]:
                print(f"  - {r}")
            for item, result in payload["compared"].items():
                print(f"  {item:<8s} {result}")
            for d in payload["differences"]:
                print(f"  DIFF {d}")
            if payload["new_run_id"]:
                print(f"New run id: {payload['new_run_id']}")
            for n in payload["notes"]:
                print(f"Note: {n}")
        if record is not None and verdict in ("IDENTICAL", "DIFFERENT", "INCOMPLETE"):
            _reproduce_notices(record, to_stderr=as_json)
        if code:
            sys.exit(code)

    def _failed(step, exc):
        payload["failed_step"] = step
        payload["error"] = f"{type(exc).__name__}: {exc}"
        _finish("FAILED", f"Failed at step {step}: {payload['error']}")

    store = get_store()
    if store is None:
        _finish("ERROR", "Persistence is disabled (BACKTEST_NO_PERSIST=1).")
    record = store.get(args.run_id)
    if record is None:
        _finish("ERROR", f"Run {args.run_id} not found.")

    status = classify_run(record)
    payload["status"] = status.status
    if status.status != REPRODUCIBLE:
        payload["refusal_reasons"] = list(status.reasons)
        _finish("REFUSED", f"Refused: {status.label}")

    try:
        request = rp.request_from_record(record)
    except NotReproducibleError as e:
        payload["refusal_reasons"] = list(e.reasons)
        _finish("REFUSED", "Refused: the run cannot be rebuilt from its manifest")
    except Exception as e:
        _failed("rebuild", e)

    try:
        new_run_id = rp.run_reproduction(record, request)
    except Exception as e:
        _failed("execution", e)
    payload["new_run_id"] = new_run_id

    try:
        new_record = store.get(new_run_id) if new_run_id else None
        result = rp.compare_reproduction(record, new_record, store)
    except Exception as e:
        _failed("comparison", e)
    payload["compared"] = result["compared"]
    payload["differences"] = result["differences"]
    payload["notes"] = result["notes"]
    _finish(result["verdict"], record=record)


def _reproduce_notices(record, *, to_stderr: bool) -> None:
    """C-07 (and research) notices for a run with a validation or approval count."""
    extra = record.extra or {}
    metrics = record.metrics or {}
    has_verdict = any(k in extra for k in ("validation", "validation_report",
                                           "approved_count", "selected_count")) \
        or "validation" in metrics
    if not has_verdict:
        return
    ids = RESEARCH_NOTICE_IDS if record.run_type == "research" else BACKTEST_NOTICE_IDS
    if to_stderr:
        import contextlib
        with contextlib.redirect_stdout(sys.stderr):
            _print_notices(ids)
    else:
        _print_notices(ids)


# ---- argument parser ----

def register_subcommands(sub) -> None:
    """Register all backtest subcommands on the given subparsers group.

    This is the public API for cli.py to add backtest commands into
    the unified CLI parser without relying on argparse internals.
    """
    _add_subcommands(sub)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="backtest",
        description="Vectorized backtesting engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    _add_subcommands(sub)
    return parser


def _add_subcommands(sub) -> None:
    """Add all backtest-related subcommands to a subparsers group."""
    # --- shared args for strategy-based commands ---
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("strategy", help="Strategy name (e.g. sma_cross, rsi)")
    common.add_argument("data", help="Path to OHLCV CSV file")
    common.add_argument("--capital", type=float, default=10_000, help="Initial capital")
    common.add_argument("--commission", type=float, default=0.05,
                        help="Commission in %% of notional (0.05 = 0.05%% = 5 bps)")
    common.add_argument("--slippage", type=float, default=0.02,
                        help="Slippage in %% of notional (0.02 = 0.02%% = 2 bps)")
    common.add_argument("--plot", action="store_true", help="Show equity chart (matplotlib)")
    common.add_argument("--interactive", action="store_true",
                        help="Interactive dashboard (plotly)")
    common.add_argument("--save", type=str, default=None,
                        help="Save chart to file (.html for interactive)")
    common.add_argument("--json", action="store_true", help="Print metrics as JSON")
    common.add_argument("--save-json", type=str, default=None, help="Save JSON output to file")

    # --- run ---
    p_run = sub.add_parser("run", parents=[common], help="Run a single backtest")
    p_run.add_argument("--param", action="append", metavar="KEY=VAL",
                        help="Strategy parameter (repeatable)")
    p_run.add_argument("--validate", action="store_true",
                        help="Run strategy approval validation")
    p_run.set_defaults(func=cmd_run)

    # --- montecarlo ---
    p_mc = sub.add_parser("montecarlo", parents=[common], help="Monte Carlo simulation")
    p_mc.add_argument("--param", action="append", metavar="KEY=VAL",
                       help="Strategy parameter (repeatable)")
    p_mc.add_argument("--paths", type=int, default=1000, help="Number of resampled paths")
    p_mc.add_argument("--method", choices=["bootstrap", "block"], default="block",
                       help="Resampling method")
    p_mc.add_argument("--block-size", type=int, default=20, help="Block size for block bootstrap")
    p_mc.add_argument("--ruin", type=float, default=50,
                       help="Ruin threshold in %% (e.g. 50 = -50%% drawdown)")
    p_mc.add_argument("--seed", type=int, default=None, help="Random seed")
    p_mc.set_defaults(func=cmd_montecarlo)

    # --- optimize ---
    p_opt = sub.add_parser("optimize", parents=[common], help="Grid search parameters")
    p_opt.add_argument("--grid", action="append", required=True, metavar="KEY=V1,V2,...",
                        help="Parameter grid (repeatable)")
    p_opt.add_argument("--target", default="sharpe", help="Metric to optimize")
    p_opt.add_argument("--minimize", action="store_true", help="Minimize target metric")
    p_opt.add_argument("--jobs", type=int, default=1, help="Parallel workers")
    p_opt.add_argument("--top", type=int, default=5, help="Show top N results")
    p_opt.set_defaults(func=cmd_optimize)

    # --- research ---
    p_res = sub.add_parser("research", help="Auto-research: generate & select strategies")
    p_res.add_argument("data", help="Path to OHLCV CSV file")
    p_res.add_argument("--capital", type=float, default=10_000, help="Initial capital")
    p_res.add_argument("--commission", type=float, default=0.05,
                        help="Commission in %% of notional (0.05 = 0.05%% = 5 bps)")
    p_res.add_argument("--slippage", type=float, default=0.02,
                        help="Slippage in %% of notional (0.02 = 0.02%% = 2 bps)")
    p_res.add_argument("--trials", type=int, default=100, help="Number of research trials")
    p_res.add_argument("--top-k", type=int, default=5, help="Number of strategies to select")
    p_res.add_argument("--holdout", type=float, default=30,
                        help="Holdout percentage for test set (0 = no holdout)")
    p_res.add_argument("--min-indicators", type=int, default=2)
    p_res.add_argument("--max-indicators", type=int, default=5)
    p_res.add_argument("--indicator-corr", type=float, default=0.9,
                        help="Max signal correlation between indicators in a combo")
    p_res.add_argument("--strategy-corr", type=float, default=0.8,
                        help="Max return correlation between selected strategies")
    p_res.add_argument("--max-grid", type=int, default=200,
                        help="Max grid combinations per trial")
    p_res.add_argument("--seed", type=int, default=None, help="Random seed")
    p_res.add_argument("--json", action="store_true", help="Print / save JSON log")
    p_res.add_argument("--save-json", type=str, default=None,
                        help="Path to save JSON log file")
    p_res.set_defaults(func=cmd_research)

    # --- list ---
    p_list = sub.add_parser("list", help="List available strategies")
    p_list.add_argument("--json", action="store_true", help="Print as JSON")
    p_list.add_argument("--save-json", type=str, default=None, help="Save JSON to file")
    p_list.set_defaults(func=cmd_list)

    # --- history ---
    p_hist = sub.add_parser("history", help="Browse persisted run history")
    p_hist.add_argument("--type", choices=["backtest", "montecarlo", "optimization",
                                            "bayesian", "research", "walkforward"],
                         help="Filter by run type")
    p_hist.add_argument("--strategy", type=str, help="Filter by strategy name")
    p_hist.add_argument("--limit", type=int, default=20, help="Max results")
    p_hist.add_argument("--json", action="store_true", help="Output as JSON")
    p_hist.add_argument("--all", action="store_true",
                        help="Also show non-reproducible and legacy runs (Status column). "
                             "By default only reproducible runs are shown: the manifest "
                             "permits a rebuild; the data is re-verified when reproducing")
    p_hist.set_defaults(func=cmd_history)

    # --- reproduce ---
    p_rep = sub.add_parser(
        "reproduce",
        help="Re-run a saved run from its manifest and compare exactly "
             "(exit 0 IDENTICAL, 1 DIFFERENT, 2 not found, 3 REFUSED, 4 INCOMPLETE, "
             "5 re-run failed)",
    )
    p_rep.add_argument("run_id", help="Saved run id (see `history`)")
    p_rep.add_argument("--json", action="store_true", help="Output as JSON")
    p_rep.set_defaults(func=cmd_reproduce)


def main():
    parser = build_parser()
    parser.add_argument(
        "--no-persist", action="store_true",
        help="Disable automatic run persistence for this invocation",
    )
    args = parser.parse_args()
    if args.no_persist:
        import os
        os.environ["BACKTEST_NO_PERSIST"] = "1"
    args.func(args)


if __name__ == "__main__":
    main()
