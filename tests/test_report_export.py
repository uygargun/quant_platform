"""HTML report export (G-08, batch B10a): escaping and consistency with the
engine's metrics."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from config import BacktestConfig
from engine.backtest import Backtester
from services.report_export import ReportExporter


def _result():
    """Weights 0 -> 1 -> 0.4 -> 0 -> 0.8 -> 0: two round trips, the first
    reduced once (1 -> 0.4) before closing, so three trade rows (fill slices)
    against total_trades = 2 round trips (B-02 convention)."""
    idx = pd.date_range("2024-01-01", periods=40, freq="D")
    c = 100 + np.arange(40.0)
    px = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1e6},
                      index=idx)
    w = np.r_[np.zeros(5), np.full(5, 1.0), np.full(10, 0.4), np.zeros(5), np.full(10, 0.8),
              np.zeros(5)]
    return Backtester(BacktestConfig(compute_regimes=False)).run(
        px, pd.DataFrame({"signal": w}, index=idx))


def test_trade_log_heading_does_not_contradict_total_trades():
    """G-08: the heading said "Trade Log (3 trades)" next to "Total Trades
    2". Rows are fill slices; the metric counts round trips."""
    res = _result()
    assert res.metrics["total_trades"] == 2 and len(res.trades) == 3
    html = ReportExporter().generate_html("t", res.equity_curve, res.metrics, trades=res.trades)
    assert "3 trades" not in html
    assert "Trade Log (3 fill rows, 2 round trips)" in html


def test_turnover_is_reported():
    """Turnover (traded notional / mean equity, in the engine summary since
    N-08) appears in the report's metrics table with the engine's value."""
    res = _result()
    html = ReportExporter().generate_html("t", res.equity_curve, res.metrics)
    m = re.search(r"<td>Turnover \(x equity / yr\)</td><td>([^<]+)</td>", html)
    assert m and float(m.group(1)) == round(res.metrics["turnover"], 2)


def test_missing_and_integer_values_render_cleanly():
    rows = re.findall(r"<td>([^<]*)</td>",
                      ReportExporter._metrics_table({"sharpe": float("nan"),
                                                     "total_trades": 3.0}))
    assert rows == ["Sharpe", "n/a", "Total Trades", "3"]


def test_user_strings_are_escaped():
    """Titles carry strategy names and parameters (UI pages); trade cells
    carry strings. Both must be escaped."""
    res = _result()
    html = ReportExporter().generate_html(
        "<script>alert(1)</script> {'a': '<b>'}", res.equity_curve, {"sharpe": 1.0},
        trades=res.trades.assign(side="<img src=x onerror=alert(1)>"))
    assert "<script>alert(1)</script>" not in html and "<img src=x" not in html
    assert "&lt;script&gt;" in html and "&lt;img src=x" in html


def test_multi_asset_trade_log_shows_the_asset():
    import numpy as np  # noqa: F811
    idx = pd.date_range("2024-01-01", periods=30, freq="D")
    c = 100 + np.arange(30.0)
    px = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1e6},
                      index=idx)
    sig = pd.DataFrame({"signal": np.r_[np.zeros(5), np.ones(20), np.zeros(5)] / 2}, index=idx)
    res = Backtester(BacktestConfig(compute_regimes=False)).run_multi(
        {"AAA": px, "BBB": px}, {"AAA": sig, "BBB": sig})
    html = ReportExporter()._trade_table(res.trades)
    assert "<th>asset</th>" in html and "<td>AAA</td>" in html


def test_trade_table_without_engine_columns_does_not_crash():
    """Frames without pnl / group keys: rows shown, round trips n/a."""
    t = pd.DataFrame({"entry_time": ["2024-01-01"], "exit_time": ["2024-01-02"]})
    assert "round trips n/a" in ReportExporter._trade_table(t)


def test_nan_variants_render_as_na():
    import numpy as np  # noqa: F811
    rows = re.findall(r"<td>([^<]*)</td>",
                      ReportExporter._metrics_table({"sharpe": np.float32("nan")}))
    assert rows == ["Sharpe", "n/a"]
    t = pd.DataFrame({"entry_time": ["a"], "exit_time": ["b"], "side": ["long"],
                      "pnl": [float("nan")]})
    assert "<td>n/a</td>" in ReportExporter._trade_table(t)


def test_turnover_label_has_its_unit():
    html = ReportExporter._metrics_table({"turnover": 2.0})
    assert "Turnover (x equity / yr)" in html
