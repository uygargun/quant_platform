"""Tests for ui.state history slimming and walk-forward regime guard."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from ui.state import slim_output


class TestSlimOutput:
    def test_drops_internals_by_default(self):
        out = {
            "strategy": "sma_cross",
            "metrics": {"sharpe": 1.0},
            "_internals": {"result": object(), "prices": object(), "signals": object()},
        }
        slim = slim_output(out)
        assert slim["strategy"] == "sma_cross"
        assert slim["_internals"] == {}

    def test_keeps_requested_internals_only(self):
        result = object()
        out = {
            "metrics": {},
            "_internals": {"result": result, "prices": object()},
        }
        slim = slim_output(out, {"result": result})
        assert slim["_internals"] == {"result": result}
        assert "prices" not in slim["_internals"]

    def test_works_with_typed_responses(self):
        """Service responses are dataclasses with dict-style access."""
        from services.responses import BacktestInternals, BacktestResponse

        resp = BacktestResponse(
            strategy="rsi", data_path="x.csv", params={}, summary="s",
            metrics={"sharpe": 0.5},
            internals=BacktestInternals(result="R", prices="HEAVY", signals="HEAVY"),
        )
        slim = slim_output(resp, {"result": "R"})
        assert slim["strategy"] == "rsi"
        assert slim["_internals"] == {"result": "R"}


class TestWalkForwardRegimeGuard:
    def test_regime_breakdown_empty_without_df(self):
        from engine.walkforward import WalkForwardResult

        idx = pd.date_range("2024-01-01", periods=5, freq="D")
        wf = WalkForwardResult(
            equity_curve=pd.Series(10_000.0, index=idx),
            trades=pd.DataFrame(),
            metrics={},
            windows=[],
            segment_results=[],
            _df_for_regimes=None,
        )
        assert wf.regime_breakdown == {}


class TestPreferences:
    def test_save_skips_unchanged(self, tmp_path, monkeypatch):
        import ui.preferences as prefs_mod

        pref_file = tmp_path / "prefs.json"
        monkeypatch.setattr(prefs_mod, "_PREFS_PATH", pref_file)
        monkeypatch.setattr(prefs_mod, "_last_saved", None)

        ctx = {"strategy_name": "rsi", "capital": 5_000, "commission": 0.05}
        prefs_mod.save_preferences(ctx)
        assert pref_file.exists()
        first_mtime = pref_file.stat().st_mtime_ns

        pref_file.write_text(pref_file.read_text())  # normalize baseline
        baseline = pref_file.stat().st_mtime_ns

        prefs_mod.save_preferences(ctx)  # identical → no write
        assert pref_file.stat().st_mtime_ns == baseline

        prefs_mod.save_preferences({**ctx, "capital": 9_999})  # changed → write
        loaded = prefs_mod.load_preferences()
        assert loaded["capital"] == 9_999
        assert first_mtime  # silence unused warning

    def test_load_missing_returns_empty(self, tmp_path, monkeypatch):
        import ui.preferences as prefs_mod

        monkeypatch.setattr(prefs_mod, "_PREFS_PATH", tmp_path / "nope.json")
        assert prefs_mod.load_preferences() == {}
