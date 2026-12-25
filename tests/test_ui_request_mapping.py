"""G-03 (batch B10a): trace sidebar widgets -> ctx -> service request ->
BacktestConfig, with units, using Streamlit's AppTest on the real sidebar.

Preference loading is stubbed to {} (pytest monkeypatch, restored after each
test), so the user's .streamlit_prefs.json is neither read nor written
(saving lives in ui/app.py, which is not run here).
"""
from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _sidebar_app():
    import streamlit as st

    from ui.sidebar import render
    st.session_state["ctx"] = render()


@pytest.fixture
def app(monkeypatch):
    # AppTest runs the script in this process: stub preference loading here,
    # where pytest restores it after the test.
    from streamlit.testing.v1 import AppTest

    import ui.preferences as prefs
    monkeypatch.setattr(prefs, "load_preferences", lambda: {})
    at = AppTest.from_function(_sidebar_app, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def _num(at, label):
    return next(w for w in at.sidebar.number_input if w.label == label)


def _box(at, label):
    return next(w for w in at.sidebar.checkbox if w.label == label)


def test_widget_units_reach_the_backtest_config(app):
    """Percent widgets: Commission 0.1 % -> ctx 0.1 (percent) -> 10 bps;
    Slippage 0.03 % -> 3 bps; Stop-Loss 2.5 % -> 0.025; Take-Profit 4 % ->
    0.04; Risk-free 3 % -> 0.03; Volume limit 5 % -> 0.05; Capital 25,000;
    Periods/Year 365."""
    from services import STRATEGIES, BacktestRequest
    from services.backtest_service import BacktestService
    at = app
    _num(at, "Commission (%)").set_value(0.1)
    _num(at, "Slippage (%)").set_value(0.03)
    _num(at, "Capital ($)").set_value(25_000)
    _box(at, "Enable Stop-Loss").check()
    _box(at, "Enable Take-Profit").check()
    at.run()
    _num(at, "Stop-Loss (%)").set_value(2.5)
    _num(at, "Take-Profit (%)").set_value(4.0)
    _num(at, "Risk-Free Rate (%)").set_value(3.0)
    _num(at, "Periods/Year (0 = auto)").set_value(365)
    vol = [w for w in at.sidebar.checkbox if w.label == "Volume Limit"]
    if vol and not vol[0].disabled:
        vol[0].check()
        at.run()
        _num(at, "Max % of Bar Volume").set_value(5.0)
    at.run()
    assert not at.exception, at.exception
    ctx = at.session_state["ctx"]
    assert ctx["commission"] == pytest.approx(0.1) and ctx["slippage"] == pytest.approx(0.03)
    assert ctx["stop_loss_pct"] == pytest.approx(0.025)
    assert ctx["take_profit_pct"] == pytest.approx(0.04)
    assert ctx["risk_free_rate"] == pytest.approx(0.03)
    assert ctx["capital"] == 25_000 and ctx["periods_per_year"] == 365

    # The backtest page's request (same field mapping), then the service's config.
    fields = {f.name for f in dataclasses.fields(BacktestRequest)}
    req = BacktestRequest(**{k: v for k, v in ctx.items() if k in fields})
    _, cfg, _ = BacktestService(STRATEGIES)._prepare(req, ctx.get("strategy_overrides"))
    assert cfg.commission_bps == pytest.approx(10.0) and cfg.slippage_bps == pytest.approx(3.0)
    assert cfg.stop_loss_pct == pytest.approx(0.025)
    assert cfg.take_profit_pct == pytest.approx(0.04)
    assert cfg.risk_free_rate == pytest.approx(0.03)
    assert cfg.initial_capital == 25_000 and cfg.periods_per_year == 365
    if vol and not vol[0].disabled:
        assert ctx["volume_limit"] == pytest.approx(0.05)
        assert cfg.volume_limit == pytest.approx(0.05)


def test_risk_manager_widgets_are_fractions(app):
    """Target Vol 12 % -> 0.12; DD level 20 % / 35 % -> 0.20 / 0.35."""
    at = app
    _box(at, "Enable Risk Manager").check()
    at.run()
    _box(at, "Volatility Targeting").check()
    _box(at, "Drawdown Control").check()
    at.run()
    _num(at, "Target Vol (%)").set_value(12.0)
    _num(at, "DD Level 1 (%)").set_value(20.0)
    _num(at, "DD Level 2 (%)").set_value(35.0)
    at.run()
    rm = at.session_state["ctx"]["risk_manager_params"]
    assert rm["vol_target"] == pytest.approx(0.12)
    assert [t for t, _ in rm["dd_thresholds"]] == pytest.approx([0.20, 0.35])


def test_every_page_passes_every_sidebar_field_it_accepts():
    """Static trace of each page's request call: every request field that
    the sidebar ctx provides is passed, and from the ctx key of the same
    name. Deliberate exceptions are listed.

    Limitation: this checks field names only. Page-level conversions of
    page-local inputs (e.g. the Bayesian page's percent SL/TP specs,
    tests/test_ui_bayesian_spec.py) need their own tests."""
    import services.requests as rq
    side = ast.parse((ROOT / "ui/sidebar.py").read_text())
    ctx_keys = set()
    for node in ast.walk(side):
        if isinstance(node, ast.Dict):
            keys = {k.value for k in node.keys if isinstance(k, ast.Constant)}
            if {"strategy_name", "data_path"} <= keys:
                ctx_keys |= keys
    allowed = {   # page -> fields deliberately not taken from ctx
        "comparison": {"strategy_name", "params", "compute_regimes"},   # each strategy, defaults
        "optimization": {"strategy_name"}, "bayesian": {"strategy_name"},
        "walkforward": {"strategy_name"},                                # page-level selector
    }
    seen = 0
    for page in ("backtest", "comparison", "montecarlo", "optimization", "bayesian",
                 "walkforward", "research"):
        tree = ast.parse((ROOT / f"ui/pages/{page}.py").read_text())
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and hasattr(node.func, "id")):
                continue
            cls = getattr(rq, node.func.id, None)
            if cls is None or not dataclasses.is_dataclass(cls):
                continue
            seen += 1
            passed = {k.arg: ast.unparse(k.value) for k in node.keywords}
            fields = {f.name for f in dataclasses.fields(cls)}
            assert not (fields & ctx_keys) - set(passed), (page, (fields & ctx_keys) - set(passed))
            for k, v in passed.items():
                if k in ctx_keys and k not in allowed.get(page, set()):
                    assert v in (f"ctx['{k}']", f'ctx["{k}"]'), (page, k, v)
    assert seen == 7


def test_preset_load_is_disabled_not_a_false_success(monkeypatch, tmp_path):
    """N-09 (user decision 2026-12-21): with a saved preset, the Load button
    is disabled and no "Loaded preset" message can appear (old: Load
    discarded the preset and said it was loaded)."""
    import json

    from streamlit.testing.v1 import AppTest

    import ui.preferences as prefs
    import ui.presets as presets
    monkeypatch.setattr(prefs, "load_preferences", lambda: {})
    monkeypatch.setattr(presets, "_PRESETS_DIR", tmp_path)
    monkeypatch.setattr(presets, "_PRESETS_ABS", str(tmp_path))
    (tmp_path / "mine.json").write_text(json.dumps({"strategy_name": "rsi", "capital": 55555}))
    at = AppTest.from_function(_sidebar_app, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    load = [b for b in at.sidebar.button if b.key == "btn_load_preset"]
    assert load and load[0].disabled
    assert not any("Loaded preset" in str(m.value) for m in at.sidebar.info)
    assert at.session_state["ctx"]["capital"] != 55555
