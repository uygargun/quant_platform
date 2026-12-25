"""N-12 guard: single-asset ``Backtester.run`` rejects an unenforceable leverage cap.

Definition. Single-asset sizing (``RiskManager.adjust``) clips the weight to
``[-max_position_weight, max_position_weight]`` only; ``max_leverage`` is
applied solely in ``adjust_multi`` (``run_multi``). With one asset the gross
leverage is |w|, so ``max_leverage`` would bind exactly when
``max_leverage < max_position_weight``. In that case a single-asset run used
to ignore the cap silently (max_position_weight 2.0 with max_leverage 0.5 or
5.0 gave identical equity).

Why. A risk limit the user set but the engine does not enforce is worse than
an error. ``Backtester.run`` therefore raises ``ValueError`` iff
``max_leverage < max_position_weight``, before any state is prepared, on both
the Numba and the Python path. Equality and greater are allowed (the cap can
never bind, so results are unchanged), and ``run_multi`` is untouched.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import BacktestConfig
from engine._numba_core import HAS_NUMBA
from engine.backtest import Backtester
from engine.costs import ZeroCost
from engine.risk import RiskManager


def _df(closes):
    closes = np.asarray(closes, dtype=float)
    idx = pd.date_range("2024-01-01", periods=len(closes), freq="1D")
    return pd.DataFrame({"open": closes, "high": closes, "low": closes,
                         "close": closes, "volume": np.full(len(closes), 1000.0)}, index=idx)


def _sig(values, index):
    return pd.DataFrame({"signal": np.asarray(values, dtype=float)}, index=index)


_CLOSES = [100.0, 100.0, 110.0, 110.0, 110.0]
_SIGNALS = [1.0, 1.0, 1.0, 0.0, 0.0]


def _run(rm, **cfg_kw):
    df = _df(_CLOSES)
    cfg = BacktestConfig(initial_capital=10_000, cost_model=ZeroCost(), risk_manager=rm, **cfg_kw)
    return Backtester(cfg).run(df, _sig(_SIGNALS, df.index))


def test_raises_on_numba_eligible_config():
    rm = RiskManager(max_position_weight=2.0, max_leverage=0.5)
    cfg = BacktestConfig(cost_model=ZeroCost(), risk_manager=rm)
    if HAS_NUMBA:
        assert Backtester(cfg)._can_use_numba()   # precondition: Numba path
    with pytest.raises(ValueError, match="N-12"):
        _run(rm)


def test_raises_on_python_path_config():
    rm = RiskManager(max_position_weight=2.0, max_leverage=0.5)
    cfg = BacktestConfig(cost_model=ZeroCost(), risk_manager=rm, stop_loss_pct=0.05)
    assert not Backtester(cfg)._can_use_numba()   # precondition: Python path
    with pytest.raises(ValueError, match="N-12"):
        _run(rm, stop_loss_pct=0.05)


def test_message_content():
    with pytest.raises(ValueError) as exc:
        _run(RiskManager(max_position_weight=2.0, max_leverage=0.5))
    msg = str(exc.value)
    assert "N-12" in msg
    assert "0.5" in msg and "2.0" in msg
    assert "max_leverage" in msg and "single-asset" in msg
    assert ("set max_position_weight <= max_leverage, "
            "or use BacktestConfig.max_gross_leverage") in msg


@pytest.mark.parametrize("lev", [1.5, 5.0])   # equal, greater
def test_no_raise_at_equality_or_greater(lev):
    result = _run(RiskManager(max_position_weight=1.5, max_leverage=lev))
    assert len(result.equity_curve) == len(_CLOSES)


def test_defaults_do_not_raise():
    rm = RiskManager()
    assert (rm.max_position_weight, rm.max_leverage) == (1.0, 2.0)
    _run(rm)


def test_run_multi_unchanged():
    """run_multi enforces max_leverage itself, so a binding cap is allowed."""
    a, b = _df(_CLOSES), _df([50.0, 50.0, 45.0, 45.0, 45.0])
    cfg = BacktestConfig(initial_capital=10_000, cost_model=ZeroCost(),
                         risk_manager=RiskManager(max_position_weight=2.0, max_leverage=0.5))
    signals = {"A": _sig(_SIGNALS, a.index), "B": _sig(_SIGNALS, b.index)}
    result = Backtester(cfg).run_multi({"A": a, "B": b}, signals)
    assert len(result.equity_curve) == len(_CLOSES)


def test_non_violating_config_equity_is_hand_derived():
    """Weight 1.0 (signal 1, cap 1.0): the bar-0 signal fills at open 1 = 100,
    i.e. 100 units of 10,000; marked at close 110 on bars 2-3, the bar-3 exit
    signal fills at open 4 = 110. Equity = [10000, 10000, 11000, 11000, 11000].
    The non-binding leverage (1.0 == cap, or 5.0) gives byte-identical equity."""
    expected = np.array([10_000.0, 10_000.0, 11_000.0, 11_000.0, 11_000.0])
    eq_equal = _run(RiskManager(max_position_weight=1.0, max_leverage=1.0)).equity_curve.values
    eq_greater = _run(RiskManager(max_position_weight=1.0, max_leverage=5.0)).equity_curve.values
    np.testing.assert_allclose(eq_equal, expected, rtol=0, atol=1e-9)
    assert eq_equal.tobytes() == eq_greater.tobytes()
