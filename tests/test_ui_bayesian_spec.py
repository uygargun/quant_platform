"""B10a / G-03 (review): the Bayesian page's stop-loss / take-profit specs are
entered in percent and must reach the optimizer as fractions, as float
ranges or float categorical lists.

Syntax (N-10, user decision 2026-12-21: the parser follows the caption):
"lo,hi" (optionally ",float") = range; "lo,hi,step=S" = stepped range;
one value or 3+ values = list of discrete choices."""
from __future__ import annotations

import pytest

from ui.pages.bayesian import _pct_spec


@pytest.mark.parametrize("raw,expected", [
    ("0.5,10.0,float", (0.005, 0.10, "float")),
    ("1,10", (0.01, 0.10, "float")),                 # was (0.01, 0.1) int range -> always 0
    ("2,5", (0.02, 0.05, "float")),
    ("1,5,step=0.5", (0.01, 0.05, 0.005, "float")),   # explicit stepped range
    ("1,2,3", [0.01, 0.02, 0.03]),                  # was int step 0 -> Optuna error
    ("1,2,3,5", [0.01, 0.02, 0.03, 0.05]),          # was [1, 2, 3, 5]: stops of 100-500 %
    ("1.5,2.5,3.5,5.0", [0.015, 0.025, 0.035, 0.05]),
    ("5", [0.05]),                                   # one value = one fixed choice (docs)
])
def test_percent_specs_become_fractions(raw, expected):
    got = _pct_spec(raw)
    if isinstance(expected, list):
        assert isinstance(got, list) and got == pytest.approx(expected)
    else:
        assert isinstance(got, tuple) and got[-1] == "float"
        assert list(got[:-1]) == pytest.approx(list(expected[:-1]))


@pytest.mark.parametrize("raw", ["", "a,b", "0,10", "-1,5", "10,1", "1,5,step=-1",
                                 "1,2,0", "1,5,0.5,float", "nan,5", "0.5,inf",
                                 "1,5,step=3", "1,5,step=10", "1,1,2"])
def test_invalid_percent_specs_raise(raw):
    """No silent fallback (the generic parser turned "" into [0]): a stop
    must be a positive percentage range lo < hi, or a list of positive
    values."""
    with pytest.raises(ValueError):
        _pct_spec(raw)


def test_specs_are_accepted_by_the_optimizer():
    """Every produced spec is valid for BayesianOptimizer._suggest_params."""
    import optuna

    from engine.bayesian_optimizer import BayesianOptimizer
    for raw in ("1,10", "1,5,step=0.5", "1,2,3", "1,2,3,5"):
        study = optuna.create_study()
        trial = study.ask()
        opt = BayesianOptimizer.__new__(BayesianOptimizer)
        opt.param_space = {"stop_loss_pct": _pct_spec(raw)}
        v = opt._suggest_params(trial)["stop_loss_pct"]
        assert 0 < v <= 0.10


# ── N-10: the generic parameter spec parser follows the page caption ──

from ui.pages.bayesian import _parse_param_spec  # noqa: E402


@pytest.mark.parametrize("raw,force_float,expected", [
    ("5,30", False, (5, 30)),                          # int range
    ("5,30", True, (5.0, 30.0, "float")),             # float ticked
    ("0.1,2.0,float", False, (0.1, 2.0, "float")),    # explicit float range
    ("0.5,2.5", False, (0.5, 2.5, "float")),          # decimals -> float range
    ("5,30,step=5", False, (5, 30, 5)),               # explicit stepped int range
    ("0.1,2.0,step=0.1,float", False, (0.1, 2.0, 0.1, "float")),
    ("5,30,step=5", True, (5.0, 30.0, 5.0, "float")),
    ("1,2,3", False, [1, 2, 3]),                      # was (1, 2, 3): low/high/step
    ("5,30,10", False, [5, 30, 10]),                  # was a stepped range
    ("1,2,3", True, [1.0, 2.0, 3.0]),                 # was (1.0, 2.0, 3.0, "float")
    ("0.1,0.2,0.3", False, [0.1, 0.2, 0.3]),          # was a stepped float range
    ("20", False, [20]),                              # single value: fixed choice
    ("a,b,c", False, ["a", "b", "c"]),
    ("continuous, binary", False, ["continuous", "binary"]),
])
def test_spec_grammar(raw, force_float, expected):
    got = _parse_param_spec(raw, force_float=force_float)
    assert type(got) is type(expected)
    if isinstance(expected, list):
        assert got == pytest.approx(expected) if all(
            isinstance(v, (int, float)) for v in expected) else got == expected
    else:
        assert got[:-1] == pytest.approx(expected[:-1]) if expected[-1] == "float" \
            else got == pytest.approx(expected)
        assert (got[-1] == "float") == (expected[-1] == "float")


@pytest.mark.parametrize("raw", [
    "", " , ",                       # empty (old: silently [0])
    "1,2,3,float",                   # "float" needs exactly two bounds (old: (1,2,3,'float'))
    "5,30,step=5,7",                 # step= only with exactly two bounds
    "30,5", "5,5",                   # lo >= hi
    "5,30,step=0", "5,30,step=-1",   # step > 0
    "5,30,step=x",
    "a,b,float",
    "nan,inf", "5,30,step=nan", "-inf,5",          # non-finite numbers
    "5,30,step=2", "0.1,1.0,step=0.25", "5,30,step=40",   # step must divide hi - lo
    "5,5,5", "1,1,2", "a,a", "5,30,5",             # duplicate choices skew sampling
])
def test_spec_grammar_errors(raw):
    with pytest.raises(ValueError):
        _parse_param_spec(raw)


def test_every_page_default_is_a_valid_optimizer_space():
    """Every default the page puts in the text boxes (built-in strategies and
    every indicator-combo parameter of the pool) parses and is accepted by
    BayesianOptimizer._suggest_params; stepped/choice/range results sample
    inside their spec."""
    import optuna

    from engine.bayesian_optimizer import BayesianOptimizer
    from indicators import build_pool
    from strategy.indicator_combo import IndicatorComboStrategy
    from ui.pages import bayesian as page

    defaults = {}
    for strat, space in page._DEFAULT_SPACES.items():
        defaults.update({f"{strat}.{k}": v for k, v in space.items()})
    for k, vals in IndicatorComboStrategy.build_param_space(build_pool()).items():
        defaults[k] = ("0.1,2.0,float" if k.startswith("w__")
                       else f"{min(vals)},{max(vals)}" if len(vals) > 1 else str(vals[0]))
    assert len(defaults) > 20
    opt = BayesianOptimizer.__new__(BayesianOptimizer)
    opt.param_space = {k: page._parse_param_spec(v, force_float=v.endswith(",float"))
                       for k, v in defaults.items()}
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(20):
        opt._suggest_params(study.ask())
