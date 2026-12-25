"""EX-1 (user decision 2026-12-25, option C): backward compatibility of the
engine execution-model names.

HEAD 92fc651 exported five descriptors from ``engine`` (engine/execution.py):
``ExecutionModel(name="next_open", params={})`` and four subclasses whose
constructors only set ``(name, params)``. None changed any fill; the engine
implements next-open fills only.

Contract pinned here:
- ``engine.ExecutionModel`` is the canonical ``models.institutional.ExecutionModel``.
- ``from engine import *`` works (every ``__all__`` name exists).
- The four legacy subclasses keep their HEAD constructor signatures and
  ``(name, params)`` values, are instances of the canonical class, and emit a
  DeprecationWarning when constructed, never on import.
- The service guard accepts next-open and rejects the three unimplemented
  models with a ValueError before the dataset is loaded; the API maps that
  ValueError to HTTP 422 on all five run endpoints.
"""
from __future__ import annotations

import importlib
import inspect
import os
import subprocess
import sys
import warnings

import pytest
from starlette.testclient import TestClient

import engine
from api.app import app
from models.institutional import ExecutionModel
from services import STRATEGIES, BacktestRequest, BacktestService, ResearchConfig, ResearchService
from services.config_builder import ensure_supported_execution_model

ROOT = os.path.join(os.path.dirname(__file__), "..")
SAMPLE = os.path.join(ROOT, "data", "sample.csv")
# Inside the API data root (A-30) but absent: a 422 rather than a 404 shows the
# request was rejected before the dataset was loaded.
MISSING = "data/__ex1_missing__.csv"

# (name, HEAD signature defaults, args, expected name, expected params)
LEGACY = [
    ("NextOpenExecution", {}, (), "next_open", {}),
    ("SpreadExecution", {"spread_bps": 0.0}, (3.0,), "spread", {"spread_bps": 3.0}),
    ("VolumeParticipationExecution", {"participation": 0.02}, (0.1,),
     "volume_participation", {"participation": 0.1}),
    ("ImpactExecution", {"sigma": 0.05}, (0.2,), "impact", {"sigma": 0.2}),
]
UNSUPPORTED = ["SpreadExecution", "VolumeParticipationExecution", "ImpactExecution"]
FIVE = {"ExecutionModel", "NextOpenExecution", "SpreadExecution",
        "VolumeParticipationExecution", "ImpactExecution"}

API_ENDPOINTS = [
    ("/backtest", {"strategy_name": "sma_cross", "params": {"fast": 3, "slow": 5}}),
    ("/optimize", {"strategy_name": "sma_cross", "param_grid": {"fast": [3], "slow": [5]}}),
    ("/optimize/bayesian", {"strategy_name": "sma_cross", "param_space": {"fast": [3, 5]}}),
    ("/montecarlo", {"strategy_name": "sma_cross", "params": {"fast": 3, "slow": 5}}),
    ("/research", {"trials": 1}),
]
API_UNSUPPORTED = [
    {"name": "spread", "params": {"spread_bps": 3.0}},
    {"name": "volume_participation", "params": {"participation": 0.1}},
    {"name": "impact", "params": {"sigma": 0.2}},
    {"name": "next_open", "params": {"spread_bps": 2.0}},   # non-empty params
]


def _legacy():
    """Imported inside each test, so a missing module is a test failure."""
    return importlib.import_module("engine.execution")


def _rejected(name: str) -> str:
    """The stable start of the guard's ValueError message."""
    return (f"execution_model {name!r} is not supported: "
            "the engine only implements next-open fills.")


def _quiet(cls, *args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return cls(*args)


@pytest.fixture
def client():
    return TestClient(app)


# -- identity and exports -------------------------------------------------------

def test_engine_execution_model_is_the_canonical_class():
    assert engine.ExecutionModel is ExecutionModel
    assert _legacy().ExecutionModel is ExecutionModel


def test_all_five_names_are_exported_consistently():
    legacy = _legacy()
    assert set(engine.__all__) >= FIVE
    assert set(legacy.__all__) == FIVE
    for name in FIVE:
        assert getattr(engine, name) is getattr(legacy, name)


def test_star_import_of_engine_works():
    ns: dict = {}
    exec("from engine import *", ns)
    assert all(name in ns for name in engine.__all__)


# -- legacy constructors, values and warnings -----------------------------------

@pytest.mark.parametrize("name, defaults, args, exp_name, exp_params", LEGACY)
def test_legacy_signature_and_values(name, defaults, args, exp_name, exp_params):
    cls = getattr(_legacy(), name)
    params = inspect.signature(cls).parameters
    assert {p: v.default for p, v in params.items()} == defaults
    em = _quiet(cls, *args)
    assert isinstance(em, ExecutionModel)
    assert (em.name, em.params) == (exp_name, exp_params)
    assert _quiet(cls).params == defaults          # defaults are the HEAD defaults


@pytest.mark.parametrize("name", [row[0] for row in LEGACY])
def test_legacy_construction_warns(name):
    cls = getattr(_legacy(), name)
    with pytest.warns(DeprecationWarning, match=rf"engine\.{name} is deprecated"):
        cls()


def test_import_and_canonical_class_do_not_warn():
    """In a fresh interpreter, importing the package and module and building
    the canonical class emit no deprecation warning from these names."""
    code = (
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as rec:\n"
        "    warnings.simplefilter('always')\n"
        "    import engine, engine.execution\n"
        "    engine.ExecutionModel()\n"
        "print(sum('is deprecated and will be removed' in str(w.message) for w in rec))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "0"


# -- service guard ----------------------------------------------------------------

def test_guard_accepts_next_open():
    ensure_supported_execution_model(_quiet(_legacy().NextOpenExecution))
    ensure_supported_execution_model(engine.ExecutionModel())


@pytest.mark.parametrize("name", UNSUPPORTED)
def test_guard_rejects_unimplemented_legacy_models(name):
    em = _quiet(getattr(_legacy(), name))
    with pytest.raises(ValueError) as exc:
        ensure_supported_execution_model(em)
    assert str(exc.value).startswith(_rejected(em.name))


@pytest.mark.parametrize("name", UNSUPPORTED)
def test_backtest_service_rejects_before_loading_data(name):
    """The full message is pinned here once; elsewhere only its stable start."""
    em = _quiet(getattr(_legacy(), name))
    assert not os.path.exists(MISSING)
    req = BacktestRequest(strategy_name="sma_cross", data_path=MISSING, execution_model=em)
    with pytest.raises(ValueError) as exc:            # not FileNotFoundError
        BacktestService(STRATEGIES).run(req)
    assert str(exc.value) == (
        f"execution_model {em.name!r} is not supported: the engine only implements "
        "next-open fills. Omit execution_model, or express costs via "
        "cost_model_type instead.")


def test_research_service_rejects_before_loading_data():
    em = _quiet(_legacy().ImpactExecution)
    assert not os.path.exists(MISSING)
    with pytest.raises(ValueError) as exc:
        ResearchService().run(ResearchConfig(data_path=MISSING, execution_model=em))
    assert str(exc.value).startswith(_rejected("impact"))


# -- API ----------------------------------------------------------------------------

@pytest.mark.parametrize("endpoint, body", API_ENDPOINTS)
@pytest.mark.parametrize("em", API_UNSUPPORTED, ids=lambda e: e["name"])
def test_api_rejects_unsupported_execution_model_with_422(client, endpoint, body, em):
    assert not os.path.exists(MISSING)
    r = client.post(endpoint, json={**body, "data_path": MISSING, "execution_model": em})
    assert r.status_code == 422
    assert r.json()["detail"].startswith(_rejected(em["name"]))


def test_api_accepts_explicit_next_open(client):
    r = client.post("/backtest", json={
        "strategy_name": "sma_cross", "data_path": SAMPLE, "params": {"fast": 3, "slow": 5},
        "execution_model": {"name": "next_open", "params": {}}})
    assert r.status_code == 200
