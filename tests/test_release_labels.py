"""Release labels (R1): informational notices for known limitations.

C-07 (uncalibrated approval/robustness verdicts), E-03 (walk-forward has no
purging, only an embargo) and N-14 (research-mode correlation screen sees
OOS-fold prices) must be shown wherever a verdict could be mistaken for a
validated conclusion. The notices are purely additive: no verdict, reason,
score or number may change.
"""
import copy
import hashlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

PYTHON = sys.executable
MAIN = os.path.join(ROOT, "main.py")
SAMPLE = os.path.join(ROOT, "data", "sample.csv")
SAMPLE_2K = os.path.join(ROOT, "data", "sample_2k.csv")

OPENAPI_BASELINE = "65fc7bc02db155d50d6d202af4a7ed25fa1ec0fbc02eaac989c13edaf31ca7a2"

TINY_RESEARCH = {"trials": 2, "top_k": 1, "holdout": 0, "max_grid": 4, "seed": 42}


def _notices():
    import engine.notices as n
    return n


def _run_cli(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [PYTHON, MAIN, *args],
        capture_output=True, text=True, timeout=120, cwd=ROOT,
    )


# ─── engine/notices.py ───────────────────────────────────────────────

class TestNoticesModule:
    def test_ids_and_texts(self):
        n = _notices()
        assert n.C07 == "C-07" and n.E03 == "E-03" and n.N14 == "N-14"
        assert set(n.NOTICE_TEXTS) == {"C-07", "E-03", "N-14"}
        assert "Uncalibrated" in n.NOTICE_TEXTS["C-07"]
        assert "APPROVED/REVIEW/REJECTED" in n.NOTICE_TEXTS["C-07"]
        assert "(C-07)" in n.NOTICE_TEXTS["C-07"]
        assert "purging" in n.NOTICE_TEXTS["E-03"]
        assert "embargo" in n.NOTICE_TEXTS["E-03"]
        assert "(E-03)" in n.NOTICE_TEXTS["E-03"]
        assert "out-of-sample" in n.NOTICE_TEXTS["N-14"]
        assert "(N-14, R4)" in n.NOTICE_TEXTS["N-14"]

    def test_helper_returns_id_text_dicts(self):
        n = _notices()
        out = n.research_notices(n.C07, n.E03, n.N14)
        assert out == [{"id": i, "text": n.NOTICE_TEXTS[i]}
                       for i in ("C-07", "E-03", "N-14")]
        assert [d["id"] for d in n.research_notices(*n.BACKTEST_NOTICE_IDS)] == ["C-07"]
        assert [d["id"] for d in n.research_notices(*n.RESEARCH_NOTICE_IDS)] == [
            "C-07", "E-03", "N-14"]
        assert [d["id"] for d in n.research_notices(*n.WALKFORWARD_NOTICE_IDS)] == ["E-03"]
        # fresh list each call (callers may mutate)
        a = n.research_notices(n.C07)
        a[0]["text"] = "x"
        assert n.research_notices(n.C07)[0]["text"] == n.NOTICE_TEXTS["C-07"]

    def test_unknown_id_raises(self):
        with pytest.raises(KeyError):
            _notices().research_notices("Z-99")


# ─── CLI ─────────────────────────────────────────────────────────────

class TestCLI:
    def test_run_validate_prints_c07(self):
        n = _notices()
        r = _run_cli("run", "sma_cross", SAMPLE, "--param", "fast=3",
                     "--param", "slow=5", "--validate")
        assert r.returncode == 0, r.stderr
        assert n.NOTICE_TEXTS["C-07"] in r.stdout
        assert n.NOTICE_TEXTS["E-03"] not in r.stdout
        # notice comes after the validation summary
        assert r.stdout.index(n.NOTICE_TEXTS["C-07"]) > r.stdout.index("Total Return")

    def test_run_without_validate_has_no_notice(self):
        n = _notices()
        r = _run_cli("run", "sma_cross", SAMPLE, "--param", "fast=3", "--param", "slow=5")
        assert r.returncode == 0, r.stderr
        assert n.NOTICE_TEXTS["C-07"] not in r.stdout

    def test_run_validate_json_still_parses(self):
        n = _notices()
        r = _run_cli("run", "sma_cross", SAMPLE, "--param", "fast=3",
                     "--param", "slow=5", "--validate", "--json")
        assert r.returncode == 0, r.stderr
        start = r.stdout.index("\n{")
        payload = json.loads(r.stdout[start:])
        assert "research_notices" not in json.dumps(payload)
        assert n.NOTICE_TEXTS["C-07"] in r.stdout[:start]

    def test_research_prints_all_three_once(self):
        n = _notices()
        r = _run_cli("research", SAMPLE_2K, "--trials", "2", "--top-k", "1",
                     "--holdout", "0", "--max-grid", "4", "--seed", "42")
        assert r.returncode == 0, r.stderr
        for i in ("C-07", "E-03", "N-14"):
            assert r.stdout.count(n.NOTICE_TEXTS[i]) == 1, i


# ─── API ─────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    from starlette.testclient import TestClient

    from api.app import app
    return TestClient(app)


_BT = {"strategy_name": "sma_cross", "data_path": SAMPLE, "params": {"fast": 3, "slow": 5}}


class TestAPI:
    def test_backtest_with_validation_has_c07(self, client):
        n = _notices()
        r = client.post("/backtest", json={**_BT, "validate": True})
        assert r.status_code == 200
        notices = r.json()["validation_report"]["research_notices"]
        assert notices == n.research_notices(n.C07)

    def test_backtest_without_validation_has_none(self, client):
        r = client.post("/backtest", json=_BT)
        assert r.status_code == 200
        vr = r.json().get("validation_report")
        assert vr is None or "research_notices" not in vr
        assert "research_notices" not in json.dumps(r.json())

    def test_research_has_all_three(self, client):
        n = _notices()
        r = client.post("/research", json={"data_path": SAMPLE_2K, **TINY_RESEARCH})
        assert r.status_code == 200
        vr = r.json()["validation_report"]
        assert isinstance(vr, dict)
        assert [d["id"] for d in vr["research_notices"]] == ["C-07", "E-03", "N-14"]
        assert vr["research_notices"] == n.research_notices(n.C07, n.E03, n.N14)

    def test_openapi_hash_unchanged(self):
        from api.app import app
        h = hashlib.sha256(
            json.dumps(app.openapi(), sort_keys=True).encode()).hexdigest()
        assert h == OPENAPI_BASELINE


class TestDecisionsUnchanged:
    """Notices are additive: API output minus research_notices == service output."""

    def test_backtest_decision_reasons_confidence_identical(self, client):
        from services import STRATEGIES, BacktestRequest, BacktestService

        svc_out = BacktestService(STRATEGIES).run(BacktestRequest(
            strategy_name="sma_cross", data_path=SAMPLE,
            params={"fast": 3, "slow": 5}, validate=True,
        ))
        svc = svc_out.to_dict()
        svc_json = json.loads(json.dumps(svc, default=str))

        r = client.post("/backtest", json={**_BT, "validate": True})
        assert r.status_code == 200
        api = r.json()
        vr = copy.deepcopy(api["validation_report"])
        vr.pop("research_notices")

        for k in ("decision", "confidence", "reasons"):
            assert api["validation"][k] == svc_json["validation"][k]
            assert vr[k] == svc_json["validation_report"][k]
        assert vr == svc_json["validation_report"]
        assert api["validation_summary"] == svc_json["validation_summary"]
        # the service's own objects were not mutated by the API layer
        assert "research_notices" not in svc_out["validation_report"]
        assert "research_notices" not in svc_out["metrics"]["validation"]

    def test_api_does_not_mutate_service_response(self):
        from api.app import _with_notices

        vr = {"decision": "REVIEW", "confidence": 0.5, "reasons": ["~ x"]}
        out = {"validation_report": vr}
        new = _with_notices(out, ("C-07",))
        assert "research_notices" not in vr
        assert new["validation_report"]["decision"] == "REVIEW"
        assert new["validation_report"]["reasons"] == ["~ x"]


# ─── UI ──────────────────────────────────────────────────────────────

def _ui_approval_script():
    from ui.components import show_approval_reasons
    show_approval_reasons({"decision": "REVIEW", "confidence": 0.5,
                           "reasons": ["+ good", "- bad"]})


def _ui_research_script():
    from ui.pages.research import render_research_results
    render_research_results({
        "total_trials": 2, "approved_count": 0, "selected_count": 0,
        "selected": [], "summary": "s",
    })


def _ui_wf_script():
    # Minimal out: only the notice at the top of the page is under test;
    # later chart calls may fail on the stub and are irrelevant here.
    from types import SimpleNamespace

    import pandas as pd

    from ui.pages.walkforward import render_wf_results
    render_wf_results({
        "_internals": {"wf_result": SimpleNamespace(
            segment_results=[], windows=[], equity_curve=pd.Series([1.0, 1.1]),
            trades=pd.DataFrame())},
        "target": "sharpe", "metrics": {"sharpe": 0.1, "total_return": 0.01},
        "is_oos_ratio": 0.5, "n_folds": 0, "strategy": "s",
    })


def _texts(at) -> str:
    parts = [c.value for c in at.caption] + [i.value for i in at.info]
    return "\n".join(str(p) for p in parts)


class TestUI:
    @pytest.fixture(autouse=True)
    def _restore_main_module(self):
        # Streamlit's ScriptRunner replaces sys.modules["__main__"] and never
        # restores it; later "spawn" children would re-run the temp script.
        original = sys.modules["__main__"]
        try:
            yield
        finally:
            sys.modules["__main__"] = original

    def test_show_approval_reasons_renders_c07(self):
        from streamlit.testing.v1 import AppTest
        n = _notices()
        at = AppTest.from_function(_ui_approval_script).run()
        assert not at.exception
        assert n.NOTICE_TEXTS["C-07"] in _texts(at)
        # reasons still rendered unchanged
        md = "\n".join(m.value for m in at.markdown)
        assert "+ good" in md and "- bad" in md

    def test_research_page_renders_all_three(self):
        from streamlit.testing.v1 import AppTest
        n = _notices()
        at = AppTest.from_function(_ui_research_script).run()
        assert not at.exception
        t = _texts(at)
        for i in ("C-07", "E-03", "N-14"):
            assert n.NOTICE_TEXTS[i] in t, i

    def test_walkforward_page_renders_e03(self):
        from streamlit.testing.v1 import AppTest
        n = _notices()
        at = AppTest.from_function(_ui_wf_script).run()
        assert n.NOTICE_TEXTS["E-03"] in _texts(at)


# ─── Chart badge ─────────────────────────────────────────────────────

class TestVisualizerBadge:
    def test_badge_contains_marker(self):
        import plotly.graph_objects as go

        from engine.visualizer import BacktestVisualizer
        n = _notices()
        fake = SimpleNamespace(_approval=SimpleNamespace(decision="APPROVED",
                                                         confidence=0.8))
        fig = go.Figure()
        BacktestVisualizer._add_approval_badge(fake, fig)
        text = fig.layout.annotations[0].text
        assert n.C07_BADGE_MARKER == "uncalibrated (C-07)"
        assert n.C07_BADGE_MARKER in text
        assert "APPROVED" in text and "Confidence: 80%" in text
