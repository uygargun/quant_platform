---
name: quant-verify
description: >-
  Verify financial and statistical correctness in this quant platform by
  deriving expected results independently, from definitions and hand-worked
  numbers. Use when writing, changing, reviewing or debugging any of these -
  backtest accounting or execution (fills, stops, costs, positions),
  performance and risk metrics, risk sizing, indicators and strategies,
  optimizers, walk-forward, Deflated Sharpe and other significance tests,
  Monte Carlo, data resampling and lineage. Also use when the user asks
  whether a number is right.
when_to_use: >-
  Triggers include edits under engine/, strategy/, indicators/, research/,
  data/research/, data/storage/, data/catalog/ or services/, and questions
  such as "is this Sharpe / drawdown / fill price correct", "is there
  look-ahead", or "why does walk-forward / DSR / Monte Carlo give X".
---

# Quant correctness verification

This platform has a holdings-based backtester (`engine/`), strategies and indicators, optimizers and validation (`engine/`, `research/`) and a Polars data lake (`data/`). Its test suite passes, yet an independent audit found critical errors in DSR, stop fills, resampling, walk-forward and Monte Carlo. **Passing tests, docstrings, README and CLAUDE.md are not evidence of correctness.** Some tests assert the wrong values.

## Non-negotiable protocol

Follow these steps before you claim any calculation is correct or incorrect.

1. **State the definition first.** Write the mathematical or financial definition you are checking against: the formula, units, timing convention and annualization. Get it from the relevant reference file below or from primary literature, never from the code under review.
2. **Derive the expected value by hand.** Build the smallest numerical example that exercises the behaviour, typically 3–10 bars of round numbers. Compute the expected result step by step in plain arithmetic, *before* running the code.
3. **Run the code on the same example** in the repo venv, always through the isolated runner. It blocks writes to the real lake, catalog and experiment store, and verifies that:
   ```bash
   source .venv/bin/activate
   python .claude/skills/quant-verify/scripts/safe_pytest.py --run <scratch_script.py>
   ```
   Keep scratch scripts outside the repo. Compare outputs to the hand derivation with an explicit tolerance.
4. **Check invariants and edge cases.** Use the invariants listed in the reference files: identities that must hold for *any* input, gap bars, zero volume, warm-up, NaN, ties, single-bar and empty inputs.
5. **For statistics, check calibration on a null.** A significance measure must be roughly uniform (or properly sized) on pure noise. Run [scripts/check_null_calibration.py](scripts/check_null_calibration.py) or an adapted version. A formula that "looks like the paper" is not verified until its null behaviour is.
6. **Classify the conclusion honestly:**
   - **Confirmed**: *you* reproduced it numerically in this session.
   - **Probable**: strong code evidence, not executed.
   - **Unverified**: say what would settle it.
   - **Previously recorded (not re-verified)**: it appears in [known-pitfalls](references/known-pitfalls.md) or an audit report, but you have not reproduced it now.

   A previously recorded finding is never evidence. Its numbers describe an older code state and must not be quoted as if you had just measured them. Re-run the reproduction before upgrading it to Confirmed. Never report a speculative issue as confirmed. Never call code correct because a test passes.

## Reference files (load only the one you need)

| Topic | File |
|---|---|
| Fills, timing, stops/TP, costs, position modes, cash/equity, multi-asset, risk sizing | [references/execution-and-accounting.md](references/execution-and-accounting.md) |
| Returns, Sharpe, Sortino, vol, drawdown, CAGR, alpha/beta, IR/TE, trade stats, annualization | [references/metrics.md](references/metrics.md) |
| DSR/PSR, multiple testing, permutation tests, walk-forward, embargo, holdout, Monte Carlo, approval logic | [references/validation-and-overfitting.md](references/validation-and-overfitting.md) |
| Look-ahead, resampling, timestamps/timezones, point-in-time lineage, reproducibility | [references/data-integrity.md](references/data-integrity.md) |
| Defect classes previously recorded in *this* codebase. Hypotheses to re-check; may be fixed; **never evidence** | [references/known-pitfalls.md](references/known-pitfalls.md) |

## Scripts (executed, not loaded)

**Never run bare `pytest` in this repo.** It writes to the real `storage/runs.db`, `storage/artifacts/` and `data/catalog.db`, even with `BACKTEST_NO_PERSIST=1`. Use the isolated runner for tests and for every script:

```bash
source .venv/bin/activate
S=${CLAUDE_SKILL_DIR}/scripts
python $S/safe_pytest.py tests/test_metrics.py -q          # tests, isolated
python $S/safe_pytest.py --run $S/check_causality.py
python $S/safe_pytest.py --run $S/check_engine_invariants.py
python $S/safe_pytest.py --run $S/check_null_calibration.py            # smoke test (40 runs)
python $S/safe_pytest.py --run $S/check_null_calibration.py --final    # 200 runs: required before any conclusion
python $S/validate_claude_config.py                                    # skills/agent config is valid
```

| Script | Purpose |
|---|---|
| `safe_pytest.py` | Isolation runner. It uses three layers. Exit 3 = isolation failure; exit 4 = refused (no sandbox). |
| `check_causality.py` | Look-ahead test. For indicators and strategies: is the signal at bar *t* unchanged when future bars are removed? |
| `check_engine_invariants.py` | Engine invariants. Results are FAIL (definitional invariant broken), CONTRACT (assumption about intended behaviour) or WARN (methodology flag). |
| `check_null_calibration.py` | DSR false-positive rate on random walks. It includes an independently implemented reference DSR as a positive control. |
| `validate_claude_config.py` | Validates `.claude/` skills and agents: YAML parse, documented keys only, typo detection, links, and hook/script paths. |

`safe_pytest.py` layers:
1. **Kernel write-deny.** Blocks writes under `data/` and `storage/` (macOS `sandbox-exec`).
2. **Redirection.** Points the catalog, lake and `RunStore` into a temp sandbox.
3. **Fingerprint and marker verification.** Proves the first two layers held.

The scripts discover indicators and strategies through `indicators.build_pool()` and `services.STRATEGIES`. If an API they use has changed, they fail with a clear message. Update the script; do not skip the check.

## Repo-specific conventions to verify, not assume

- The intended timing: the signal at bar *t* close is filled at bar *t+1* open (`engine/backtest.py`, `engine/_numba_core.py`). The two engine paths must stay behaviourally identical. Any change to one requires a parity check.
- Cost units: requests, CLI, API and UI take percent of notional (0.05 = 5 bps). `services/config_builder.py` converts to bps.
- Annualization: `engine/metrics.py:infer_periods` is a heuristic. Confirm the periods-per-year actually used for the asset (FX 24×5, crypto 24×7, equities 252 days).
- Data: `services/data_service.py` is the only Polars→pandas bridge. Resampling lives in `data/research/multi_timeframe.py`.
- Run statistical checks with fixed seeds, and report the seed.
