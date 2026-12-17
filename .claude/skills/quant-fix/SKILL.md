---
name: quant-fix
description: Fix a financial, statistical or data-integrity defect in this quant platform test-first. Reproduce it, write a failing regression test whose expected values are derived by hand from definitions, make the minimal fix, then prove parity and no regressions.
argument-hint: "<finding ID (e.g. A-04) or description of the defect>"
disable-model-invocation: true
---

# Test-first remediation of a quant defect

Defect to fix: **$ARGUMENTS**

Load the [quant-verify](../quant-verify/SKILL.md) protocol first, plus the one reference file for this defect's area. If the argument is an audit ID, read the matching entry in [known-pitfalls](../quant-verify/references/known-pitfalls.md), and the audit report if the user has it, **as a hypothesis only**. Then **re-verify against the current code**: the finding may already be fixed, or may have moved.

## Isolation rule (mandatory, no exceptions)

- **Never run bare `pytest`, `pytest -q` or `python -m pytest` in this repo.** The suite writes to the real `storage/runs.db`, `storage/artifacts/` and `data/catalog.db`. `BACKTEST_NO_PERSIST=1` does not stop this, because `reset_store()` re-enables persistence and `RunStore`'s default path is hard-coded.
- Run every test, and every diagnostic script run after code changes, through the isolated runner:
  ```bash
  source .venv/bin/activate
  python .claude/skills/quant-verify/scripts/safe_pytest.py tests/test_x.py -q            # targeted tests
  python .claude/skills/quant-verify/scripts/safe_pytest.py -q                             # full suite
  python .claude/skills/quant-verify/scripts/safe_pytest.py --run <script.py> [args]       # any script
  ```
- The runner kernel-blocks writes under `data/` and `storage/`, redirects the catalog, lake and `RunStore` into a temp sandbox, and verifies both with fingerprints and per-process markers.
- Exit code **3** means an isolation failure. Stop and report it. Do not retry unprotected.
- Exit code **4** means it refused to run (no `sandbox-exec`). Ask the user before using `--allow-unsandboxed`.
- Write scratch reproductions outside the repo (session scratchpad or `$TMPDIR`).

## Steps

1. **Reproduce.** Write the smallest numerical example in a scratch script outside the repo, and run it with `safe_pytest.py --run`. Record the observed and the hand-derived expected values. If you cannot reproduce it, stop and report that. Do not "fix" unreproduced issues.
2. **Check the fix order.** Data → execution and accounting → strategies → statistics → optimizers → lineage → interfaces. If the defect sits downstream of an unfixed upstream defect (for example a DSR fix measured on corrupted resampled data), tell the user before proceeding.
3. **Write the failing regression test** in the matching `tests/test_*.py`.
   - Use deterministic inputs: explicit arrays or fixed seeds.
   - Include the definition and the hand derivation in the docstring.
   - Assert exact numbers with tight tolerances. Assert invariants (identities, bounds) where a single number would be fragile.
   - Statistical calibration tests (seeded, many runs) go under `@pytest.mark.slow`.
   - Run it through `safe_pytest.py`, and confirm it fails **for the reason in the finding**, not for an unrelated error.
4. **Make the minimal fix.** Repo-specific rules:
   - Build derived configs with `dataclasses.replace(cfg, ...)`, never by re-listing `BacktestConfig` fields.
   - Change execution behaviour in **all** engine paths (`_run_python`, `run_multi`, `engine/_numba_core.py`), or explicitly route unsupported configs to the Python path. Add or extend a parity test.
   - Keep units explicit at boundaries: per-period vs annualized, percent vs bps, sign of thresholds. Add a contract test at every boundary you touch (service, API schema, CLI, UI).
   - No silent fallbacks. Raise, or return an explicit flag the caller must handle.
   - Do not change public request/response schemas unless the user agrees.
5. **Handle tests that asserted the wrong behaviour.** Change an existing expected value only when you can show the definition-based derivation. Put it in the test docstring and list every changed assertion in your summary.
6. **Verify, every command isolated:**
   ```bash
   source .venv/bin/activate
   S=.claude/skills/quant-verify/scripts
   python $S/safe_pytest.py tests/<targeted files> -q
   python $S/safe_pytest.py --run $S/check_engine_invariants.py           # if engine/risk touched
   python $S/safe_pytest.py --run $S/check_causality.py                   # if indicators/strategies touched
   python $S/safe_pytest.py --run $S/check_null_calibration.py --final    # if validation/optimizer touched
   python $S/safe_pytest.py -q                                            # full suite, isolated
   ruff check .
   ```
   For Critical and High fixes, ask the `quant-reviewer` subagent to independently re-derive the expected behaviour and review the diff. Pass only the claim and the locations, not your reasoning.
7. **Report:**
   - what changed and why
   - the test(s) added
   - assertions changed, each with its derivation
   - the measured before/after impact on a representative backtest
   - the `safe_pytest` isolation lines (prevention layer, state changed: NONE)
   - whether stored experiments or gold caches need re-baselining or invalidation
8. **Update [known-pitfalls](../quant-verify/references/known-pitfalls.md).** Mark the item fixed with the date and the test name, or remove it.

Do not commit unless the user asks.
