---
name: quant-audit
description: Run an independent, evidence-driven audit of this quant platform, or a named part of it, and produce a findings report with severities, reproductions and remediation order. It changes no source code.
argument-hint: "[scope: e.g. engine | walkforward | data lake | all] [optional: output path]"
disable-model-invocation: true
---

# Independent quant platform audit

Scope requested: **$ARGUMENTS** (if empty, audit the whole repository).

## Rules

- **Do not modify, create or delete files in the repository.** Write reproduction scripts to the session scratchpad (or `$TMPDIR`), never into the repo.
- Write the report to the path the user gave. Otherwise write it **outside the repo** (for example the repo's parent directory) and tell the user where it is.
- **Do not let your conclusions rest on** tests, docstrings, README, CLAUDE.md, AGENTS.md or earlier audit reports. Earlier findings ([known-pitfalls](../quant-verify/references/known-pitfalls.md)) are hypotheses to re-test. Report them as "previously recorded" until you reproduce them yourself.
- **Never run bare `pytest`, `pytest -q` or `python -m pytest`.** The suite writes to the real `storage/runs.db`, `storage/artifacts/` and `data/catalog.db`, and `BACKTEST_NO_PERSIST=1` does not prevent it. Run tests and diagnostics only through the isolated runner:
  - `python .claude/skills/quant-verify/scripts/safe_pytest.py [pytest args]`
  - `python .claude/skills/quant-verify/scripts/safe_pytest.py --run <script.py>`

  Include its isolation summary lines in the report. Exit code 3 means an isolation failure: stop. Exit code 4 means it refused to run: ask the user.
- Never call live providers, dashboards or the API server unless the user asks.

## Procedure

1. **Map the scope from the code.**
   - Find the entry points (`cli.py`, `main.py`, `services/`, `api/app.py`, `ui/pages/`).
   - Trace data flow down to the engine and back to persisted outputs.
   - Note which files have uncommitted changes (`git status`): you are auditing the working tree.
2. **Load the [quant-verify](../quant-verify/SKILL.md) protocol and only the reference files relevant to the scope.**
3. **Run the baseline diagnostics**, isolated:
   ```bash
   source .venv/bin/activate
   S=.claude/skills/quant-verify/scripts
   python $S/validate_claude_config.py                  # the skills/agent config itself is valid
   python $S/safe_pytest.py --run $S/check_causality.py
   python $S/safe_pytest.py --run $S/check_engine_invariants.py
   python $S/safe_pytest.py --run $S/check_null_calibration.py            # smoke (40 runs)
   python $S/safe_pytest.py --run $S/check_null_calibration.py --final    # 200 runs, before any conclusion
   python $S/safe_pytest.py -q                                            # test suite, isolated
   ```
4. **Review each area against definitions**, deriving expected values first:
   - accounting and execution
   - costs
   - strategies and indicators
   - risk sizing
   - metrics and annualization
   - optimizers and trial accounting
   - walk-forward and holdout
   - DSR, permutation, Monte Carlo
   - data validation, resampling, timestamps, lineage
   - persistence and manifests
   - API, CLI and UI propagation of config and units (compare defaults and sign conventions across all four interfaces)
5. **Reproduce every candidate finding** with the smallest numerical example. Use real lake data read-only where it matters, for example for data-quality claims.
6. **Get an independent check for Critical and High findings.** Delegate each one to the `quant-reviewer` subagent with only the claim and the location, not your reasoning. Record whether it independently agreed.
7. **Classify the confidence** of each finding:
   - **Confirmed**: reproduced.
   - **Probable**: clear code path, not executed.
   - **Unverified**: put it in section G with the check that would settle it.
8. **Write the report** using [report-template.md](report-template.md).

## Severity rubric

| Severity | Meaning |
|---|---|
| **Critical** | Silently produces materially wrong results on default or common paths, *or* invalidates a safeguard users rely on (significance, OOS, risk limits, lineage). |
| **High** | Wrong results on a commonly used non-default path, or a feature that cannot work at all. |
| **Medium** | Biased or inconsistent results under specific configs, config propagation errors, reproducibility gaps. |
| **Low** | Edge cases, latent issues, cosmetic metric definitions, maintainability. |

## Required report sections

- A confirmed bugs
- B financial methodology
- C statistical methodology
- D data integrity and look-ahead
- E incomplete implementations
- F performance and architecture
- G needs investigation
- Top-20 by risk
- Modules not to trust
- Dependency-aware remediation order
- An overall suitability verdict: exploratory / reliable backtesting / neither

Also list what you **verified as correct**, so readers can calibrate. Never state that the platform is "financially correct". State what was checked and how.
