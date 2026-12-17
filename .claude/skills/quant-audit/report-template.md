# Finding template (one block per finding)

```markdown
### <SECTION>-<NN> — <one-line title stating the defect>
- **Severity:** Critical | High | Medium | Low
- **Confidence:** Confirmed | Probable | Unverified
- **Location:** `path/file.py:function` (line range)
- **Issue:** what the code does
- **Why incorrect:** the definition or contract it violates; cite the definition, not the code
- **Consequence:** financial or statistical impact, with magnitude if measured
- **Reproduction:** the smallest input → the observed output vs the hand-derived expected output
- **Expected:** correct behaviour
- **Fix:** recommended change; note any dependency on other findings
- **Regression test:** the deterministic test to add, with its expected numbers
- **Independent review:** agreed / disagreed / not run (quant-reviewer)
```

Report header must state:
- date
- scope
- git SHA, and whether the working tree is dirty
- test-suite result (and note that it is not evidence of correctness), run via `safe_pytest.py`, including its isolation lines
- diagnostics run, with seeds
- any side effects of the audit (expected: none; say "protected state changed: NONE" with the evidence)

Findings carried over from earlier audits or `known-pitfalls.md` must be labelled **"previously recorded — re-verified on <date>"** (with your reproduction) or **"previously recorded — not re-verified"**. They must never appear as new evidence.

Include a severity-count table: sections × severities.
