"""Release notices for known, still-open limitations (informational only).

These texts are shown next to verdicts and research outputs (UI, CLI, chart
badge, API ``validation_report.research_notices``) so that an
APPROVED/REVIEW/REJECTED label or a robustness score is not mistaken for a
validated statistical conclusion. Nothing here changes any decision, reason,
score or threshold.

- C-07: approval / robustness verdicts are uncalibrated research indicators.
- E-03: walk-forward applies an embargo gap but no purging.
- N-14: in research mode the candidate correlation screen sees prices from the
  out-of-sample folds (fix scheduled for R4).
"""
from __future__ import annotations

C07 = "C-07"
E03 = "E-03"
N14 = "N-14"

NOTICE_TEXTS: dict[str, str] = {
    C07: ("Uncalibrated research indicator: APPROVED/REVIEW/REJECTED and robustness "
          "verdicts are not validated statistical decisions (C-07)."),
    E03: "Walk-forward has no purging; only an embargo gap is applied (E-03).",
    N14: ("Research mode: the candidate correlation screen sees out-of-sample-fold "
          "prices; fix pending (N-14, R4)."),
}

#: Short marker appended to the chart approval badge.
C07_BADGE_MARKER = "uncalibrated (C-07)"

#: Which notices apply to which output.
BACKTEST_NOTICE_IDS: tuple[str, ...] = (C07,)
RESEARCH_NOTICE_IDS: tuple[str, ...] = (C07, E03, N14)
WALKFORWARD_NOTICE_IDS: tuple[str, ...] = (E03,)


def research_notices(*ids: str) -> list[dict[str, str]]:
    """Return a fresh list of ``{"id", "text"}`` dicts for the given ids.

    Raises KeyError for an unknown id.
    """
    return [{"id": i, "text": NOTICE_TEXTS[i]} for i in ids]
