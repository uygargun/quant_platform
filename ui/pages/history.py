"""History & Compare tab — browse past runs and compare equity curves."""
from __future__ import annotations

import streamlit as st

from storage.run_status import SCAN_LIMIT_WARNING
from ui import charts, components
from ui.pages.backtest import render_bt_results
from ui.pages.optimization import render_opt_results
from ui.pages.research import render_research_results
from ui.state import (
    all_history,
    history_with_curves,
    load_persistent_equity,
    saved_history,
)

_LEGACY_TEXT = (
    "Legacy run: saved before reproducibility manifests (R2) or with an incomplete "
    "manifest. Its configuration record is incomplete, it may predate later correctness "
    "fixes or come from test runs, and it cannot be reproduced. Treat its numbers as "
    "historical only."
)
_EMPTY_SAVED_TEXT = (
    "No reproducible saved runs yet. Runs saved before R2 are legacy; tick "
    "'Show non-reproducible and legacy runs' to see them."
)


def _detail_notice_ids(entry: dict) -> tuple[str, ...]:
    """Limitation notices (engine.notices) that apply to a saved run."""
    from engine.notices import (
        BACKTEST_NOTICE_IDS,
        RESEARCH_NOTICE_IDS,
        WALKFORWARD_NOTICE_IDS,
    )
    out = entry.get("full_output") or {}
    if entry.get("type") == "research":
        return RESEARCH_NOTICE_IDS
    if entry.get("type") == "walkforward":
        return WALKFORWARD_NOTICE_IDS
    if entry.get("type") == "backtest" and (
        "validation" in out or "validation_report" in out
        or "validation" in (entry.get("metrics") or {})
    ):
        return BACKTEST_NOTICE_IDS
    return ()


def _render_status_block(entry: dict) -> None:
    from storage.run_status import LEGACY, NOT_REPRODUCIBLE

    status = entry.get("status")
    reasons = list(entry.get("status_reasons") or ())
    lines = [f"**Status:** {entry.get('status_label', '')}"]
    lines += [f"- {r}" for r in reasons]
    st.markdown("\n".join(lines))
    if status == LEGACY:
        st.warning(_LEGACY_TEXT)
    elif status == NOT_REPRODUCIBLE:
        st.warning("Cannot be reproduced exactly: " + "; ".join(reasons))


def _render_persistent_detail(entry: dict) -> None:
    """Render a saved run rehydrated from the RunStore.

    Persisted runs carry metrics, params, and (optionally) an equity-curve
    artifact — not live engine objects — so this shows a reduced view.
    """
    _render_status_block(entry)
    notice_ids = _detail_notice_ids(entry)
    if notice_ids:
        components.show_notices(*notice_ids)
    components.show_metrics_grid(entry.get("metrics") or {})

    if entry.get("has_equity"):
        equity = load_persistent_equity(entry["id"])
        if equity is not None and len(equity) > 0:
            st.plotly_chart(
                charts.equity_chart(equity, title=entry["label"]),
                use_container_width=True,
                key=f"hist_saved_{entry['id']}_equity",
            )
            st.plotly_chart(
                charts.drawdown_chart(equity),
                use_container_width=True,
                key=f"hist_saved_{entry['id']}_drawdown",
            )

    out = entry.get("full_output") or {}
    if out.get("params"):
        st.markdown('<div class="section-header">Parameters</div>',
                    unsafe_allow_html=True)
        st.json(out["params"])
    if out.get("summary"):
        with st.expander("Run Summary", expanded=False):
            if notice_ids:
                components.show_notices(*notice_ids)
            st.code(out["summary"])


def render(tab, ctx: dict) -> None:
    """Render the History & Compare tab."""
    with tab:
        st.markdown("""
        <div style="margin-bottom:20px;">
            <span style="font-size:1.1rem; font-weight:700; color:#e6edf3;">
                Run History & Comparison
            </span>
            <br/>
            <span style="font-size:0.85rem; color:#8b949e;">
                Browse past runs or compare equity curves and metrics side by side.
            </span>
        </div>
        """, unsafe_allow_html=True)

        hist_browse, hist_compare = st.tabs(["Browse History", "Compare Runs"])

        # ── Browse History ───────────────────────────────────────────

        with hist_browse:
            source = st.radio(
                "History source", ["This Session", "Saved Runs"],
                horizontal=True, key="hist_source",
                label_visibility="collapsed",
            )

            if source == "Saved Runs":
                show_all = st.checkbox("Show non-reproducible and legacy runs",
                                       value=False, key="hist_show_all")
                saved, saved_summary = saved_history(limit=50,
                                                     include_hidden=show_all)
                n_hidden = (saved_summary["hidden_legacy"]
                            + saved_summary["hidden_not_reproducible"])
                if n_hidden:
                    caption = (
                        f"{n_hidden} runs hidden ({saved_summary['hidden_legacy']} "
                        f"legacy, {saved_summary['hidden_not_reproducible']} not "
                        f"reproducible) among the newest {saved_summary['scanned']} "
                        f"saved runs."
                    )
                    if saved_summary["scan_limit_reached"]:
                        caption += " " + SCAN_LIMIT_WARNING
                    st.caption(caption)
                if not saved:
                    components.empty_state("floppy_disk", _EMPTY_SAVED_TEXT)
                else:
                    if any("approved_count" in (e.get("metrics") or {})
                           or "selected_count" in (e.get("metrics") or {})
                           for e in saved):
                        from engine.notices import BACKTEST_NOTICE_IDS
                        components.show_notices(*BACKTEST_NOTICE_IDS)
                    for entry in saved:
                        st.markdown(components.history_card_html(
                                        entry, status=entry["status_label"]),
                                    unsafe_allow_html=True)

                    st.markdown(
                        '<div class="section-header">View Run Details</div>',
                        unsafe_allow_html=True,
                    )
                    options = {
                        f"{e['id']} · {e['label']}": e for e in saved
                    }
                    selected_label = st.selectbox(
                        "Select a saved run to view",
                        list(options.keys()),
                        key="hist_saved_select",
                        label_visibility="collapsed",
                    )
                    st.markdown("---")
                    _render_persistent_detail(options[selected_label])

            all_entries = all_history() if source == "This Session" else []

            if source == "This Session" and not all_entries:
                components.empty_state(
                    "clipboard",
                    "No runs yet. Execute a backtest, optimization, or "
                    "research run to build history.",
                )
            elif source == "This Session":
                type_filter = st.radio(
                    "Filter", ["All", "Backtest", "Optimization", "Research"],
                    horizontal=True, key="hist_filter",
                    label_visibility="collapsed",
                )
                if type_filter != "All":
                    filtered = [e for e in all_entries
                                if e["type"] == type_filter.lower()]
                else:
                    filtered = all_entries

                if not filtered:
                    st.info(f"No {type_filter.lower()} runs in history.")
                else:
                    for entry in filtered:
                        st.markdown(components.history_card_html(entry),
                                    unsafe_allow_html=True)

                    st.markdown(
                        '<div class="section-header">View Run Details</div>',
                        unsafe_allow_html=True,
                    )

                    options = {f"#{e['id']} · {e['label']}": e
                               for e in filtered}
                    selected_label = st.selectbox(
                        "Select a run to view",
                        list(options.keys()),
                        key="hist_select",
                        label_visibility="collapsed",
                    )
                    selected_entry = options[selected_label]

                    st.markdown("---")

                    _hist_prefix = f"hist_{selected_entry['id']}"

                    if selected_entry["type"] == "backtest":
                        render_bt_results(selected_entry["full_output"],
                                          key_prefix=_hist_prefix)

                    elif selected_entry["type"] == "optimization":
                        render_opt_results(
                            selected_entry["full_output"],
                            selected_entry.get("opt_target", "sharpe"),
                            selected_entry.get("opt_top", 10),
                            selected_entry.get("opt_param_grid", {}),
                            key_prefix=_hist_prefix,
                        )

                    elif selected_entry["type"] == "research":
                        render_research_results(
                            selected_entry["full_output"],
                            key_prefix=_hist_prefix,
                        )

        # ── Compare Runs ─────────────────────────────────────────────

        with hist_compare:
            comparable = history_with_curves()

            if len(comparable) < 2:
                needed = 2 - len(comparable)
                components.empty_state(
                    "bar_chart",
                    f"Need at least 2 runs with equity curves to compare. "
                    f"Run {needed} more backtest(s) or optimization(s).",
                )
            else:
                compare_options = {
                    f"#{e['id']} · {e['label']}": e for e in comparable
                }
                selected_labels = st.multiselect(
                    "Select runs to compare",
                    list(compare_options.keys()),
                    default=list(compare_options.keys())[:2],
                    key="compare_select",
                )
                selected_runs = [compare_options[lbl]
                                 for lbl in selected_labels]

                if len(selected_runs) < 2:
                    st.info("Select at least 2 runs to compare.")
                else:
                    st.markdown("---")

                    st.plotly_chart(
                        charts.compare_equity_chart(selected_runs),
                        use_container_width=True,
                        key="compare_equity",
                    )

                    st.markdown(
                        '<div class="section-header">Metrics Comparison</div>',
                        unsafe_allow_html=True,
                    )
                    components.render_comparison_table(selected_runs)

                    with st.expander("Drawdown Comparison"):
                        st.plotly_chart(
                            charts.compare_drawdown_chart(selected_runs),
                            use_container_width=True,
                            key="compare_drawdown",
                        )
