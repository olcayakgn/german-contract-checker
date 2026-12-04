"""Step-by-step guide shown as a dialog; offered once per session, skippable.

Each "Next" also switches the page behind the dialog, so the user sees the step
being described.
"""

from __future__ import annotations

import streamlit as st

# (title, text, index of the page shown behind the dialog)
STEPS = [
    (
        "Welcome to Contract Checker",
        (
            "This app checks a German tenancy or employment contract clause by clause against "
            "the actual text of German statutes. It takes five steps; this guide shows each "
            "one. "
            "Personal data never leaves your computer."
        ),
        0,
    ),
    (
        "1 · Upload",
        (
            "Upload your contract as a PDF, a scan or a photo, or paste its text, then click "
            "**Extract text**. The app reads it and splits it into clauses (§ 1, § 2, …)."
        ),
        0,
    ),
    (
        "2 · Redaction",
        (
            "Click **Redact locally**. Names, addresses, IBANs and similar data are replaced with "
            "placeholders such as `[PERSON_1]`. Check the redacted text, add anything that was "
            "missed, then click **Approve redaction and continue**."
        ),
        1,
    ),
    (
        "3 · Analysis",
        (
            "Pick the clauses and click **Analyse selected clauses**. Each clause gets a verdict: "
            "🔴 likely invalid, 🟠 questionable, 🟢 compliant or ⚪ no basis in the statutes, "
            "with the cited § and a quote from it. The AI may ask you for a missing fact. You can "
            "mark a finding as wrong and have a letter to the other party drafted."
        ),
        2,
    ),
    (
        "4 · Document",
        (
            "See your redacted contract with every clause coloured by its verdict. Hover a clause "
            "for the short reason, click it for the full analysis."
        ),
        3,
    ),
    (
        "5 · Ask",
        (
            "Ask questions about your contract in English or German. Answers cite the statutes "
            "they rely on. Choose the AI model in the sidebar; usage and cost are shown top right."
        ),
        4,
    ),
]


def offer_once_per_session() -> None:
    if "guide_offered" not in st.session_state:
        st.session_state.update(guide_offered=True, guide_open=True, guide_step=0)


def open_guide() -> None:
    st.session_state.update(guide_open=True, guide_step=0)


def show_if_open(pages: list[str]) -> None:
    if st.session_state.get("guide_open"):
        _dialog(pages)


def _close() -> None:
    st.session_state["guide_open"] = False


@st.dialog("Guide", width="large", on_dismiss=_close)
def _dialog(pages: list[str]) -> None:
    i = st.session_state.get("guide_step", 0)
    title, text, _ = STEPS[i]
    st.progress((i + 1) / len(STEPS), text=f"Step {i + 1} of {len(STEPS)}")
    st.subheader(title)
    st.markdown(text)
    back, skip, nxt = st.columns(3)
    if back.button("← Back", disabled=i == 0, width="stretch"):
        _go(pages, i - 1)
    if skip.button("Skip guide", width="stretch"):
        _close()
        st.rerun()
    last = i == len(STEPS) - 1
    if nxt.button("Start" if last else "Next →", type="primary", width="stretch"):
        if last:
            _close()
            st.session_state["pending_page"] = pages[0]
            st.rerun()
        _go(pages, i + 1)


def _go(pages: list[str], step: int) -> None:
    st.session_state.update(guide_step=step, pending_page=pages[STEPS[step][2]])
    st.rerun()
