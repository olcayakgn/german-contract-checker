"""The Memory page: everything the app keeps across contracts, visible and deletable."""

from __future__ import annotations

import streamlit as st

from ..memory import ROLES, Memory

ROLE_LABELS = {"": "Not set", **{r: r.capitalize() for r in ROLES if r}}


def page_memory(memory: Memory) -> None:
    st.caption(
        "Stored on this computer only, in `data/memory.sqlite`. Nothing here contains names "
        "or addresses: only redacted text is ever saved."
    )

    st.subheader("Your settings")
    current = memory.settings()
    with st.form("memory_settings"):
        language = st.radio(
            "Language of the explanations",
            ["en", "de"],
            index=["en", "de"].index(current["language"]),
            format_func={"en": "English", "de": "Deutsch"}.get,
            horizontal=True,
        )
        role = st.selectbox(
            "Your side of the contract",
            list(ROLES),
            index=ROLES.index(current["role"]),
            format_func=ROLE_LABELS.get,
            key="memory_role",
            help="Used when a letter to the other party is drafted.",
        )
        if st.form_submit_button("Save settings"):
            memory.save_settings(language, role)
            st.rerun()

    st.subheader("Past contracts")
    contracts = memory.contracts()
    if not contracts:
        st.caption("No analysis has finished yet.")
    for c in contracts:
        verdicts = ", ".join(f"{n} {v.replace('_', ' ')}" for v, n in c["verdicts"].items())
        with st.expander(f"{c['date']} · {c['contract_type']} · {c['clauses']} clauses"):
            st.write(verdicts)
            if c["problems"]:
                st.write("Clauses with a problem: " + "; ".join(c["problems"]))
            if c["summary"]:
                st.caption(c["summary"])
            if st.button("Delete this summary", key=f"del_contract_{c['key']}"):
                memory.delete("contracts", c["key"])
                st.rerun()

    st.subheader("Your feedback")
    st.caption(
        "Findings you marked as wrong. When a later contract has a similar clause, the note is "
        "given to the AI as a hint to double-check. It cannot change the legal rules."
    )
    notes = memory.feedback()
    if not notes:
        st.caption("No feedback given yet.")
    for f in notes:
        with st.expander(f"{f['date']} · {f['contract_type']} · {f['clause_id']} {f['heading']}"):
            st.text(f["snippet"])
            cited = ", ".join(f["provision_ids"]) or "no provision"
            st.write(f"Finding marked as wrong: {f['verdict'].replace('_', ' ')} ({cited})")
            st.write(f"Your comment: {f['comment'] or '(none)'}")
            if st.button("Delete this note", key=f"del_feedback_{f['key']}"):
                memory.delete("feedback", f["key"], f["contract_type"])
                st.rerun()

    st.divider()
    if st.button("Delete everything stored here"):
        memory.clear()
        st.rerun()
