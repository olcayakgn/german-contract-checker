"""Letter panel on the Analysis page: pick findings, get a draft, edit, approve, download."""

from __future__ import annotations

import streamlit as st

from ..analysis.letter import LetterWriter, letter_findings
from ..redact.engine import restore_known


def _english(writer: LetterWriter, text: str, mapping: dict, key: str) -> None:
    """Button and result: the letter in English with a plain explanation of what it does."""
    if st.button("Translate and explain in English", key=key):
        try:
            with st.spinner("Translating…"):
                st.session_state["letter_en"] = {"of": text, "text": writer.explain(text)}
        except Exception as exc:  # noqa: BLE001 — shown to the user, the app stays up
            st.error(f"The letter could not be explained: {exc}")
    shown = st.session_state.get("letter_en") or {}
    if shown.get("of") == text:  # an edited or new letter needs a new explanation
        with st.container(border=True):
            st.caption(
                "English translation and explanation, for your understanding only. The "
                "German letter above is the one that counts."
            )
            st.text(restore_known(shown["text"], mapping))


def letter_panel(
    writer: LetterWriter,
    results,
    clauses,
    citations: dict,
    contract_type: str,
    role: str,
    mapping: dict,
) -> None:
    """`mapping` is placeholder → real spellings. It is used on this machine only, to show
    and download the letter with the real names; the model and the saved draft never see it."""
    findings = letter_findings(results, clauses, citations)
    if not findings:
        return
    st.divider()
    st.subheader("Letter to the other party")
    st.caption(
        "A draft that points out the problem clauses and asks for them not to be applied. It "
        "uses only the findings you select, and nothing is sent: you copy or download it. "
        "This is a writing aid, not legal advice."
    )
    status = writer.status()
    if status["error"]:
        st.error(f"The letter could not be drafted: {status['error']}")

    if status["waiting"]:
        text = st.text_area(
            "Draft (you can edit it)", restore_known(status["draft"], mapping), height=360
        )
        wish = st.text_input("Or say what should change", max_chars=300)
        approve, rewrite = st.columns(2)
        if approve.button("Approve this letter", type="primary"):
            writer.approve(text)
            st.rerun()
        if rewrite.button("Rewrite", disabled=not wish.strip()):
            with st.spinner("Rewriting…"):
                writer.rewrite(wish)
            st.rerun()
        _english(writer, text, mapping, "letter_en_draft")
        return

    if status["final"]:
        final = restore_known(status["final"], mapping)
        if status["unverified_sections"]:
            st.warning(
                "You added sections the check did not verify: "
                + ", ".join(f"§ {n}" for n in status["unverified_sections"])
            )
        st.success("Approved. Nothing was sent; copy the text or download it.")
        st.code(final, language=None)
        st.download_button("Download as text file", final, file_name="letter.txt")
        _english(writer, final, mapping, "letter_en_final")

    chosen = st.multiselect(
        "Findings to include",
        [f["key"] for f in findings],
        default=[f["key"] for f in findings],
        format_func=lambda k: next(
            f"{f['clause']} — {f['verdict'].replace('_', ' ')}" for f in findings if f["key"] == k
        ),
    )
    label = "Draft a new letter" if status["final"] else "Draft a letter"
    if st.button(label, disabled=not chosen):
        with st.spinner("Drafting…"):
            writer.start([f for f in findings if f["key"] in chosen], contract_type, role)
        st.rerun()
