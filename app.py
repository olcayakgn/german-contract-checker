"""Streamlit entry point.

Pages follow the pipeline: Upload → Redaction → Analysis → Document → Ask.
Navigation is a segmented control bound to session state, so a click in the
document viewer can jump to the analysis of that clause.
"""

from __future__ import annotations

import json
import re
import threading

import streamlit as st
import streamlit.components.v1 as components
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

from contract_checker import __version__
from contract_checker.analysis.agent import OVERALL_ID, ClauseAnalyzer
from contract_checker.analysis.chat import NO_BASIS_MARKER, ContractChat
from contract_checker.analysis.graph import review_key
from contract_checker.analysis.letter import LetterWriter
from contract_checker.analysis.llm import MissingAPIKey, OpenRouterClient, available_models
from contract_checker.analysis.schemas import VERDICT_LABELS
from contract_checker.analysis.sessions import (
    analysis_thread,
    chat_thread,
    delete_all_sessions,
    delete_session,
    letter_thread,
    load_session,
    mark_finding,
    open_checkpointer,
    saved_threads,
    session_id,
)
from contract_checker.config import settings
from contract_checker.doctor import run_checks
from contract_checker.intake.extract import (
    DocumentTooLarge,
    ExtractedDocument,
    OCRUnavailable,
    PageText,
    extract_document,
)
from contract_checker.intake.layout import base_id, clause_regions
from contract_checker.intake.segment import segment_contract
from contract_checker.memory import Memory
from contract_checker.rag.retriever import get_case_law
from contract_checker.redact.document import redact_document
from contract_checker.redact.engine import (
    DEFAULT_ENTITIES,
    ENTITY_LABELS,
    Redactor,
    get_analyzer,
    leak_check,
    replace_known,
)
from contract_checker.safety.injection import sanitise_document
from contract_checker.safety.limits import MAX_CLAUSES_PER_ANALYSIS, SessionBudget
from contract_checker.ui import guide
from contract_checker.ui.laws import law_list
from contract_checker.ui.letter_panel import letter_panel
from contract_checker.ui.memory_page import page_memory
from contract_checker.ui.report_pdf import build_report_pdf
from contract_checker.ui.style import inject_style, page_footer, page_header
from contract_checker.ui.viewer import build_regions, document_viewer, legend

st.set_page_config(
    page_title="ContractCheck",
    page_icon=":material/gavel:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_style()

PAGES = ["1 · Upload", "2 · Redaction", "3 · Analysis", "4 · Document", "5 · Ask", "Memory"]
P_UPLOAD, P_REDACT, P_ANALYSIS, P_DOCUMENT, P_ASK, P_MEMORY = PAGES
VERDICT_ICON = {"likely_invalid": "🔴", "questionable": "🟠", "compliant": "🟢", "no_basis": "⚪"}


# ---------------------------------------------------------------- cached resources
@st.cache_data(ttl=120, show_spinner="Checking environment…")
def cached_checks():
    # First call imports torch/spaCy (~7 s); cached so reruns stay instant.
    return run_checks()


@st.cache_data(ttl=3600, show_spinner=False)
def cached_models() -> dict[str, str]:
    try:
        return available_models()
    except Exception:  # noqa: BLE001 — offline or OpenRouter down: fall back to the configured model
        return {}


@st.cache_resource(show_spinner="Loading the German NER model (one time)…")
def cached_analyzer():
    return get_analyzer()


@st.cache_resource(show_spinner="Loading the embedding model and the law index (one time)…")
def cached_retriever(contract_type: str):
    from contract_checker.rag.retriever import Retriever

    return Retriever(contract_type)


# ---------------------------------------------------------------- helpers
@st.cache_resource
def cached_memory() -> Memory:
    """Long-term memory (settings, past contracts, feedback), one connection per process."""
    return Memory.open()


@st.cache_resource
def cached_checkpointer():
    """Saved sessions (redacted text only) in data/sessions.sqlite."""
    return open_checkpointer()


def saved_session(redacted) -> tuple[str, dict]:
    """Session id and saved analysis of the open contract ({} if none). A finished saved
    analysis is put back into the session, so results survive closing the app."""
    sid = session_id(redacted, settings.contract_type)
    saved = load_session(cached_checkpointer(), sid) or {}
    if saved.get("finished") and not ss("analysis"):
        st.session_state["analysis"] = saved["results"]
    # which law library the results refer to: the type triage detected, if it is installed
    plan = saved.get("triage") or {}
    st.session_state["contract_type"] = plan.get("analyse_as") or settings.contract_type
    return sid, saved


def ss(key, default=None):
    return st.session_state.get(key, default)


def dev() -> bool:
    """Developer mode: environment, token counts, tool traces and raw requests are shown."""
    return bool(st.session_state.get("dev_mode", settings.dev_mode))


def model() -> str:
    return ss("model") or settings.openrouter_model


def setup_error(customer_msg: str, dev_detail: str) -> None:
    st.error(dev_detail if dev() else customer_msg)


def goto(page: str) -> None:
    # The navigation widget already exists in this run, so its key cannot be set directly;
    # park the target and apply it right before the widget is created on the next run.
    st.session_state["pending_page"] = page
    st.rerun()


def anchor_id(clause_id: str) -> str:
    return "clause-" + re.sub(r"[^a-z0-9]+", "-", clause_id.lower()).strip("-")


@st.cache_resource
def cached_decisions(contract_type: str) -> dict:
    """Court decisions by id, for display. Reading the file needs no embedding model."""
    from contract_checker.ingest.caselaw import load_caselaw

    return {p.id: p for p in load_caselaw(settings.caselaw_processed_dir, contract_type)}


def provision_box(retriever, pid: str) -> None:
    p = retriever.by_id.get(pid) or cached_decisions(retriever.contract_type).get(pid)
    if p is None:
        if dev():
            st.caption(f"{pid} (not in corpus)")
        return
    if p.corpus == "caselaw":
        # A decision is shown differently from a statute: it is one court's ruling on one
        # case and can be overturned, so its date and file number are always visible.
        with st.expander(f"⚖ Court decision: {p.citation}"):
            st.caption(
                f"Decided {p.decided} · {p.law_title}, {' '.join(p.path)} · applies {p.norms}"
            )
            st.caption(p.title)
            st.text(p.text)
            st.caption(
                f"Source: {p.source_url}  ·  Headnote only. Case law can change; check that "
                "this decision is still current before relying on it."
            )
        return
    with st.expander(f"{p.citation} – {p.title}" if p.title else p.citation):
        if p.path:
            st.caption(" › ".join(p.path))
        st.text(p.text)
        st.caption(f"Source: {p.source_url}  ·  {p.version_note}")


def ensure_redacted_file():
    """Create the redacted copy of the upload once; returns it or None."""
    upload, mapping = ss("upload"), ss("redaction_mapping")
    if upload is None or mapping is None:
        return None
    if ss("redacted_file") is None:
        with st.spinner("Redacting the document locally…"):
            try:
                st.session_state["redacted_file"] = redact_document(
                    upload["data"], upload["name"], ss("document"), mapping
                )
            except Exception as exc:  # noqa: BLE001
                setup_error(
                    "Could not create the redacted copy of this file.",
                    f"Could not redact the file: {exc}",
                )
                return None
    return ss("redacted_file")


def api_ready() -> bool:
    if not settings.openrouter_api_key:
        setup_error(
            "The analysis service is not set up yet. Please contact support.",
            "OPENROUTER_API_KEY is not set — add it to `.env` and restart the app.",
        )
        return False
    return True


def open_retriever():
    try:
        retriever = cached_retriever(ss("contract_type") or settings.contract_type)
    except Exception as exc:  # noqa: BLE001
        setup_error(
            "The law library could not be opened. Please contact support.",
            f"Could not open the law index: {exc}",
        )
        return None
    if not retriever.index.exists():
        setup_error(
            "The law library is not installed yet. Please contact support.",
            "The vector index is empty — run `make index` first.",
        )
        return None
    return retriever


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("ContractCheck")
    if "budget" not in st.session_state:
        st.session_state["budget"] = SessionBudget()
    budget: SessionBudget = st.session_state["budget"]

    st.caption(
        "Your privacy: reading, redaction and the law search run on this computer. "
        "Only the redacted clause text is sent to the AI model — never names, addresses "
        "or account numbers."
    )
    models = cached_models()
    options = list(models)
    if settings.openrouter_model not in options:
        options.insert(0, settings.openrouter_model)
    st.selectbox(
        "AI model",
        options,
        index=options.index(settings.openrouter_model),
        format_func=lambda m: models.get(m, m),
        key="model",
        help="The default did best in this project's tests (docs/EVALUATION_MODELS.md); "
        "pricier models were not more accurate there.",
    )
    if st.button("Show guide"):
        guide.open_guide()

    st.divider()
    law_list()

    st.divider()
    st.toggle("Developer mode", value=settings.dev_mode, key="dev_mode")
    if dev():
        st.caption(f"v{__version__} · corpus: {settings.contract_type}")
        st.subheader("Environment")
        for check in cached_checks():
            icon = "✅" if check.ok else ("❌" if check.required else "⬜")
            st.markdown(f"{icon} **{check.name}** — {check.detail}")
            if not check.ok and check.fix:
                st.caption(f"fix: `{check.fix}`")

        st.divider()
        st.caption(f"Session usage: {budget.summary()}")
        if budget.blocked_events:
            st.caption(f"Security events this session: {len(budget.blocked_events)}")
            with st.expander("Show"):
                for e in budget.blocked_events[-20:]:
                    st.caption(f"– {e}")
        st.caption(
            "Privacy model: OCR, redaction, embeddings and retrieval run on this machine. "
            "Only redacted clause text plus the retrieved statutory provisions are sent to "
            f"`{model()}` via OpenRouter."
        )

# ---------------------------------------------------------------- header + navigation
col_title, col_usage = st.columns([4, 1], vertical_alignment="top")
with col_title:
    page_header()
col_usage.metric(
    "Session usage",
    f"${budget.cost:.4f}",
    f"{budget.tokens:,} tokens",
    delta_color="off",
    help="Tokens and cost of this session's AI requests, as billed by OpenRouter.",
)
if "page" not in st.session_state:
    st.session_state["page"] = P_UPLOAD
if "pending_page" in st.session_state:
    st.session_state["page"] = st.session_state.pop("pending_page")
page = st.segmented_control("Step", PAGES, key="page", label_visibility="collapsed") or P_UPLOAD
guide.offer_once_per_session()
guide.show_if_open(PAGES)


# ================================================================ 1 · Upload
def page_upload() -> None:
    st.markdown(
        "Upload your contract or paste its text. Scans and photos work too — they are read "
        "on this computer."
    )
    col_file, col_opts = st.columns([3, 1])
    with col_file:
        uploaded = st.file_uploader(
            "Contract (PDF or image)", type=["pdf", "png", "jpg", "jpeg", "tif", "tiff"]
        )
    with col_opts:
        force_ocr = dev() and st.checkbox(
            "Force OCR", help="Ignore the PDF text layer (use for PDFs with broken text)."
        )
    pasted = st.text_area("…or paste contract text", height=140, placeholder="§ 1 Mietsache\n(1) …")
    go = st.button("Extract text", type="primary", disabled=not (uploaded or pasted.strip()))

    if go:
        with st.spinner("Extracting text locally…"):
            try:
                if uploaded is not None:
                    data = uploaded.getvalue()
                    doc = extract_document(data, uploaded.name, force_ocr=force_ocr)
                    source = uploaded.name
                else:
                    data = None
                    doc = ExtractedDocument("pasted text", [PageText(1, pasted, "text")])
                    source = "pasted text"
                scan = sanitise_document(doc.text)  # instructions-to-AI never reach the model
                clauses = segment_contract(scan.text)
            except DocumentTooLarge as exc:
                st.error(str(exc))
                st.stop()
            except OCRUnavailable as exc:
                setup_error("Scanned documents cannot be read on this installation.", str(exc))
                st.stop()
            except Exception as exc:  # noqa: BLE001
                setup_error(
                    "This file could not be read. Try another PDF or a clearer scan.",
                    f"Could not read the document: {exc}",
                )
                st.stop()
        st.session_state.update(
            {
                "document": doc,
                "clauses": clauses,
                "source_name": source,
                "scan": scan,
                # original bytes stay in memory only, for the visual redaction
                "upload": {"name": uploaded.name, "data": data} if uploaded is not None else None,
                "redacted_preview": None,
                "redaction_mapping": None,
                "redacted": None,
                "redacted_file": None,
                "regions": None,
                "analysis": None,
                "chat": None,
                "focus_clause": None,
            }
        )

    doc = ss("document")
    clauses = ss("clauses") or []
    if doc is None:
        return
    detail = f"{doc.summary()}, {len(doc.text):,} characters, " if dev() else ""
    st.success(f"**{ss('source_name')}** — {detail}{len(clauses)} clauses found.")
    if doc.mean_confidence is not None and doc.mean_confidence < 70:
        st.warning(
            "The scan is hard to read. Check the text below; a sharper scan "
            "(straight, good lighting and contrast) usually fixes this."
        )
    if dev() and len(doc.pages) > 1:
        st.dataframe(
            [
                {
                    "page": p.number,
                    "method": p.method,
                    "confidence": None if p.confidence is None else round(p.confidence),
                    "characters": p.chars or len(p.text),
                }
                for p in doc.pages
            ],
            hide_index=True,
            width="stretch",
        )
    st.subheader("Clauses")
    st.dataframe(
        [{"clause": c.id, "heading": c.heading} for c in clauses],
        hide_index=True,
        width="stretch",
    )
    scan = ss("scan")
    hidden = getattr(doc, "hidden", [])
    if doc.truncated_pages:
        st.warning(
            f"Only the first pages were processed; {doc.truncated_pages} pages were skipped."
        )
    if hidden or (scan and scan.suspicious):
        st.warning(
            "Security scan: this document contains text that is not meant to be read by a "
            "person. It has been excluded from everything that follows."
        )
        if dev():
            with st.expander("Security scan details", expanded=True):
                for h in hidden:
                    st.caption(f"page {h.page} · hidden ({h.reason}): “{h.text}”")
                for f in scan.removed if scan else []:
                    st.caption(
                        f"line {f.line} · removed (instruction to an AI, {f.pattern}): "
                        f"“{f.excerpt}”"
                    )
                for f in scan.neutralised if scan else []:
                    st.caption(f"line {f.line} · defused ({f.pattern}): “{f.excerpt}”")
    else:
        st.caption("Security scan: no hidden or suspicious text found.")
    with st.expander("Show the text we read"):
        st.text(scan.text if scan else doc.text)
    st.caption("Nothing has left this machine.")
    if st.button("Continue to redaction →", type="primary"):
        goto(P_REDACT)


# ================================================================ 2 · Redaction
def page_redaction() -> None:
    clauses = ss("clauses") or []
    if not clauses:
        st.info("Upload or paste a contract in **1 · Upload** first.")
        return
    st.markdown(
        "Personal data is replaced locally with numbered placeholders before any text "
        "leaves this machine. Review the result below, then approve it."
    )
    c1, c2 = st.columns([2, 1])
    with c1:
        chosen = st.multiselect(
            "Redact these entity types",
            options=list(DEFAULT_ENTITIES) + ["DATE_TIME"],
            default=list(DEFAULT_ENTITIES),
            format_func=lambda e: ENTITY_LABELS.get(e, e),
        )
    with c2:
        extra = st.text_input(
            "Additional terms to redact",
            placeholder="comma-separated, e.g. a company name the model missed",
        )
    if st.button("Redact locally", type="primary"):
        with st.spinner("Finding personal data…"):
            redactor = Redactor(
                entities=chosen,
                extra_terms=[t for t in extra.split(",") if t.strip()],
                analyzer=cached_analyzer(),
            )
            redacted = redactor.redact_clauses(clauses)
            warnings = leak_check([c.text for c in redacted], redactor.book.leak_terms())
        st.session_state.update(
            {
                "redacted_preview": redacted,
                "redaction_mapping": redactor.book.spellings,
                "redaction_warnings": warnings,
                "redacted": None,  # approval reset whenever redaction is re-run
                "redacted_file": None,
                "regions": None,
            }
        )

    preview = ss("redacted_preview")
    if not preview:
        return
    entities = [e for c in preview for e in c.entities]
    mapping = ss("redaction_mapping")
    warnings = ss("redaction_warnings") or []
    st.success(
        f"{len(entities)} occurrences of {len(mapping)} distinct values replaced "
        f"across {sum(1 for c in preview if c.entities)} clauses."
    )
    if warnings:
        st.warning(
            "Possible leaks — add the value under *Additional terms* and redact again:\n\n"
            + "\n".join(f"- {w}" for w in warnings)
        )
    with st.expander("What was replaced (stays on this machine)", expanded=True):
        st.dataframe(
            [
                {
                    "placeholder": ph,
                    "original": " / ".join(spellings),
                    "type": ph.strip("[]").rsplit("_", 1)[0],
                }
                for ph, spellings in mapping.items()
            ],
            hide_index=True,
            width="stretch",
        )
    st.subheader("Redacted text — this is all the AI will see")
    for c in preview:
        title = f"{c.id} {c.heading}".strip()
        marker = f" · {len(c.entities)} replaced" if c.entities else ""
        with st.expander(title + marker, expanded=bool(c.entities)):
            st.text(c.text)
    approved = ss("redacted") is not None
    if st.button(
        "Approve redaction and continue" if not approved else "Redaction approved ✓",
        type="primary",
        disabled=approved,
    ):
        st.session_state["redacted"] = preview
        goto(P_ANALYSIS)
    if approved:
        st.caption(
            "Approved. Continue to **3 · Analysis**, or view the redacted file in **4 · Document**."
        )

    if ss("upload") is not None:
        st.subheader("Redacted document")
        st.caption(
            "A copy of the uploaded file with the same values blacked out. For PDFs with a "
            "text layer the text is removed from the file, not just covered; scans are "
            "repainted and re-OCR'd to confirm nothing is left readable."
        )
        if st.button("Create redacted PDF") or ss("redacted_file") is not None:
            rf = ensure_redacted_file()
            if rf is not None:
                boxes = sum(rf.hits.values())
                if rf.verified:
                    st.success(
                        f"{boxes} values blacked out on {len(rf.previews)} page(s) · checked: "
                        "none of them is readable in the copy."
                    )
                else:
                    st.error("Still readable after redaction: " + ", ".join(rf.residual))
                if dev() and rf.not_found:
                    st.warning(
                        "Not located on the page (they are still removed from the text sent "
                        "to the model): " + ", ".join(rf.not_found)
                    )
                stem = ss("upload")["name"].rsplit(".", 1)[0]
                st.download_button(
                    "Download redacted PDF",
                    data=rf.pdf,
                    file_name=f"{stem}_redacted.pdf",
                    mime="application/pdf",
                )
                st.caption("Open **4 · Document** to see the pages with the clauses highlighted.")


# ================================================================ 3 · Analysis
def render_result(r, clause, retriever, expanded: bool, sid: str) -> None:
    worst = r.worst_verdict
    whole = r.clause_id == OVERALL_ID  # the whole-contract check has no clause text
    label = VERDICT_LABELS[worst]
    if whole and worst == "no_basis":
        label = "no interacting clauses found"
    st.markdown(f"<div id='{anchor_id(r.clause_id)}'></div>", unsafe_allow_html=True)
    with st.expander(
        f"{VERDICT_ICON[worst]} {r.clause_id} {r.heading} — {label}",
        expanded=expanded,
    ):
        if whole:
            st.write(r.summary)  # the overall report
        else:
            st.markdown("**Clause**")
            st.text(clause.text)
        if r.error:
            setup_error("This clause could not be checked. Please try again later.", r.error)
        for note in r.security_notes:
            st.warning(f"Security: {note}")
        for note in r.feedback_used:
            st.info(f"Your earlier feedback on a similar clause was given to the AI: {note}")
        for i, f in enumerate(r.findings):
            st.markdown(
                f"**{VERDICT_ICON[f.verdict]} {VERDICT_LABELS[f.verdict]}**"
                + ("" if f.verified else " · *no verified legal basis found*")
            )
            finding_feedback(sid, review_key(r.clause_id, i), f, clause)
            if f.provision_ids:
                if dev():
                    st.markdown("Cited: " + ", ".join(f"`{i}`" for i in f.provision_ids))
                for pid in f.provision_ids:
                    provision_box(retriever, pid)
            if f.quote:
                st.markdown("> " + f.quote.replace("\n", "  \n> "))
            if dev() and f.subject_match:
                st.caption(f"Subject match: {f.subject_match}")
            st.write(f.reasoning)
        if r.summary and not whole:
            st.caption(f"Summary: {r.summary}")
        if not dev():
            return
        with st.expander(
            f"Tool trace · {len(r.tool_trace)} calls, {r.iterations} turns, "
            f"{r.prompt_tokens + r.completion_tokens:,} tokens, {r.elapsed_s} s"
        ):
            st.dataframe(
                [
                    {
                        "tool": t.name,
                        "arguments": json.dumps(t.arguments, ensure_ascii=False)[:160],
                        "ok": t.ok,
                        "result": json.dumps(t.result, ensure_ascii=False)[:160],
                    }
                    for t in r.tool_trace
                ],
                hide_index=True,
                width="stretch",
            )
            if r.rejected_findings:
                st.markdown("Rejected attempts:")
                for rej in r.rejected_findings:
                    st.caption(f"– {rej}")
            st.caption("Provisions retrieved: " + ", ".join(r.retrieved_ids))


def finding_feedback(sid: str, key: str, f, clause) -> None:
    """Optional "this is wrong" on a finding. It never blocks the result."""
    wrong = None
    if f.review == "rejected":
        st.caption(
            "✗ Marked as wrong by you" + (f" — {f.review_comment}" if f.review_comment else "")
        )
        if st.button("Undo", key=f"undo_{key}"):
            wrong = False
    else:
        with st.popover("This is wrong"):
            st.text_input("What is wrong? (optional)", key=f"comment_{key}", max_chars=500)
            if st.button("Save", key=f"wrong_{key}"):
                wrong = True
    if wrong is None:
        return
    mark_finding(
        cached_checkpointer(),
        sid,
        key,
        wrong,
        ss(f"comment_{key}") or "",
        ss("redaction_mapping"),
    )
    # Long-term memory: the note is offered to later analyses of similar clauses.
    if clause is not None and wrong:
        comment = replace_known(ss(f"comment_{key}") or "", ss("redaction_mapping") or {})
        cached_memory().add_feedback(sid, key, ss("contract_type"), clause, f, comment)
    elif clause is not None:
        cached_memory().remove_feedback(sid, key, ss("contract_type"))
    st.session_state["analysis"] = None  # read the results again, with the mark applied
    st.rerun()


def question_card(pending: dict) -> str | None:
    """The agent's question to the user (ask_user). Returns the answer once submitted."""
    with st.form("ask_user"):
        st.subheader("One detail is needed to check this clause")
        st.markdown(f"**{pending['clause_id']}**")
        st.write(pending["question"])
        text = st.text_input("Your answer", max_chars=500)
        st.caption(
            "Your answer is used as a fact about your case. Names that were redacted in the "
            "contract are redacted in your answer too."
        )
        left, right = st.columns(2)
        send = left.form_submit_button("Send answer", type="primary")
        skip = right.form_submit_button("I don't know")
    if skip:
        return "The user does not know."
    if send and text.strip():
        return text
    return None


def page_analysis() -> None:
    redacted = ss("redacted")
    if not redacted:
        st.info("Approve the redaction in **2 · Redaction** first.")
        return
    if not api_ready():
        return
    sid, saved = saved_session(redacted)
    retriever = open_retriever()
    if retriever is None:
        return
    if dev():
        status = retriever.status()
        st.caption(
            f"Corpus: {status['provisions']} provisions, {status['chunks']} chunks "
            f"({status['embedder']}) · model: `{model()}` · "
            f"temperature {settings.llm_temperature}"
        )
    ids = [c.id for c in redacted]
    chosen = st.multiselect(
        "Clauses to analyse",
        options=ids,
        default=[i for i in ids if i != "Präambel"],
        format_func=lambda i: f"{i} {next(c.heading for c in redacted if c.id == i)}".strip(),
    )
    # Short-term memory and human in the loop. The analysis lives in the checkpoint, not in
    # this script: Streamlit reruns the script on every click, so every run asks the
    # checkpoint where the analysis stands and draws the matching controls.
    saver = cached_checkpointer()
    pending = saved.get("pending")  # what a paused run waits for
    unfinished = bool(saved) and not saved["finished"]
    answer = None
    if pending:
        if saved["waiting"] > 1:  # clauses are analysed in parallel and several can ask
            st.caption(f"{saved['waiting']} clauses are waiting for an answer from you.")
        answer = question_card(pending)
    plan = saved.get("triage") or {}
    anyway = False
    if plan and not plan["supported"]:
        st.error(
            f"Detected contract type: {plan['contract_type']}. {plan['note']} Only tenancy and "
            "employment contracts with an installed law library can be checked, so nothing "
            "was checked."
        )
        anyway = st.button(f"Check it as a {settings.contract_type} contract anyway")
    resume = False
    if unfinished and not pending:
        st.info(
            f"A saved analysis of this contract stopped after {len(saved['results'])} of "
            f"{len(saved['todo'])} clauses."
        )
        resume = st.button("Continue the saved analysis", type="primary")
    start = st.button(
        "Analyse selected clauses",
        type="secondary" if unfinished else "primary",
        disabled=not chosen,
    )
    threads = saved_threads(saver)
    if threads:
        with st.expander("Saved sessions on this computer"):
            st.caption(
                "Progress, results and chat history are saved locally so you can continue "
                "later. Only the redacted text is stored."
            )
            mine = st.button("Delete this contract's saved session", disabled=not saved)
            everything = st.button("Delete all saved sessions")
            if mine or everything:
                delete_all_sessions(saver) if everything else delete_session(saver, sid)
                st.session_state.update({"analysis": None, "analysis_requests": None, "chat": None})
                st.rerun()
    if start or anyway or resume or answer is not None:
        todo = [c for c in redacted if c.id in chosen]
        if len(todo) > MAX_CLAUSES_PER_ANALYSIS:
            st.error(f"At most {MAX_CLAUSES_PER_ANALYSIS} clauses per run.")
            st.stop()
        if start or anyway:
            delete_session(saver, sid)  # a new analysis replaces the saved one and its chat
        try:
            agent = ClauseAnalyzer(
                retriever_for=cached_retriever,  # the type triage detects decides the library
                memory=cached_memory(),
                language=cached_memory().settings()["language"],
                llm=OpenRouterClient(model=model()),
                budget=st.session_state["budget"],
                checkpointer=saver,
                known_values=ss("redaction_mapping"),
            )
        except MissingAPIKey as exc:
            setup_error("The analysis service is not set up yet. Please contact support.", str(exc))
            st.stop()
        bar = st.progress(0.0, text="Planning…")
        ctx, started = get_script_run_ctx(), []

        def progress(cid: str, n: int, total: int) -> None:
            # Clauses run on worker threads; Streamlit only accepts calls from a thread
            # that carries the script's context.
            add_script_run_ctx(threading.current_thread(), ctx)
            started.append(cid)
            bar.progress(min(len(started) / (total + 1), 1.0), text=f"Analysing {cid}…")

        agent.analyze_contract(
            redacted,
            skip_ids=[i for i in ids if i not in chosen],
            progress=progress,
            thread_id=analysis_thread(sid),
            answer=answer,
            check_type=not anyway,
        )
        bar.progress(1.0, text="Done")
        done = load_session(saver, sid) or {}
        if done.get("finished") and done["results"]:  # long-term memory: a short summary
            cached_memory().remember_contract(
                sid, agent.triage.get("analyse_as") or "", done["results"], done["overall"]
            )
        # Finished, or paused for the user: the next run of the script reads which.
        st.session_state["analysis"] = None
        st.session_state["analysis_requests"] = [r.model_dump() for r in agent.request_log]
        st.session_state["chat"] = None  # new analysis → new chat context
        st.session_state["focus_clause"] = None
        st.rerun()

    results = ss("analysis") or []
    if not results:
        return
    counts = {v: 0 for v in VERDICT_LABELS}
    for r in results:
        counts[r.worst_verdict] += 1
    cols = st.columns(4)
    for col, (v, label) in zip(cols, VERDICT_LABELS.items(), strict=True):
        col.metric(f"{VERDICT_ICON[v]} {label}", counts[v])
    stats = ""
    if dev():
        tokens = sum(r.prompt_tokens + r.completion_tokens for r in results)
        stats = (
            f"{tokens:,} tokens · {sum(r.elapsed_s for r in results):.0f} s · "
            f"{sum(len(r.tool_trace) for r in results)} tool calls · "
        )
    skipped = len(plan.get("descriptive", []))
    st.caption(
        f"{len(results)} clauses checked · {stats}"
        "see them highlighted on the page in **4 · Document**"
        + (f" · {skipped} purely descriptive, not checked in detail" if skipped else "")
        + (f" · {plan['note']}" if plan.get("note") and dev() else "")
    )
    if saved.get("overall"):
        render_result(saved["overall"], None, retriever, True, sid)

    focus = ss("focus_clause")
    for r in results:
        clause = next(c for c in redacted if c.id == r.clause_id)
        if focus:
            expanded = base_id(r.clause_id) == focus
        else:
            expanded = r.worst_verdict in ("likely_invalid", "questionable")
        render_result(r, clause, retriever, expanded, sid)
    # Action step: a letter about the problem clauses, drafted from the findings only.
    decisions = cached_decisions(retriever.contract_type)
    overall = saved.get("overall")
    cited = {
        pid
        for r in [*results, *([overall] if overall else [])]
        for f in r.findings
        for pid in f.provision_ids
    }
    # readable citations for the letter and the report: "BGB-551" → "§ 551 BGB"
    citations = {
        p: (retriever.by_id.get(p) or decisions[p]).citation
        for p in cited
        if p in retriever.by_id or p in decisions
    }
    letter_panel(
        LetterWriter(
            OpenRouterClient(model=model()),
            saver,
            letter_thread(sid),
            budget=st.session_state["budget"],
            known_values=ss("redaction_mapping"),
        ),
        results,
        redacted,
        citations,
        retriever.contract_type,
        cached_memory().settings()["role"],
        ss("redaction_mapping") or {},
    )
    if focus:
        # scroll the focused clause into view (same-origin iframe → parent document)
        script = (
            "<script>const el = window.parent.document.getElementById('"
            + anchor_id(focus)
            + "'); if (el) { el.scrollIntoView({behavior: 'smooth', block: 'start'}); }</script>"
        )
        components.html(script, height=0)
        st.session_state["focus_clause"] = None

    if dev():
        with st.expander("Audit: exact requests sent to OpenRouter"):
            reqs = ss("analysis_requests") or []
            st.caption(
                f"{len(reqs)} requests. Each one contains the system prompt, the redacted "
                "clause, the context overview and the tool results so far — nothing else."
            )
            if reqs:
                idx = st.slider("Request", 1, len(reqs), len(reqs)) - 1
                st.json(reqs[idx], expanded=False)
    st.download_button(
        "Download report (PDF)",
        data=build_report_pdf(
            results,
            redacted,
            citations,
            overall,
            ss("source_name") or "",
            retriever.contract_type,
        ),
        file_name="contract_report.pdf",
        mime="application/pdf",
        help="Verdicts, sources, quotes and reasoning for every clause. Names stay redacted, "
        "so the report can be passed on.",
    )
    if not dev():
        return
    st.download_button(  # the raw results with tool traces, for developers
        "Download raw results (JSON)",
        data=json.dumps(
            {
                "source": ss("source_name"),
                "results": [r.model_dump() for r in results],
            },
            ensure_ascii=False,
            indent=2,
        ),
        file_name="contract_analysis.json",
        mime="application/json",
    )


# ================================================================ 4 · Document
def page_document() -> None:
    if ss("upload") is None:
        st.info(
            "The document view needs an uploaded PDF or image (pasted text has no pages). "
            "Upload a file in **1 · Upload**."
        )
        return
    if ss("redaction_mapping") is None:
        st.info(
            "Run the redaction in **2 · Redaction** first; the viewer shows the redacted pages."
        )
        return
    rf = ensure_redacted_file()
    if rf is None:
        return
    clauses = ss("clauses") or []
    if ss("regions") is None:
        st.session_state["regions"] = clause_regions(
            ss("document"), [c.id for c in clauses], pdf_bytes=rf.pdf
        )
    regions = ss("regions") or []
    results = ss("analysis") or []
    headings = {base_id(c.id): c.heading for c in clauses}
    located = {r.clause_id for r in regions}
    missing = [c.id for c in clauses if base_id(c.id) not in located]

    st.markdown(
        "The redacted pages with each clause highlighted by its verdict. **Hover** a clause for "
        "the short version, **click** it to open the full analysis."
        if results
        else "The redacted pages with the clauses outlined. Run **3 · Analysis** to colour them "
        "by verdict; hover shows the clause, click opens the analysis page."
    )
    if dev() and missing:
        st.caption("Not located on the page: " + ", ".join(missing))
    if not rf.verified:
        st.error("The redacted copy still contains readable values: " + ", ".join(rf.residual))

    clicked = document_viewer(
        rf.previews,
        build_regions(regions, results, headings),
        legend(include_unanalysed=not results or len(results) < len(located)),
        key="doc_viewer",
    )
    if clicked and clicked.get("ts") != ss("last_click_ts"):
        st.session_state["last_click_ts"] = clicked["ts"]
        st.session_state["focus_clause"] = clicked["clause_id"]
        if results:
            goto(P_ANALYSIS)
        st.info(f"{clicked['clause_id']} selected — run the analysis to see its verdict.")


# ================================================================ 5 · Ask
def page_chat() -> None:
    redacted = ss("redacted")
    if redacted:
        saved_session(redacted)  # restores a saved analysis after a restart
    results = ss("analysis") or []
    if not redacted:
        st.info(
            "Approve the redaction in **2 · Redaction** first; analysing the clauses is recommended too."
        )
        return
    if not api_ready():
        return
    st.markdown(
        "Ask about the contract. Answers are built with the same tools; every legal statement "
        "must cite a provision the tools returned, otherwise the answer is flagged."
    )
    chat = ss("chat")
    if chat is None:
        retriever = open_retriever()
        if retriever is None:
            return
        try:
            chat = ContractChat(
                redacted,
                results,
                retriever=retriever,
                contract_type=retriever.contract_type,
                case_law=get_case_law(retriever.contract_type),
                language=cached_memory().settings()["language"],
                llm=OpenRouterClient(model=model()),
                budget=st.session_state["budget"],
                checkpointer=cached_checkpointer(),
                thread_id=chat_thread(session_id(redacted, settings.contract_type)),
                known_values=ss("redaction_mapping"),
            )
        except Exception as exc:  # noqa: BLE001
            setup_error("The chat is not available right now.", f"Chat unavailable: {exc}")
            return
        st.session_state["chat"] = chat
    if chat.llm.model != model():  # model switched in the sidebar: keep the history
        chat.llm = OpenRouterClient(model=model())
    for turn in chat.history:
        with st.chat_message("user"):
            st.write(turn.question)
        with st.chat_message("assistant"):
            if turn.error:
                setup_error("This question could not be answered. Please try again.", turn.error)
            st.write(turn.answer.replace(NO_BASIS_MARKER, "*(no basis in the indexed statutes)*"))
            if turn.blocked:
                if dev():
                    st.error("Blocked · " + "; ".join(turn.block_reasons))
                else:
                    st.error("This answer was withheld by a safety check.")
            elif turn.unverified_ids:
                st.warning(
                    "Cites provisions that were not checked against the law text: "
                    + ", ".join(turn.unverified_ids)
                    + " — treat with caution."
                )
            elif turn.grounded and dev():
                st.caption(
                    "Grounded · cited "
                    + (", ".join(turn.cited_ids) or "nothing (no legal claim)")
                    + f" · {len(turn.tool_trace)} tool calls"
                )
            elif turn.grounded and turn.cited_ids:
                st.caption("Sources: " + ", ".join(turn.cited_ids))
    question = st.chat_input("e.g. Welche Klauseln benachteiligen den Mieter am stärksten?")
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"), st.spinner("Searching the statutes…"):
            chat.ask(question)
        st.rerun()


# ---------------------------------------------------------------- dispatch
{
    P_UPLOAD: page_upload,
    P_REDACT: page_redaction,
    P_ANALYSIS: page_analysis,
    P_DOCUMENT: page_document,
    P_ASK: page_chat,
    P_MEMORY: lambda: page_memory(cached_memory()),
}[page]()

page_footer()
