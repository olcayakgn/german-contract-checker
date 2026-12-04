"""Saved sessions: where LangGraph checkpoints live and how to find or delete one.

A session is one contract. It has up to three threads in the same SQLite file: the
analysis (progress and results), the follow-up chat (its history) and the letter draft. Only redacted text is
ever written there.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from ..config import settings
from ..redact.engine import RedactedClause, replace_known
from ..safety.injection import check_question
from .graph import contract_overall, contract_results, read_only_contract_graph


def open_checkpointer(path: Path | None = None) -> SqliteSaver:
    path = path or settings.sessions_db
    path.parent.mkdir(parents=True, exist_ok=True)
    # Streamlit runs each rerun on another thread; SqliteSaver guards the connection with a lock.
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


def session_id(clauses: list[RedactedClause], contract_type: str) -> str:
    """Fingerprint of the redacted contract, so the same upload finds its saved session."""
    h = hashlib.sha256(contract_type.encode())
    for c in clauses:
        h.update(f"\x00{c.id}\x00{c.text}".encode())
    return h.hexdigest()[:16]


def analysis_thread(sid: str) -> str:
    return f"analysis:{sid}"


def chat_thread(sid: str) -> str:
    return f"chat:{sid}"


def letter_thread(sid: str) -> str:
    return f"letter:{sid}"


def load_session(saver: SqliteSaver, sid: str) -> dict | None:
    """The saved analysis of a contract, or None if nothing is saved.

    Keys: `todo` (clause ids selected), `triage` (the plan), `results` (finished clauses,
    user marks applied), `overall` (the whole-contract check or None), `pending` (the first
    open `question` payload, else None), `waiting` (how many clauses wait for an answer)
    and `finished`.
    """
    graph = read_only_contract_graph(saver)
    snapshot = graph.get_state({"configurable": {"thread_id": analysis_thread(sid)}})
    if not snapshot.values:
        return None
    return {
        "todo": snapshot.values.get("todo", []),
        "triage": snapshot.values.get("triage") or {},
        "results": contract_results(snapshot.values),
        "overall": contract_overall(snapshot.values),
        "pending": snapshot.interrupts[0].value if snapshot.interrupts else None,
        "waiting": len(snapshot.interrupts),
        "finished": not snapshot.next,
    }


def mark_finding(
    saver: SqliteSaver,
    sid: str,
    key: str,
    wrong: bool,
    comment: str = "",
    known_values: dict[str, list[str]] | None = None,
) -> None:
    """Store, or withdraw, the user's "this is wrong" on one finding of a finished analysis.

    It never pauses the analysis and costs no model call. The comment is user text that
    phase 9 reads back, so it is redacted and scanned like a chat question.
    """
    graph = read_only_contract_graph(saver)
    config = {"configurable": {"thread_id": analysis_thread(sid)}}
    reviews = dict(graph.get_state(config).values.get("reviews") or {})
    reviews.pop(key, None)
    if wrong:
        text, scan = check_question(replace_known(comment, known_values or {}))
        reviews[key] = {"decision": "rejected", "comment": "" if scan.blocked else text}
    graph.update_state(config, {"reviews": reviews}, as_node="summarise")


def saved_threads(saver: SqliteSaver) -> set[str]:
    """Every thread in the file, including sessions of contracts that are not open now."""
    return {c.config["configurable"]["thread_id"] for c in saver.list(None)}


def delete_all_sessions(saver: SqliteSaver) -> None:
    for thread in saved_threads(saver):
        saver.delete_thread(thread)


def delete_session(saver: SqliteSaver, sid: str) -> None:
    for thread in (analysis_thread(sid), chat_thread(sid), letter_thread(sid)):
        saver.delete_thread(thread)
