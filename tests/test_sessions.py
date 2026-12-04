"""Short-term memory: checkpointed analysis and chat, with a scripted LLM and a temp database."""

import pytest
from test_analysis import CLAUSES, ScriptedLLM

from contract_checker.analysis.agent import ClauseAnalyzer
from contract_checker.analysis.chat import ContractChat
from contract_checker.analysis.sessions import (
    analysis_thread,
    chat_thread,
    delete_session,
    load_session,
    open_checkpointer,
    saved_threads,
    session_id,
)
from contract_checker.rag.retriever import Retriever

NO_BASIS = ("record_finding", {"verdict": "no_basis", "reasoning": "n/a"})


def turns(clause_id):
    """One clause: search (a finding needs a retrieved provision), record, final answer."""
    name, args = NO_BASIS
    return [[("search_law", {"query": "Miete"})], [(name, {**args, "clause_id": clause_id})], "ok"]


@pytest.fixture
def retriever(corpus_env):
    r = Retriever("mini", cfg=corpus_env)
    r.index.build(r.provisions)
    return r


class ClosesDuring(ScriptedLLM):
    """Behaves like the app being closed while the model is called for the n-th time."""

    def __init__(self, turns, call_no):
        super().__init__(turns)
        self.call_no = call_no

    def chat(self, messages, tools, temperature):
        if len(self.requests) + 1 == self.call_no:
            raise KeyboardInterrupt
        return super().chat(messages, tools, temperature)


def test_interrupted_analysis_resumes_where_it_stopped(retriever, tmp_path):
    db = tmp_path / "sessions.sqlite"
    sid = session_id(CLAUSES, "mini")
    thread = analysis_thread(sid)

    # First run: § 3 finishes (3 model calls), then the app "closes" in the middle of § 5,
    # after its search.
    first = ClosesDuring(turns("§ 3") + turns("§ 5"), call_no=5)
    agent = ClauseAnalyzer(
        retriever=retriever,
        llm=first,
        contract_type="mini",
        max_concurrency=1,
        checkpointer=open_checkpointer(db),
    )
    with pytest.raises(KeyboardInterrupt):
        agent.analyze_contract(CLAUSES, thread_id=thread)

    # A new process: new connection, new analyzer, new model client.
    saver = open_checkpointer(db)
    saved = load_session(saver, sid)
    assert saved["todo"] == ["§ 3", "§ 5"] and not saved["finished"] and not saved["pending"]
    assert [r.clause_id for r in saved["results"]] == ["§ 3"]

    second = ScriptedLLM(turns("§ 5")[1:])  # § 5 continues after its search
    seen = []
    agent2 = ClauseAnalyzer(
        retriever=retriever, llm=second, contract_type="mini", max_concurrency=1, checkpointer=saver
    )
    results = agent2.analyze_contract(
        CLAUSES, thread_id=thread, progress=lambda cid, n, total: seen.append((cid, n, total))
    )
    assert [r.clause_id for r in results] == ["§ 3", "§ 5"]
    assert all(r.findings[0].verified and not r.error for r in results)
    assert seen == [("§ 5", 2, 2)]  # § 3 was not analysed again
    # the half-done clause continued from its own checkpoint: one transcript, search included
    assert [m["role"] for m in second.requests[0]] == ["system", "user", "assistant", "tool"]
    assert "<clause>\nDer Mieter leistet" in second.requests[0][1]["content"]

    # Starting again on a finished thread is a fresh run, not a duplicate.
    third = ScriptedLLM(turns("§ 3") + turns("§ 5"))
    agent3 = ClauseAnalyzer(
        retriever=retriever, llm=third, contract_type="mini", max_concurrency=1, checkpointer=saver
    )
    assert len(agent3.analyze_contract(CLAUSES, thread_id=thread)) == 2

    assert saved_threads(saver) == {thread}
    delete_session(saver, sid)
    assert load_session(saver, sid) is None and not saved_threads(saver)


def test_checkpoint_holds_redacted_text_only(retriever, tmp_path):
    from contract_checker.redact.engine import Entity, RedactedClause

    db = tmp_path / "sessions.sqlite"
    secret = RedactedClause(
        "§ 1",
        "Parteien",
        "Vermieter ist [PERSON_1].",
        entities=[
            Entity("PERSON", "PERSON", "Erika Mustermann", "[PERSON_1]", 14, 24, 0.9, "test")
        ],
    )
    saver = open_checkpointer(db)
    agent = ClauseAnalyzer(
        retriever=retriever,
        llm=ScriptedLLM(turns("§ 1")),
        contract_type="mini",
        checkpointer=saver,
    )
    agent.analyze_contract([secret], thread_id="analysis:x")

    chat = ContractChat(
        [secret],
        [],
        retriever=retriever,
        llm=ScriptedLLM(["Dazu steht nichts im Vertrag."]),
        contract_type="mini",
        checkpointer=saver,
        thread_id="chat:x",
        known_values={"[PERSON_1]": ["Erika Mustermann"]},
    )
    answer = chat.ask("Darf Erika Mustermann die Miete erhöhen?")
    assert answer.question == "Darf [PERSON_1] die Miete erhöhen?"

    saver.conn.commit()
    stored = b"".join(f.read_bytes() for f in tmp_path.glob("sessions.sqlite*"))
    assert b"[PERSON_1]" in stored and b"Mustermann" not in stored


def test_chat_history_survives_a_restart(retriever, tmp_path):
    db = tmp_path / "sessions.sqlite"
    thread = chat_thread("abc")
    chat = ContractChat(
        CLAUSES,
        [],
        retriever=retriever,
        llm=ScriptedLLM(["Erste Antwort."]),
        contract_type="mini",
        checkpointer=open_checkpointer(db),
        thread_id=thread,
    )
    chat.ask("Erste Frage?")

    llm = ScriptedLLM(["Zweite Antwort."])
    reopened = ContractChat(
        CLAUSES,
        [],
        retriever=retriever,
        llm=llm,
        contract_type="mini",
        checkpointer=open_checkpointer(db),
        thread_id=thread,
    )
    assert [t.question for t in reopened.history] == ["Erste Frage?"]
    reopened.ask("Zweite Frage?")
    assert [t.answer for t in reopened.history] == ["Erste Antwort.", "Zweite Antwort."]
    # the earlier turn was sent to the model as context
    assert any(m["content"] == "Erste Antwort." for m in llm.requests[0])
