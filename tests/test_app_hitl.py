"""The human-in-the-loop pauses, clicked through in the real Streamlit page.

The model is scripted and the law index is the mini corpus, so this needs no network.
"""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from test_analysis import CLAUSES, ScriptedLLM
from test_hitl import ASK, CALCULATE, INVALID, SEARCH

from contract_checker.config import PROJECT_ROOT, settings
from contract_checker.memory import Memory
from contract_checker.rag import retriever as retriever_mod
from contract_checker.rag.retriever import Retriever

DEPOSIT = [c for c in CLAUSES if c.id == "§ 5"]


@pytest.fixture
def app(corpus_env, monkeypatch):
    mini = Retriever("mini", cfg=corpus_env)
    mini.index.build(mini.provisions)
    llm = ScriptedLLM([ASK, SEARCH, CALCULATE, INVALID, "Deposit exceeds the cap."])
    monkeypatch.setattr(retriever_mod, "Retriever", lambda contract_type: mini)
    monkeypatch.setattr("contract_checker.analysis.llm.OpenRouterClient", lambda **kw: llm)
    monkeypatch.setattr(settings, "data_dir", corpus_env.data_dir)  # sessions.sqlite in tmp
    monkeypatch.setattr(settings, "contract_type", "mini")
    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    st.cache_resource.clear()  # checkpointer, memory and index of the previous test's tmp dir
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
    at.session_state["redacted"] = DEPOSIT
    at.session_state["redaction_mapping"] = {"[PERSON_1]": ["Erika Mustermann"]}
    at.session_state["pending_page"] = "3 · Analysis"
    return at.run(), llm


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_question_then_optional_feedback_in_the_ui(app):
    at, llm = app
    assert not at.exception
    button(at, "Analyse selected clauses").click().run()

    # 1. the agent's question is shown; answer it
    assert "Wann begann das Mietverhältnis?" in [m.value for m in at.markdown]
    at.text_input[0].set_value("Am 1.3.2020, sagt Erika Mustermann.")
    button(at, "Send answer").click().run()
    sent = next(m["content"] for m in llm.requests[1] if m["role"] == "tool")
    assert "[PERSON_1]" in sent and "Mustermann" not in sent

    # 2. the result is final at once, without a review form
    assert not at.exception
    assert at.session_state["analysis"][0].worst_verdict == "likely_invalid"

    # 3. marking the finding as wrong is optional, and can be undone
    at.text_input[0].set_value("Wurde später gesenkt.")
    button(at, "Save").click().run()
    finding = at.session_state["analysis"][0].findings[0]
    assert finding.review == "rejected" and finding.review_comment == "Wurde später gesenkt."
    assert any("Marked as wrong by you" in c.value for c in at.caption)
    # long-term memory got the summary of the contract and the note
    memory = Memory.open(settings.memory_db)
    assert memory.contracts()[0]["problems"] == ["§ 5 Mietsicherheit"]
    assert memory.feedback()[0]["comment"] == "Wurde später gesenkt."
    button(at, "Undo").click().run()
    assert at.session_state["analysis"][0].findings[0].review == ""
    assert memory.feedback() == []


def test_unsupported_contract_type_is_reported_and_can_be_overruled(app):
    at, llm = app
    llm.triage = '{"contract_type": "other", "descriptive": [], "reason": "Ein Kaufvertrag."}'
    button(at, "Analyse selected clauses").click().run()
    assert any("Detected contract type: other" in e.value for e in at.error)
    assert llm.requests == [] and not at.session_state["analysis"]

    button(at, "Check it as a mini contract anyway").click().run()
    assert not at.exception and not at.error
    assert "Wann begann das Mietverhältnis?" in [m.value for m in at.markdown]  # analysis runs


def test_memory_page_shows_and_saves_settings(app):
    at, _ = app
    at.session_state["pending_page"] = "Memory"
    at.run()
    assert not at.exception and "Your settings" in [s.value for s in at.subheader]
    at.selectbox(key="memory_role").set_value("tenant")
    button(at, "Save settings").click().run()
    assert not at.exception and Memory.open(settings.memory_db).settings()["role"] == "tenant"


def test_letter_is_drafted_and_approved_in_the_ui(app):
    at, llm = app
    button(at, "Analyse selected clauses").click().run()
    at.text_input[0].set_value("2020")
    button(at, "Send answer").click().run()
    assert "Letter to the other party" in [s.value for s in at.subheader]

    # the letter call has no tools; the scripted model answers it from `triage`
    llm.triage = "Sehr geehrte [PERSON_1],\n§ 5 widerspricht § 551 BGB.\nMit freundlichen Grüßen"
    button(at, "Draft a letter").click().run()
    assert not at.exception
    draft = at.text_area[0].value
    assert draft.startswith("Sehr geehrte Erika Mustermann")  # names restored for the user only
    assert "Mustermann" not in str(llm.plain_requests[-1])

    button(at, "Approve this letter").click().run()
    assert not at.exception and any("Nothing was sent" in s.value for s in at.success)
    assert at.code[0].value.startswith("Sehr geehrte Erika Mustermann")


def test_analysis_page_offers_the_report_as_pdf(app):
    at, _ = app
    button(at, "Analyse selected clauses").click().run()
    at.text_input[0].set_value("2020")
    button(at, "Send answer").click().run()
    assert not at.exception
    (download,) = [d for d in at.get("download_button") if "PDF" in d.label]
    assert download.label == "Download report (PDF)"
