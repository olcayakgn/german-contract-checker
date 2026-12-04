"""Tracing is off unless configured, and what a trace would contain is redacted."""

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from test_analysis import CLAUSES, ScriptedLLM
from test_sessions import turns

from contract_checker import tracing
from contract_checker.analysis import agent as agent_mod
from contract_checker.analysis.agent import ClauseAnalyzer
from contract_checker.config import settings
from contract_checker.rag.retriever import Retriever


class Recorder(BaseCallbackHandler):
    """Stands in for the Langfuse handler: records what a tracing tool would receive."""

    def __init__(self):
        self.names, self.payloads = [], []

    def on_chain_start(self, serialized, inputs, *, name=None, **kwargs):
        self.names.append(name)
        self.payloads.append(str(inputs))

    def on_chain_end(self, outputs, **kwargs):
        self.payloads.append(str(outputs))


def test_tracing_is_off_without_keys(monkeypatch):
    monkeypatch.setattr(settings, "langfuse_public_key", "")
    assert not tracing.enabled() and tracing.callbacks() == []
    tracing.flush()  # harmless when off


def test_mask_replaces_known_originals_before_anything_is_exported(monkeypatch):
    monkeypatch.setattr(tracing, "_known", {"[PERSON_1]": ["Erika Mustermann"]})
    data = {"messages": [{"content": "Brief von Erika Mustermann"}], "n": 3}
    assert tracing._mask(data=data) == {"messages": [{"content": "Brief von [PERSON_1]"}], "n": 3}


def test_a_trace_covers_every_step_and_holds_redacted_text_only(corpus_env, monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(agent_mod, "tracing_callbacks", lambda known: [recorder])
    retriever = Retriever("mini", cfg=corpus_env)
    retriever.build_index()
    llm = ScriptedLLM(turns("§ 3") + turns("§ 5"))
    agent = ClauseAnalyzer(
        retriever=retriever,
        llm=llm,
        contract_type="mini",
        max_concurrency=1,
        known_values={"[PERSON_1]": ["Erika Mustermann"]},
    )
    results = agent.analyze_contract(CLAUSES)
    assert len(results) == 2
    # the contract graph and the clause subgraph are both visible, node by node
    for node in ("contract analysis", "triage", "analyse_clause", "model", "tools", "finalise"):
        assert node in recorder.names, node
    traced = " ".join(recorder.payloads)
    assert "Grundmiete" in traced  # the redacted clause text is what gets traced
    assert "Mustermann" not in traced  # originals never enter graph state


def test_keys_without_the_optional_package_run_untraced(monkeypatch):
    monkeypatch.setattr(settings, "langfuse_public_key", "pk")
    monkeypatch.setattr(settings, "langfuse_secret_key", "sk")
    import builtins

    real_import = builtins.__import__

    def no_langfuse(name, *args, **kwargs):
        if name.startswith("langfuse"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_langfuse)
    assert tracing.callbacks() == []


@pytest.fixture(autouse=True)
def _reset():
    yield
    tracing._known.clear()
