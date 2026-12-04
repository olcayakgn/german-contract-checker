"""Analysis-loop tests with a scripted LLM: no network, mini corpus, hashing embedder."""

import json

import pytest

from contract_checker.analysis.agent import ClauseAnalyzer
from contract_checker.analysis.llm import LLMReply, ToolCallRequest
from contract_checker.analysis.tools import (
    OPENAI_TOOLS,
    TOOLS,
    ToolContext,
    check_deposit_limit,
    dispatch,
    get_provision,
    list_indexed_laws,
    quote_matches,
    record_finding,
    search_law,
    statutory_notice_period,
    tool_names,
)
from contract_checker.rag.retriever import Retriever
from contract_checker.redact.engine import RedactedClause

BOILERPLATE_551 = "Eine zum Nachteil des Mieters abweichende Vereinbarung ist unwirksam."
QUOTE_551 = (
    "so darf diese vorbehaltlich des Absatzes 3 Satz 4 höchstens das Dreifache der auf einen "
    "Monat entfallenden Miete ohne die als Pauschale oder als Vorauszahlung ausgewiesenen "
    "Betriebskosten betragen.\n" + BOILERPLATE_551
)
SUBJ = "The clause fixes the deposit amount; § 551 Abs. 1 caps deposits at three monthly rents."


@pytest.fixture
def retriever(corpus_env):
    r = Retriever("mini", cfg=corpus_env)
    r.index.build(r.provisions)
    return r


@pytest.fixture
def ctx(retriever):
    return ToolContext(retriever, "§ 5", "Der Mieter leistet eine Kaution von vier Monatsmieten.")


# ----------------------------------------------------------------------------- tool registry
def test_six_tools_are_exposed_with_schemas():
    names = [t["function"]["name"] for t in OPENAI_TOOLS]
    assert names == [
        "search_law",
        "get_provision",
        "list_indexed_laws",
        "check_deposit_limit",
        "statutory_notice_period",
        "record_finding",
    ]
    for t in OPENAI_TOOLS:
        assert t["type"] == "function" and t["function"]["parameters"]["type"] == "object"
    # the calculators depend on the contract type; everything else is shared
    employment = tool_names("employment")
    assert employment[:3] == names[:3] and employment[-1] == "record_finding"
    assert employment[3:-1] == [
        "employment_notice_period",
        "check_probation_period",
        "minimum_holiday_entitlement",
        "check_minimum_wage",
    ]
    # the case-law tools are offered only where court decisions are indexed
    assert "search_case_law" not in names
    assert tool_names("tenancy", case_law=True)[2:4] == ["search_case_law", "get_decision"]
    assert set(TOOLS) == set(names) | set(employment) | {"search_case_law", "get_decision"}


# ----------------------------------------------------------------------------- lookup tools
def test_search_and_get_record_retrieved_ids(ctx):
    out = search_law(ctx, "Sicherheit höchstens das Dreifache der Miete", top_k=2)
    assert out["results"][0]["id"] == "BGB-551"
    assert "BGB-551" in ctx.retrieved
    assert "Dreifache" in out["results"][0]["text"]

    got = get_provision(ctx, "bgb", "§ 556a")
    assert got["id"] == "BGB-556a" and "BGB-556a" in ctx.retrieved
    missing = get_provision(ctx, "KSchG", "1")
    assert "error" in missing and missing["indexed_laws"] == ["BGB"]

    laws = list_indexed_laws(ctx)
    assert laws["laws"][0]["abbrev"] == "BGB"


# ----------------------------------------------------------------------------- calculators
def test_deposit_calculator_returns_basis(ctx):
    out = check_deposit_limit(ctx, 5800, 1450)
    assert out["deposit_in_monthly_rents"] == 4.0 and out["within_limit"] is False
    assert out["excess_eur"] == 1450.0 and out["basis_id"] == "BGB-551"
    assert "BGB-551" in ctx.retrieved  # calculator output is citable
    assert check_deposit_limit(ctx, 2900, 1450)["within_limit"] is True
    assert "error" in check_deposit_limit(ctx, 100, 0)


def test_notice_period_calculator(ctx):
    # § 573c is not in the mini corpus → grounded result impossible, says so
    out = statutory_notice_period(ctx, "2020-01-01", "2026-06-01", "landlord")
    assert "error" in out and "not indexed" in out["error"]


def test_notice_period_logic(ctx, monkeypatch):
    p551 = ctx.retriever.get("BGB", "551")
    monkeypatch.setattr(ctx.retriever, "get", lambda law, sec: p551)  # pretend § 573c exists
    assert (
        statutory_notice_period(ctx, "01.01.2020", "01.06.2026", "landlord")[
            "statutory_notice_months"
        ]
        == 6
    )
    assert (
        statutory_notice_period(ctx, "2015-01-01", "2026-06-01", "landlord")[
            "statutory_notice_months"
        ]
        == 9
    )
    assert (
        statutory_notice_period(ctx, "2025-01-01", "2026-06-01", "landlord")[
            "statutory_notice_months"
        ]
        == 3
    )
    assert (
        statutory_notice_period(ctx, "2015-01-01", "2026-06-01", "tenant")[
            "statutory_notice_months"
        ]
        == 3
    )
    assert "error" in statutory_notice_period(ctx, "nonsense", "2026-06-01", "tenant")
    assert "error" in statutory_notice_period(ctx, "2015-01-01", "2026-06-01", "bank")


# ----------------------------------------------------------------------------- record_finding
def test_record_requires_prior_retrieval(ctx):
    out = record_finding(ctx, "§ 5", "likely_invalid", ["BGB-551"], QUOTE_551, "x", SUBJ)
    assert out["accepted"] is False and any("search_law first" in p for p in out["problems"])


def test_record_rejects_unknown_ids_and_bad_quotes(ctx):
    search_law(ctx, "Sicherheit Dreifache Miete", top_k=1)
    bad_id = record_finding(ctx, "§ 5", "likely_invalid", ["BGB-999"], QUOTE_551, "r", SUBJ)
    assert not bad_id["accepted"] and "not returned by any tool" in bad_id["problems"][0]
    bad_quote = record_finding(
        ctx,
        "§ 5",
        "likely_invalid",
        ["BGB-551"],
        "Dieser Satz steht nirgends im Gesetz.",
        "r",
        SUBJ,
    )
    assert not bad_quote["accepted"] and "not found verbatim" in bad_quote["problems"][0]
    wrong_clause = record_finding(ctx, "§ 6", "likely_invalid", ["BGB-551"], QUOTE_551, "r", SUBJ)
    assert not wrong_clause["accepted"] and "clause_id" in wrong_clause["problems"][0]
    no_ids = record_finding(ctx, "§ 5", "questionable", [], QUOTE_551, "r", SUBJ)
    assert not no_ids["accepted"]
    bad_verdict = record_finding(ctx, "§ 5", "illegal", ["BGB-551"], QUOTE_551, "r")
    assert not bad_verdict["accepted"]
    assert len(ctx.rejections) == 5 and ctx.findings == []


def test_record_accepts_list_valued_text_arguments(ctx):
    """gpt-4.1-mini sends 'one sentence per line' as a JSON array; that must not crash."""
    search_law(ctx, "Sicherheit Dreifache Miete", top_k=1)
    check_deposit_limit(ctx, 5800, 1450)
    ok = record_finding(
        ctx, "§ 5", "likely_invalid", ["BGB-551"], QUOTE_551.split("\n"), ["Four rents."], [SUBJ]
    )
    assert ok == {"accepted": True, "finding_number": 1}
    assert ctx.findings[0].quote == QUOTE_551 and ctx.findings[0].reasoning == "Four rents."
    via_dispatch = dispatch(
        ctx,
        "record_finding",
        {
            "clause_id": "§ 5",
            "verdict": "no_basis",
            "provision_ids": [],
            "quote": [],
            "reasoning": ["nothing", "applies"],
        },
    )
    assert via_dispatch["accepted"] and ctx.findings[-1].reasoning == "nothing applies"


def test_record_accepts_grounded_finding_and_no_basis(ctx):
    search_law(ctx, "Sicherheit Dreifache Miete", top_k=1)
    check_deposit_limit(ctx, 5800, 1450)
    ok = record_finding(
        ctx, "§ 5", "likely_invalid", ["BGB-551"], QUOTE_551, "Four rents exceed the cap.", SUBJ
    )
    assert ok == {"accepted": True, "finding_number": 1}
    # quote with different whitespace / small slip still matches (fuzzy)
    ok2 = record_finding(
        ctx,
        "§ 5",
        "questionable",
        ["BGB-551"],
        QUOTE_551.upper().replace(" ", "  "),  # case/whitespace variations still match
        "r",
        SUBJ,
    )
    assert ok2["accepted"]
    nb = record_finding(ctx, "§ 5", "no_basis", [], "", "Nothing retrieved addresses pets.")
    assert nb["accepted"] and ctx.findings[-1].verdict == "no_basis"
    assert ctx.findings[0].provision_ids == ["BGB-551"] and ctx.findings[0].verified


def test_quote_matching_rules():
    text = "(1) Hat der Mieter dem Vermieter Sicherheit zu leisten, so darf diese höchstens das Dreifache betragen."
    assert quote_matches("höchstens das Dreifache betragen", text)
    assert quote_matches("HÖCHSTENS   das dreifache betragen.", text)
    assert not quote_matches("Dreifache", text)  # too short to count as a quote
    assert not quote_matches("vierfache Miete ist zulässig und üblich", text)


def test_dispatch_handles_unknown_tool_and_bad_args(ctx):
    assert "unknown tool" in dispatch(ctx, "nope", {})["error"]
    assert "bad arguments" in dispatch(ctx, "get_provision", {"law": "BGB"})["error"]


# ----------------------------------------------------------------------------- scripted agent loop
class ScriptedLLM:
    """Replays a list of turns; each turn is either tool calls or final text."""

    model = "scripted/test-model"

    # Reply to the planning call (the only call without tools); not one of the turns.
    triage = '{"contract_type": "mini", "descriptive": []}'

    def __init__(self, turns):
        self.turns = list(turns)
        self.requests: list[list[dict]] = []
        self.plain_requests: list[list[dict]] = []

    def chat(self, messages, tools, temperature):
        if not tools:
            self.plain_requests.append([dict(m) for m in messages])
            return LLMReply(content=self.triage, raw_assistant_message={})
        self.requests.append([dict(m) for m in messages])
        turn = self.turns.pop(0) if self.turns else "Done."
        if isinstance(turn, str):
            return LLMReply(
                content=turn, raw_assistant_message={"role": "assistant", "content": turn}
            )
        calls = [
            ToolCallRequest(f"call_{i}", name, json.dumps(args))
            for i, (name, args) in enumerate(turn)
        ]
        raw = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments_json},
                }
                for c in calls
            ],
        }
        return LLMReply(
            content=None,
            tool_calls=calls,
            prompt_tokens=100,
            completion_tokens=20,
            raw_assistant_message=raw,
        )


CLAUSES = [
    RedactedClause("Präambel", "", "zwischen [PERSON_1] und [PERSON_2]"),
    RedactedClause("§ 3", "Miete", "(1) Die monatliche Grundmiete beträgt 1.450,00 EUR."),
    RedactedClause(
        "§ 5",
        "Mietsicherheit",
        "Der Mieter leistet eine Kaution von vier Monatsgrundmieten, somit 5.800,00 EUR.",
    ),
]


def test_agent_loop_happy_path(retriever):
    llm = ScriptedLLM(
        [
            [("search_law", {"query": "Kaution Mietsicherheit Höhe", "top_k": 2})],
            [("check_deposit_limit", {"deposit_eur": 5800, "monthly_net_rent_eur": 1450})],
            [
                (
                    "record_finding",
                    {
                        "clause_id": "§ 5",
                        "verdict": "likely_invalid",
                        "provision_ids": ["BGB-551"],
                        "quote": QUOTE_551,
                        "reasoning": "4 > 3 monthly rents.",
                        "subject_match": SUBJ,
                    },
                )
            ],
            "Deposit exceeds the statutory cap.",
        ]
    )
    agent = ClauseAnalyzer(retriever=retriever, llm=llm, contract_type="mini", language="en")
    res = agent.analyze_clause(CLAUSES[2], CLAUSES)
    assert res.error == "" and res.iterations == 4
    assert [t.name for t in res.tool_trace] == [
        "search_law",
        "check_deposit_limit",
        "record_finding",
    ]
    assert all(t.ok for t in res.tool_trace)
    assert res.findings[0].verdict == "likely_invalid" and res.findings[0].provision_ids == [
        "BGB-551"
    ]
    assert res.summary == "Deposit exceeds the statutory cap."
    assert res.retrieved_ids == ["BGB-551"] or "BGB-551" in res.retrieved_ids
    assert res.prompt_tokens == 300 and res.worst_verdict == "likely_invalid"
    # the transcript carried the redacted clause and the context overview, nothing else
    first = llm.requests[0]
    assert (
        first[0]["role"] == "system" and "only source of law is the tool set" in first[0]["content"]
    )
    assert "5.800,00 EUR" in first[1]["content"] and "§ 3 Miete" in first[1]["content"]
    assert "[PERSON_1]" in first[1]["content"]  # overview is redacted text too
    # request log captured every call
    assert len(agent.request_log) == 4 and agent.request_log[0].tools[0] == "search_law"


def test_agent_rejection_then_fix(retriever):
    llm = ScriptedLLM(
        [
            [
                (
                    "record_finding",
                    {
                        "clause_id": "§ 5",
                        "verdict": "likely_invalid",
                        "provision_ids": ["BGB-551"],
                        "quote": QUOTE_551,
                        "reasoning": "from memory",
                        "subject_match": SUBJ,
                    },
                )
            ],
            [("search_law", {"query": "Sicherheit Dreifache"})],
            [("check_deposit_limit", {"deposit_eur": 5800, "monthly_net_rent_eur": 1450})],
            [
                (
                    "record_finding",
                    {
                        "clause_id": "§ 5",
                        "verdict": "likely_invalid",
                        "provision_ids": ["BGB-551"],
                        "quote": QUOTE_551,
                        "reasoning": "now grounded",
                        "subject_match": SUBJ,
                    },
                )
            ],
            "Done.",
        ]
    )
    agent = ClauseAnalyzer(retriever=retriever, llm=llm, contract_type="mini")
    res = agent.analyze_clause(CLAUSES[2], CLAUSES)
    assert res.tool_trace[0].ok is False and "search_law first" in res.rejected_findings[0]
    assert len(res.findings) == 1 and res.findings[0].reasoning == "now grounded"


def test_agent_nudges_once_then_falls_back_to_unverified_no_basis(retriever):
    llm = ScriptedLLM(["I think it is fine.", "Still fine."])
    agent = ClauseAnalyzer(retriever=retriever, llm=llm, contract_type="mini")
    res = agent.analyze_clause(CLAUSES[1], CLAUSES)
    assert res.iterations == 2
    assert res.findings[0].verdict == "no_basis" and res.findings[0].verified is False
    assert any(
        "not recorded a finding" in m.get("content", "")
        for m in llm.requests[1]
        if m["role"] == "user"
    )


def test_agent_iteration_cap_and_contract_run(retriever):
    endless = ScriptedLLM([[("list_indexed_laws", {})]] * 20)
    agent = ClauseAnalyzer(retriever=retriever, llm=endless, contract_type="mini", max_iterations=3)
    res = agent.analyze_clause(CLAUSES[1], CLAUSES)
    assert res.iterations == 3 and "stopped after 3" in res.error

    seen = []
    llm = ScriptedLLM(
        [
            [("search_law", {"query": "Miete"})],
            [
                (
                    "record_finding",
                    {
                        "clause_id": "§ 3",
                        "verdict": "no_basis",
                        "reasoning": "nothing on amount",
                        "subject_match": SUBJ,
                    },
                )
            ],
            "ok",
            [("search_law", {"query": "Sicherheit"})],
            [("check_deposit_limit", {"deposit_eur": 5800, "monthly_net_rent_eur": 1450})],
            [
                (
                    "record_finding",
                    {
                        "clause_id": "§ 5",
                        "verdict": "likely_invalid",
                        "provision_ids": ["BGB-551"],
                        "quote": QUOTE_551,
                        "reasoning": "cap",
                        "subject_match": SUBJ,
                    },
                )
            ],
            "ok",
        ]
    )
    # one clause at a time: the scripted turns are in clause order
    agent = ClauseAnalyzer(retriever=retriever, llm=llm, contract_type="mini", max_concurrency=1)
    results = agent.analyze_contract(
        CLAUSES, progress=lambda cid, n, total: seen.append((cid, n, total))
    )
    assert [r.clause_id for r in results] == ["§ 3", "§ 5"]  # Präambel skipped by default
    assert seen == [("§ 3", 1, 2), ("§ 5", 2, 2)]
    assert [r.worst_verdict for r in results] == ["no_basis", "likely_invalid"]


def test_llm_exception_is_captured_not_raised(retriever):
    class Boom:
        model = "boom"

        def chat(self, *a, **k):
            raise RuntimeError("502 from provider")

    agent = ClauseAnalyzer(retriever=retriever, llm=Boom(), contract_type="mini")
    res = agent.analyze_clause(CLAUSES[1], CLAUSES)
    assert "502" in res.error and res.findings == []


# ----------------------------------------------------------------------------- lessons from the first real run
def test_multi_line_quote_with_labels_is_verified_per_segment(ctx):
    from contract_checker.analysis.tools import quote_segments, verify_quote

    search_law(ctx, "Sicherheit Dreifache Miete", top_k=2)
    check_deposit_limit(ctx, 5800, 1450)
    quote = (
        "§ 551 Abs. 4: Eine zum Nachteil des Mieters abweichende Vereinbarung ist unwirksam.\n"
        "§ 551 Abs. 2 BGB: Die erste Teilzahlung ist zu Beginn des Mietverhältnisses fällig."
    )
    assert quote_segments(quote) == [
        "Eine zum Nachteil des Mieters abweichende Vereinbarung ist unwirksam.",
        "Die erste Teilzahlung ist zu Beginn des Mietverhältnisses fällig.",
    ]
    assert verify_quote(quote, [ctx.retrieved["BGB-551"]]) == []
    ok = record_finding(
        ctx, "§ 5", "likely_invalid", ["BGB-551"], quote, "two sentences, labelled", SUBJ
    )
    assert ok["accepted"]


def test_rejection_hint_names_closest_real_sentence(ctx):
    search_law(ctx, "Sicherheit Dreifache Miete", top_k=1)
    paraphrase = "Jede Vereinbarung zum Nachteil des Mieters ist unwirksam und nichtig."
    out = record_finding(ctx, "§ 5", "likely_invalid", ["BGB-551"], paraphrase, "r", SUBJ)
    assert not out["accepted"]
    assert "Closest actual sentence in BGB-551" in out["problems"][0]
    assert "abweichende Vereinbarung ist unwirksam" in out["problems"][0]


def test_calculator_is_required_once_for_deposit_clauses(ctx):
    """The clause fixes a deposit ("vier Monatsmieten"): recording without the calculator
    is sent back once, with the tool named; after the call (or on the retry) it goes through."""
    search_law(ctx, "Sicherheit Dreifache Miete", top_k=1)
    first = record_finding(ctx, "§ 5", "likely_invalid", ["BGB-551"], QUOTE_551, "r", SUBJ)
    assert not first["accepted"] and "check_deposit_limit" in first["problems"][0]
    check_deposit_limit(ctx, 5800, 1450)
    second = record_finding(ctx, "§ 5", "likely_invalid", ["BGB-551"], QUOTE_551, "r", SUBJ)
    assert second["accepted"]
    # a descriptive clause without figures never triggers it
    other = ToolContext(ctx.retriever, "§ 1", "Vermietet wird die Wohnung im 3. Obergeschoss.")
    search_law(other, "Sicherheit Dreifache Miete", top_k=1)
    assert record_finding(other, "§ 1", "questionable", ["BGB-551"], QUOTE_551, "r", SUBJ)[
        "accepted"
    ]


def test_plausibility_nudge_fires_once(ctx):
    search_law(ctx, "Sicherheit Dreifache Miete", top_k=1)
    check_deposit_limit(ctx, 5800, 1450)
    first = record_finding(ctx, "§ 5", "compliant", ["BGB-551"], QUOTE_551, "fine", SUBJ)
    assert not first["accepted"] and "plausibility" in first["problems"][0]
    second = record_finding(
        ctx,
        "§ 5",
        "compliant",
        ["BGB-551"],
        QUOTE_551,
        "clause is outside: tenant pays nothing",
        SUBJ,
    )
    assert second["accepted"]  # the model insisted, its reasoning is on record


def test_agb_control_alone_cannot_carry_likely_invalid(ctx):
    from contract_checker.analysis.tools import _AGB_CONTROL

    assert all(
        _AGB_CONTROL.match(x) for x in ["BGB-305", "BGB-305c", "BGB-307", "BGB-309", "BGB-310"]
    )
    assert not any(_AGB_CONTROL.match(x) for x in ["BGB-311", "BGB-535", "BGB-3070", "WoVermRG-3"])


def test_plausibility_nudge_ignores_consequence_language(ctx):
    """§ 306 Abs. 1 contains 'unwirksam' but declares nothing invalid; a severability clause
    recorded as compliant on it must not be pushed towards likely_invalid."""
    from contract_checker.analysis.tools import _INVALIDATING

    sev = (
        "(1) Sind Allgemeine Geschäftsbedingungen ganz oder teilweise nicht Vertragsbestandteil "
        "geworden oder unwirksam, so bleibt der Vertrag im Übrigen wirksam."
    )
    assert not _INVALIDATING.search(sev)
    assert _INVALIDATING.search(
        "Eine zum Nachteil des Mieters abweichende Vereinbarung ist unwirksam."
    )
    assert _INVALIDATING.search(
        "Der Vermieter kann sich ferner nicht auf eine Vereinbarung berufen, nach der das "
        "Mietverhältnis zum Nachteil des Mieters auflösend bedingt ist."
    )


def test_search_results_are_previews_with_matched_text(ctx, monkeypatch):
    import contract_checker.analysis.tools as tools_mod

    monkeypatch.setattr(tools_mod, "SEARCH_PREVIEW_CHARS", 80)
    out = search_law(ctx, "Sicherheit Dreifache Miete", top_k=1)
    r = out["results"][0]
    assert "more characters: call get_provision" in r["text"]
    assert "matched_text" in r and len(r["matched_text"]) > 80
    full = get_provision(ctx, "BGB", "551")
    assert "more characters" not in full["text"]


def test_agent_blocks_identical_rejected_calls(retriever):
    bad = (
        "record_finding",
        {
            "clause_id": "§ 5",
            "verdict": "likely_invalid",
            "provision_ids": ["BGB-551"],
            "quote": "Paraphrase ohne Treffer im Gesetz.",
            "reasoning": "r",
            "subject_match": SUBJ,
        },
    )
    good = (
        "record_finding",
        {
            "clause_id": "§ 5",
            "verdict": "likely_invalid",
            "provision_ids": ["BGB-551"],
            "quote": QUOTE_551,
            "reasoning": "r",
            "subject_match": SUBJ,
        },
    )
    llm = ScriptedLLM(
        [
            [("search_law", {"query": "Sicherheit"})],
            [("check_deposit_limit", {"deposit_eur": 5800, "monthly_net_rent_eur": 1450})],
            [bad],
            [bad],
            [good],
            "done",
        ]
    )
    agent = ClauseAnalyzer(retriever=retriever, llm=llm, contract_type="mini")
    res = agent.analyze_clause(CLAUSES[2], CLAUSES)
    trace = [t for t in res.tool_trace if t.name == "record_finding"]
    assert trace[0].ok is False and "not found verbatim" in trace[0].result["problems"][0]
    assert trace[1].ok is False and "already rejected" in trace[1].result["problems"][0]
    assert trace[2].ok is True and len(res.findings) == 1


def test_subject_match_required_and_boilerplate_nudge(ctx):
    search_law(ctx, "Sicherheit Dreifache Miete", top_k=1)
    check_deposit_limit(ctx, 5800, 1450)
    missing = record_finding(ctx, "§ 5", "likely_invalid", ["BGB-551"], QUOTE_551, "r")
    assert not missing["accepted"] and "subject_match is required" in missing["problems"][0]
    only_bp = record_finding(ctx, "§ 5", "likely_invalid", ["BGB-551"], BOILERPLATE_551, "r", SUBJ)
    assert (
        not only_bp["accepted"]
        and "only contains the invalidity sentence" in only_bp["problems"][0]
    )
    again = record_finding(ctx, "§ 5", "likely_invalid", ["BGB-551"], BOILERPLATE_551, "r", SUBJ)
    assert again["accepted"]  # nudge fires once; the model's choice stands
    nb = record_finding(
        ctx, "§ 5", "no_basis", [], "", "nothing on this"
    )  # no subject_match needed
    assert nb["accepted"]
    assert ctx.findings[0].subject_match == SUBJ


def test_search_does_not_resend_known_texts(ctx):
    first = search_law(ctx, "Sicherheit Dreifache Miete", top_k=2)
    second = search_law(ctx, "Sicherheit Dreifache Miete", top_k=2)
    assert first["results"][0]["text"] != "(already returned above)"
    assert all(r["text"] == "(already returned above)" for r in second["results"])
    assert (
        get_provision(ctx, "BGB", "551")["text"] != "(already returned above)"
    )  # explicit fetch is full


# ----------------------------------------------------------------------------- grounded chat
def test_chat_grounded_answer_and_unverified_citation(retriever):
    from contract_checker.analysis.chat import NO_BASIS_MARKER, ContractChat
    from contract_checker.analysis.schemas import ClauseAnalysis, Finding

    results = [
        ClauseAnalysis(
            clause_id="§ 5",
            heading="Mietsicherheit",
            findings=[
                Finding(
                    clause_id="§ 5",
                    verdict="likely_invalid",
                    provision_ids=["BGB-551"],
                    reasoning="4 > 3",
                )
            ],
        )
    ]
    llm = ScriptedLLM(
        [
            [("search_law", {"query": "Sicherheit Dreifache"})],
            "Die Kaution darf höchstens drei Monatsmieten betragen [BGB-551].",
            "Haustiere: " + NO_BASIS_MARKER,
            "Das steht in [BGB-999].",
        ]
    )
    chat = ContractChat(CLAUSES, results, retriever=retriever, llm=llm, contract_type="mini")
    a1 = chat.ask("Wie hoch darf die Kaution sein?")
    assert a1.grounded and a1.cited_ids == ["BGB-551"] and a1.tool_trace[0].name == "search_law"
    sys_msg, data_msg = llm.requests[0][0]["content"], llm.requests[0][1]["content"]
    assert "[§ 5] Mietsicherheit" not in sys_msg  # contract data is not in the system prompt
    assert "[§ 5] Mietsicherheit" in data_msg and "- § 5: likely_invalid ([BGB-551])" in data_msg
    assert llm.requests[0][1]["role"] == "user" and llm.requests[0][2]["role"] == "assistant"

    a2 = chat.ask("Darf der Vermieter Haustiere verbieten?")
    assert a2.grounded and a2.cited_ids == [] and NO_BASIS_MARKER in a2.answer
    # history is passed as plain text
    assert any(m["role"] == "assistant" and "[BGB-551]" in m["content"] for m in llm.requests[-1])

    a3 = chat.ask("Und die Kündigungsfrist?")
    assert not a3.grounded and a3.unverified_ids == ["BGB-999"]
    assert len(chat.history) == 3 and len(chat.request_log) == 4


def test_malformed_tool_arguments_are_repaired_and_the_clause_goes_on(retriever):
    """A real run ended a clause because the model sent broken JSON for a long quote and the
    transcript with it could not be sent back. Now the call is answered with an error."""

    class BrokenOnce(ScriptedLLM):
        def chat(self, messages, tools, temperature):
            reply = super().chat(messages, tools, temperature)
            if len(self.requests) == 2:  # the record_finding call arrives with broken JSON
                broken = '{"clause_id": "§ 5", "quote": "unterminated'
                reply.tool_calls[0].arguments_json = broken
                reply.raw_assistant_message["tool_calls"][0]["function"]["arguments"] = broken
            return reply

    record = (
        "record_finding",
        {"clause_id": "§ 5", "verdict": "no_basis", "reasoning": "nothing fits"},
    )
    llm = BrokenOnce([[("search_law", {"query": "Kaution"})], [record], [record], "ok"])
    agent = ClauseAnalyzer(retriever=retriever, llm=llm, contract_type="mini")
    res = agent.analyze_clause(CLAUSES[2])
    assert res.error == "" and res.findings[0].verified
    assert "not valid JSON" in res.tool_trace[1].result["error"]
    # every tool call in the transcript that goes back to the provider is valid JSON
    for message in llm.requests[-1]:
        for call in message.get("tool_calls") or []:
            json.loads(call["function"]["arguments"])


def test_empty_model_reply_is_given_content_before_it_goes_back_to_the_provider():
    from contract_checker.analysis.graph import repair_tool_calls

    assert repair_tool_calls({"role": "assistant", "content": None})["content"] == "(no answer)"
    kept = {"role": "assistant", "content": "Done."}
    assert repair_tool_calls(kept) is kept
