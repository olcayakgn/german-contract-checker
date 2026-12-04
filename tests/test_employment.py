"""Employment contracts: statutes, calculators, type-dependent tools and prompt."""

import json
from pathlib import Path

import pytest
from test_analysis import ScriptedLLM

from contract_checker.analysis.agent import ClauseAnalyzer
from contract_checker.analysis.calculators import (
    check_minimum_wage,
    check_probation_period,
    employment_notice_period,
    minimum_holiday_entitlement,
)
from contract_checker.analysis.tools import ToolContext, dispatch, record_finding, search_law
from contract_checker.config import Settings
from contract_checker.ingest import sources as sources_mod
from contract_checker.ingest.sources import EMPLOYMENT_SOURCES, LawSource
from contract_checker.intake.segment import segment_contract
from contract_checker.rag.retriever import Retriever
from contract_checker.redact.engine import RedactedClause

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def retriever(tmp_path, monkeypatch):
    """A small employment corpus with real statute texts, hashing embedder, no network."""
    rows = [json.loads(line) for line in (FIXTURES / "mini_employment.jsonl").open()]
    cfg = Settings(data_dir=tmp_path / "data", embedding_model="hashing", top_k=3, _env_file=None)
    cfg.ensure_dirs()
    sources = []
    for slug in dict.fromkeys(r["slug"] for r in rows):
        mine = [r for r in rows if r["slug"] == slug]
        (cfg.laws_processed_dir / f"{slug}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mine)
        )
        sources.append(LawSource(slug, mine[0]["law"], mine[0]["law_title"], ("employment",)))
    monkeypatch.setitem(sources_mod.SOURCES_BY_CONTRACT_TYPE, "employment", tuple(sources))
    r = Retriever("employment", cfg=cfg)
    r.build_index()
    return r


@pytest.fixture
def ctx(retriever):
    return ToolContext(retriever, "§ 2", "Die ersten neun Monate gelten als Probezeit.")


def test_registry_has_the_confirmed_statutes_and_a_bgb_focus():
    abbrevs = [s.abbrev for s in EMPLOYMENT_SOURCES]
    assert abbrevs == [
        "BGB",
        "KSchG",
        "TzBfG",
        "ArbZG",
        "BUrlG",
        "MiLoG",
        "MiLoV4",
        "MiLoV5",
        "NachwG",
        "EntgFG",
        "AGG",
        "GewO",
    ]
    bgb = EMPLOYMENT_SOURCES[0]
    assert bgb.in_focus("622") and bgb.in_focus("307") and not bgb.in_focus("551")


def test_notice_period_steps_are_read_from_the_statute(ctx):
    long = employment_notice_period(ctx, "2015-01-01", "2026-06-01", "employer")
    assert long["statutory_notice_months"] == 4 and long["basis_id"] == "BGB-622"
    assert employment_notice_period(ctx, "2015-01-01", "2026-06-01", "employee")[
        "statutory_notice_period"
    ].startswith("four weeks")
    probation = employment_notice_period(ctx, "2026-01-01", "2026-03-01", "employer", True)
    assert probation["statutory_notice_period"].startswith("two weeks")
    assert "error" in employment_notice_period(ctx, "2026-01-01", "2026-03-01", "tenant")
    assert "BGB-622" in ctx.retrieved  # citable like a search result


def test_probation_holiday_and_wage_calculators(ctx):
    probation = check_probation_period(ctx, 9)
    assert probation["statutory_max_months"] == 6 and not probation["within_limit"]

    holiday = minimum_holiday_entitlement(ctx, 5, agreed_days=18)
    assert holiday["statutory_minimum_days"] == 20.0 and not holiday["meets_minimum"]
    assert holiday["basis_id"] == "BUrlG-3"

    # the rate comes from the regulation in force on the date, not from a constant
    wage = check_minimum_wage(ctx, "2027-02-01", hourly_gross_eur=12.5)
    assert wage["minimum_wage_eur"] == 14.6 and not wage["meets_minimum"]
    assert wage["basis_id"] == "MiLoV5-1"
    older = check_minimum_wage(ctx, "2023-05-01", monthly_gross_eur=2080, weekly_hours=40)
    assert older["minimum_wage_eur"] == 12.0 and older["basis_id"] == "MiLoG-1"
    assert older["hourly_gross_eur"] == 12.0 and older["meets_minimum"]
    assert "error" in check_minimum_wage(ctx, "2027-02-01")


def test_calculator_reports_changed_statute_text_instead_of_guessing(ctx, retriever):
    retriever.by_id["BUrlG-3"].text = "Der Urlaub beträgt jährlich vier Wochen."
    out = minimum_holiday_entitlement(ctx, 5)
    assert "does not have the expected wording" in out["error"]


def test_calculator_rule_and_tool_set_follow_the_contract_type(ctx):
    ctx.retrieved["BGB-622"] = ctx.retriever.get("BGB", "622")
    quote = (
        "Während einer vereinbarten Probezeit, längstens für die Dauer von sechs Monaten, "
        "kann das Arbeitsverhältnis mit einer Frist von zwei Wochen gekündigt werden."
    )
    args = ("§ 2", "questionable", ["BGB-622"], quote, "Nine months exceed six.", "probation")
    first = record_finding(ctx, *args)
    assert not first["accepted"] and "check_probation_period" in first["problems"][0]
    check_probation_period(ctx, 9)
    assert record_finding(ctx, *args)["accepted"]
    # a tenancy calculator is not available for an employment contract
    out = dispatch(ctx, "check_deposit_limit", {"deposit_eur": 1, "monthly_net_rent_eur": 1})
    assert "unknown tool" in out["error"] and "check_minimum_wage" in out["available"]


def test_triage_switches_the_analysis_to_the_employment_kit(retriever, corpus_env):
    """The analyzer starts as "mini"; triage detects employment, and its statutes, prompt and
    calculators are used for the clause."""
    mini = Retriever("mini", cfg=corpus_env)
    mini.index.build(mini.provisions)
    clause = RedactedClause(
        "§ 5", "Urlaub", "Der Arbeitnehmer hat Anspruch auf 18 Arbeitstage Erholungsurlaub."
    )
    quote = "Der Urlaub beträgt jährlich mindestens 24 Werktage."
    llm = ScriptedLLM(
        [
            [("search_law", {"query": "Mindesturlaub Werktage"})],
            [("minimum_holiday_entitlement", {"working_days_per_week": 5, "agreed_days": 18})],
            [
                (
                    "record_finding",
                    {
                        "clause_id": "§ 5",
                        "verdict": "likely_invalid",
                        "provision_ids": ["BUrlG-3"],
                        "quote": quote,
                        "reasoning": "18 days are below the minimum of 20 for a five-day week.",
                        "subject_match": "Both regulate the yearly holiday entitlement.",
                    },
                )
            ],
            "Holiday is below the statutory minimum.",
        ]
    )
    llm.triage = '{"contract_type": "employment", "descriptive": []}'
    agent = ClauseAnalyzer(
        retriever=mini,
        llm=llm,
        contract_type="mini",
        retriever_for=lambda t: retriever,
        case_law_for=lambda t: None,
    )
    (result,) = agent.analyze_contract([clause], skip_ids=())
    assert agent.triage["analyse_as"] == "employment" and agent.triage["supported"]
    assert result.worst_verdict == "likely_invalid" and result.findings[0].verified
    assert "employment (Arbeitsvertrag)" in llm.requests[0][0]["content"]
    assert "zuungunsten des Arbeitnehmers" in llm.requests[0][0]["content"]
    assert "minimum_holiday_entitlement" in agent.request_log[1].tools
    assert "check_deposit_limit" not in agent.request_log[1].tools


def test_sample_employment_contract_is_split_into_its_clauses():
    text = (FIXTURES / "sample_arbeitsvertrag.txt").read_text(encoding="utf-8")
    clauses = segment_contract(text)
    assert [c.id for c in clauses][1:] == [f"§ {n}" for n in range(1, 10)]
    assert clauses[2].heading == "Probezeit"


def test_clause_on_assignment_of_pay_must_have_read_the_section_on_it(retriever):
    """Found on real contracts: bans on assigning pay were rated "no basis" because the model
    never looked at § 308 BGB, although it is indexed. The rule makes it read the section;
    the verdict stays the model's."""
    from contract_checker.ingest.models import Provision

    p308 = Provision(
        id="BGB-308", law="BGB", law_title="BGB", section="308", label="§ 308", text="Nr. 9 …"
    )
    retriever.by_id["BGB-308"] = p308
    ctx = ToolContext(retriever, "§ 4", "Die Abtretung der Vergütung ist ausgeschlossen.")
    args = ("§ 4", "no_basis", [], "", "Nothing found.")
    search_law(ctx, "Vergütung")
    first = record_finding(ctx, *args)
    assert not first["accepted"] and "get_provision BGB 308" in first["problems"][0]
    ctx.remember(p308)  # as get_provision would
    assert record_finding(ctx, *args)["accepted"]
    # a clause on another subject is not held up, and a missing section never blocks
    other = ToolContext(retriever, "§ 1", "Der Arbeitnehmer wird als Fahrer eingestellt.")
    search_law(other, "Tätigkeit")
    assert record_finding(other, "§ 1", "no_basis", [], "", "Descriptive.")["accepted"]
