"""Court decisions: download scope, parsing, the search tool, and the stricter verdict rule."""

from pathlib import Path

import pytest
from test_analysis import QUOTE_551, SUBJ

from contract_checker.analysis.tools import (
    ToolContext,
    dispatch,
    record_finding,
    search_case_law,
    search_law,
)
from contract_checker.ingest.caselaw import (
    build_caselaw,
    load_caselaw,
    parse_decision,
    parse_toc,
    select,
)
from contract_checker.ingest.models import Provision
from contract_checker.rag.retriever import Retriever

HEADNOTE = (
    "Die formularvertragliche Überwälzung der Verpflichtung zur Vornahme laufender "
    "Schönheitsreparaturen einer dem Mieter unrenoviert überlassenen Wohnung hält der "
    "Inhaltskontrolle nicht stand."
)


def decision_xml(
    file_number="VIII ZR 185/14", norm="§ 535 Abs 1 S 2 BGB, § 307 BGB", note=HEADNOTE
):
    headnote = f"<dl><dd><p>{note}</p></dd></dl>" if note else ""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<dokument><doknr>JURE150005555</doknr><gertyp>BGH</gertyp>
<spruchkoerper>8. Zivilsenat</spruchkoerper><entsch-datum>20150318</entsch-datum>
<aktenzeichen>{file_number}</aktenzeichen><doktyp>Urteil</doktyp><norm>{norm}</norm>
<titelzeile><dl><dd><p>Schönheitsreparaturklausel bei unrenovierter Wohnung</p></dd></dl></titelzeile>
<leitsatz>{headnote}</leitsatz>
<gruende><dl><dd><p>Lange Begründung, die nicht gespeichert wird.</p></dd></dl></gruende>
</dokument>""".encode()


TOC = b"""<?xml version='1.0' encoding='UTF-8'?><items>
<item><gericht>BGH 8. Zivilsenat</gericht><entsch-datum>20150318</entsch-datum>
 <aktenzeichen>VIII ZR 185/14</aktenzeichen><link>http://x/jb-JURE150005555.zip</link></item>
<item><gericht>BGH 8. Zivilsenat</gericht><entsch-datum>20090101</entsch-datum>
 <aktenzeichen>VIII ZR 1/08</aktenzeichen><link>http://x/jb-OLD.zip</link></item>
<item><gericht>BGH 8. Zivilsenat</gericht><entsch-datum>20160101</entsch-datum>
 <aktenzeichen>VIII ZB 9/15</aktenzeichen><link>http://x/jb-ZB.zip</link></item>
<item><gericht>BGH 9. Zivilsenat</gericht><entsch-datum>20160101</entsch-datum>
 <aktenzeichen>IX ZR 3/15</aktenzeichen><link>http://x/jb-IX.zip</link></item>
</items>"""


def test_scope_selects_court_register_mark_and_years():
    entries = parse_toc(TOC)
    chosen = select(entries, "tenancy", since_year=2010)
    assert [e.file_number for e in chosen] == ["VIII ZR 185/14"]
    assert chosen[0].doknr == "JURE150005555"


def test_decision_becomes_a_citable_record_with_date_and_file_number():
    d = parse_decision(decision_xml(), "tenancy")
    assert d.id == "BGH-VIII-ZR-185-14" and d.corpus == "caselaw"
    assert d.citation == "BGH, Urteil vom 18.03.2015 – VIII ZR 185/14"
    assert d.decided == "2015-03-18" and d.text == HEADNOTE  # the headnote only
    assert "Lange Begründung" not in d.model_dump_json()
    # out of scope (sales law), or no headnote: not kept
    assert parse_decision(decision_xml(norm="§ 433 BGB"), "tenancy") is None
    assert parse_decision(decision_xml(note=""), "tenancy") is None


def test_build_keeps_in_scope_decisions_and_survives_a_broken_file(tmp_path):
    files = {"JURE150005555": decision_xml(), "ZB": b"not xml"}
    toc = TOC.replace(b"VIII ZB 9/15", b"VIII ZR 9/15")  # a second one in scope: broken
    manifest = build_caselaw(
        "tenancy",
        tmp_path / "raw",
        tmp_path / "out",
        2010,
        toc=toc,
        fetch=lambda e: files.get(e.doknr),
    )
    assert (manifest["listed"], manifest["unreadable"], manifest["kept"]) == (2, 1, 1)
    assert [d.id for d in load_caselaw(tmp_path / "out", "tenancy")] == ["BGH-VIII-ZR-185-14"]


@pytest.fixture
def ctx(corpus_env):
    """Statutes (mini BGB) plus one court decision, each in its own index."""
    statutes = Retriever("mini", cfg=corpus_env)
    statutes.build_index()
    corpus_env.caselaw_processed_dir.mkdir(parents=True)
    decision = parse_decision(decision_xml(), "tenancy")
    (corpus_env.caselaw_processed_dir / "mini.jsonl").write_text(decision.model_dump_json() + "\n")
    decisions = Retriever("mini", cfg=corpus_env, corpus="caselaw")
    decisions.build_index()
    clause = "Der Mieter führt die Schönheitsreparaturen alle drei Jahre aus."
    return ToolContext(statutes, "§ 8", clause, case_law=decisions)


def test_decision_alone_supports_questionable_but_not_likely_invalid(ctx):
    found = search_case_law(ctx, "Schönheitsreparaturen unrenoviert Formularklausel")
    assert found["results"][0]["id"] == "BGH-VIII-ZR-185-14"
    assert found["results"][0]["decided"] == "2015-03-18"
    assert "BGH-VIII-ZR-185-14" in ctx.retrieved  # citable, like a statute a tool returned

    args = (["BGH-VIII-ZR-185-14"], HEADNOTE, "The BGH held such a clause invalid.", "repairs")
    refused = record_finding(ctx, "§ 8", "likely_invalid", *args)
    assert not refused["accepted"] and "rests only on court decisions" in refused["problems"][0]
    assert record_finding(ctx, "§ 8", "questionable", *args)["accepted"]

    # the quote check is the same as for statutes: a paraphrase is refused
    paraphrase = "Der BGH hält Schönheitsreparaturklauseln bei unrenovierten Wohnungen für nichtig."
    bad = record_finding(
        ctx, "§ 8", "questionable", ["BGH-VIII-ZR-185-14"], paraphrase, "x", "repairs"
    )
    assert not bad["accepted"]


def test_decision_next_to_a_governing_statute_may_support_likely_invalid(ctx):
    ctx.clause_text = "Die Mietsicherheit ist unverzinslich."  # no figure: no calculator needed
    search_law(ctx, "Kaution Mietsicherheit Höhe")
    search_case_law(ctx, "Schönheitsreparaturen")
    out = record_finding(
        ctx,
        "§ 8",
        "likely_invalid",
        ["BGB-551", "BGH-VIII-ZR-185-14"],
        QUOTE_551,
        "Statute and decision.",
        SUBJ,
    )
    assert out["accepted"], out


def test_finding_without_standard_terms_is_not_forced_to_search_decisions(ctx):
    """Forcing the search for every finding was tried and withdrawn: it doubled the cost and
    produced more wrong decision-only findings than right ones."""
    ctx.clause_text = "Der Mieter darf keine Tiere halten."
    search_law(ctx, "Tierhaltung")
    assert record_finding(ctx, "§ 8", "no_basis", [], "", "No statute on pets.")["accepted"]


def test_employment_scope_keeps_decisions_on_employment_statutes_not_collective_law():
    def labour(norm):
        xml = decision_xml(file_number="5 AZR 1/20", norm=norm).replace(b"BGH", b"BAG")
        return parse_decision(xml, "employment")

    assert labour("§ 5 EntgFG").id == "BAG-5-AZR-1-20"  # illness: now in scope
    assert labour("§ 611a BGB") is not None and labour("§ 307 BGB") is not None
    assert labour("§ 1 TVG, § 77 BetrVG") is None  # collective law only


def test_case_law_tools_exist_only_where_decisions_are_indexed(ctx):
    ctx.case_law = None
    out = dispatch(ctx, "search_case_law", {"query": "Schönheitsreparaturen"})
    assert "unknown tool" in out["error"] and "search_case_law" not in out["available"]


def test_finding_on_standard_terms_must_have_searched_the_decisions_first(ctx):
    ctx.clause_text = "Der Mieter trägt alle Kleinreparaturen."
    rows = (Path(__file__).parent / "fixtures" / "mini_employment.jsonl").read_text().splitlines()
    p307 = next(p for p in map(Provision.model_validate_json, rows) if p.id == "BGB-307")
    ctx.remember(p307)  # as if search_law had returned it
    quote = p307.text.splitlines()[0]
    args = ("§ 8", "questionable", ["BGB-307"], quote, "Unreasonable disadvantage.", "repairs")
    first = record_finding(ctx, *args)
    assert not first["accepted"] and "call search_case_law" in first["problems"][0]
    assert record_finding(ctx, *args)["accepted"]  # asked once, never blocks for good
