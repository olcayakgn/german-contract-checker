"""Evaluation: run the labelled clauses through the agent and write the report.

    uv run python scripts/evaluate.py            # retrieval + agent (calls the model, costs money)
    uv run python scripts/evaluate.py --no-llm   # retrieval only, free and offline

Input:  tests/fixtures/eval_clauses.json (clauses with the verdicts that count as correct)
Output: docs/EVALUATION.md and docs/evaluation.json

Three measures, all exact comparisons, no model grading another model:
- verdict accuracy: the clause's headline verdict is one of the accepted verdicts;
- grounding rate: the agent ended with a finding that passed `record_finding` (cited
  provision returned by a tool, word-for-word quote) instead of the unverified fallback;
- retrieval hit rate: an expected provision was among the top five of a plain search
  with the clause text, and among everything the agent's tools returned.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from contract_checker.analysis.agent import ClauseAnalyzer
from contract_checker.config import PROJECT_ROOT, settings
from contract_checker.rag.retriever import get_retriever
from contract_checker.redact.engine import RedactedClause
from contract_checker.safety.limits import SessionBudget

DATA = PROJECT_ROOT / "tests" / "fixtures" / "eval_clauses.json"
DOCS = PROJECT_ROOT / "docs"
SERIOUS = ("likely_invalid", "questionable")


def share(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "n/a"


def run(rows: list[dict], use_llm: bool) -> list[dict]:
    budget = SessionBudget(max_calls=1500, max_tokens=6_000_000)
    agent = ClauseAnalyzer(budget=budget) if use_llm else None

    def one(row: dict) -> dict:
        clause = RedactedClause(f"§ {row['id'][-2:]}", row["heading"], row["text"])
        top5 = [
            h.provision.id for h in get_retriever(row["contract_type"]).search(row["text"], top_k=5)
        ]
        out = {**row, "search_top5": top5}
        if agent:
            res = agent.analyze_clause(clause, contract_type=row["contract_type"])
            out |= {
                "predicted": res.worst_verdict,
                "grounded": any(f.verified for f in res.findings),
                "cited": sorted({p for f in res.findings for p in f.provision_ids}),
                "agent_retrieved": res.retrieved_ids,
                "tools": [t.name for t in res.tool_trace],
                "rejected_attempts": len(res.rejected_findings),
                "tokens": res.prompt_tokens + res.completion_tokens,
                "seconds": res.elapsed_s,
                "error": res.error,
            }
        return out

    # Open each index once before the threads start: the vector database client and the
    # analyzer's per-type kits are not safe to create from several threads at the same time.
    for contract_type in sorted({r["contract_type"] for r in rows}):
        get_retriever(contract_type)
        if agent:
            agent.supports(contract_type)
    with ThreadPoolExecutor(max_workers=settings.max_parallel_clauses) as pool:
        results = list(pool.map(one, rows))
    for r in results:
        r["cost_usd_total"] = round(budget.cost, 4)
    return results


def summarise(results: list[dict], use_llm: bool) -> dict:
    with_expected = [r for r in results if r["expected_provisions"]]
    summary: dict = {
        "clauses": len(results),
        "search_hit": sum(
            any(p in r["search_top5"] for p in r["expected_provisions"]) for r in with_expected
        ),
        "with_expected_provisions": len(with_expected),
    }
    if not use_llm:
        return summary
    should_flag = [r for r in results if set(r["expected"]) <= set(SERIOUS)]
    should_pass = [r for r in results if not set(r["expected"]) & set(SERIOUS)]
    summary |= {
        "verdict_correct": sum(r["predicted"] in r["expected"] for r in results),
        "grounded": sum(r["grounded"] for r in results),
        "agent_hit": sum(
            any(p in r["agent_retrieved"] for p in r["expected_provisions"]) for r in with_expected
        ),
        "problem_clauses": len(should_flag),
        "problems_missed": sum(r["predicted"] not in SERIOUS for r in should_flag),
        "fine_clauses": len(should_pass),
        "false_alarms": sum(r["predicted"] in SERIOUS for r in should_pass),
        "used_case_law": sum("search_case_law" in r["tools"] for r in results),
        "tokens": sum(r["tokens"] for r in results),
        "seconds_per_clause": round(sum(r["seconds"] for r in results) / len(results), 1),
        "cost_usd": results[0]["cost_usd_total"],
        "errors": sum(bool(r["error"]) for r in results),
    }
    return summary


def report(results: list[dict], summary: dict, use_llm: bool, model: str) -> str:
    n = summary["clauses"]
    lines = [
        "# Evaluation report",
        "",
        f"Generated by `make eval` on {date.today().isoformat()}"
        + (f" with model `{model}`, temperature {settings.llm_temperature}." if use_llm else ".")
        + " Do not edit by hand.",
        "",
        (
            f"{n} labelled clauses from `tests/fixtures/eval_clauses.json`: "
            f"{sum(r['contract_type'] == 'tenancy' for r in results)} tenancy, "
            f"{sum(r['contract_type'] == 'employment' for r in results)} employment."
        ),
        "",
        "## Results",
        "",
        "| Measure | Result |",
        "|---|---|",
    ]
    hit = share(summary["search_hit"], summary["with_expected_provisions"])
    if use_llm:
        lines += [
            (
                f"| Verdict accuracy (headline verdict is an accepted one) | "
                f"{share(summary['verdict_correct'], n)} |"
            ),
            f"| Grounding rate (ended with a verified finding) | {share(summary['grounded'], n)} |",
            (
                f"| Problem clauses missed (expected a problem, got none) | "
                f"{share(summary['problems_missed'], summary['problem_clauses'])} |"
            ),
            (
                f"| False alarms (expected fine, got a problem) | "
                f"{share(summary['false_alarms'], summary['fine_clauses'])} |"
            ),
            (
                f"| Retrieval hit rate, agent (expected provision returned by a tool) | "
                f"{share(summary['agent_hit'], summary['with_expected_provisions'])} |"
            ),
        ]
    lines.append(f"| Retrieval hit rate, plain search (expected provision in top 5) | {hit} |")
    if use_llm:
        lines += [
            (
                f"| Clauses for which court decisions were searched | "
                f"{share(summary['used_case_law'], n)} |"
            ),
            (
                f"| Tokens, cost, time | {summary['tokens']:,} tokens, {summary['cost_usd']} USD, "
                f"{summary['seconds_per_clause']} s per clause |"
            ),
            f"| Clauses that ended in an error | {summary['errors']} |",
        ]
    lines += ["", "## Per clause", ""]
    if use_llm:
        lines += ["| Clause | Accepted | Got | Correct | Cited |", "|---|---|---|---|---|"]
        for r in results:
            ok = "yes" if r["predicted"] in r["expected"] else "**no**"
            lines.append(
                f"| {r['id']} {r['heading']} | {', '.join(r['expected'])} | {r['predicted']}"
                f"{'' if r['grounded'] else ' (unverified)'} | {ok} | {', '.join(r['cited'])} |"
            )
    else:
        lines += ["| Clause | Expected provisions | Search top 5 |", "|---|---|---|"]
        for r in results:
            lines.append(
                f"| {r['id']} {r['heading']} | {', '.join(r['expected_provisions'])} | "
                f"{', '.join(r['search_top5'])} |"
            )
    phase6 = json.loads((DOCS / "retrieval_phase6.json").read_text())
    before, after = phase6["before_selected_sections"], phase6["after_whole_statutes"]
    lines += [
        "",
        "## Retrieval before and after indexing whole statutes (phase 6)",
        "",
        (
            f"Nine tenancy smoke queries, top 5: {before['hits']}/{before['of']} with "
            f"{before['provisions']} selected sections, {after['hits_default_focus_search']}/"
            f"{after['of']} with {after['provisions']} provisions and the search focus. Details and "
            "a caveat on the comparison are in `docs/retrieval_phase6.json` and `docs/DECISIONS.md`."
        ),
        "",
        "## How to read this",
        "",
        (
            "- The labels were written by the project owner's assistant from the statute text, not "
            "by a lawyer. Each clause was chosen so that a statute answers it plainly; the label "
            "lists every verdict that counts as correct."
        ),
        (
            "- A perfect or near-perfect score here says the set is easy, not that the tool is "
            "right on real contracts. Real clauses are longer, mix several subjects, and often "
            "turn on case law that is not indexed."
        ),
        (
            "- The set is small and partly resembles the sample contracts the prompts were "
            "developed on, so the numbers are an upper bound, not a forecast for real contracts."
        ),
        (
            "- The model is not fully deterministic even at temperature 0; a rerun can move one or "
            "two clauses."
        ),
        (
            "- Grounding rate measures that a finding passed the code checks (provision returned "
            "by a tool, word-for-word quote). It does not measure that the reasoning is right."
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-llm", action="store_true", help="retrieval only, no model calls")
    ap.add_argument(
        "--report-only",
        action="store_true",
        help="rebuild docs/EVALUATION.md from the saved docs/evaluation.json, no model calls",
    )
    args = ap.parse_args(argv)
    rows = json.loads(DATA.read_text(encoding="utf-8"))
    t0 = time.time()
    name = "evaluation" if not args.no_llm else "evaluation_retrieval"
    if args.report_only:
        results = json.loads((DOCS / f"{name}.json").read_text(encoding="utf-8"))["results"]
    else:
        results = run(rows, use_llm=not args.no_llm)
    summary = summarise(results, use_llm=not args.no_llm)
    Path(DOCS / f"{name}.json").write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=1)
    )
    Path(DOCS / f"{name.upper()}.md").write_text(
        report(results, summary, not args.no_llm, settings.openrouter_model)
    )
    print(json.dumps(summary, indent=1))
    print(f"report written to docs/{name.upper()}.md in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
