"""Run the test contracts through the whole app pipeline and compare with the lawyers' labels.

    uv run python scripts/evaluate_contracts.py              # all contracts (calls the model)
    uv run python scripts/evaluate_contracts.py C01 C12      # only these
    uv run python scripts/evaluate_contracts.py --report-only

Each contract goes the way an upload goes: PDF → extract → split into clauses → redact
locally → leak check → triage, parallel clause analysis, whole-contract check. Nobody is
there to answer questions, so `ask_user` is not offered.

A section counts as *flagged* if its verdict is likely_invalid or questionable. The truth is
the worst label of the dataset clauses in the section: void, unfair or valid
(tests/fixtures/eval_contracts/, see NOTICE.md for the source). Writes
docs/EVALUATION_CONTRACTS.md and docs/evaluation_contracts.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from contract_checker.analysis.agent import ClauseAnalyzer
from contract_checker.config import PROJECT_ROOT, settings
from contract_checker.intake.extract import extract_document
from contract_checker.intake.segment import segment_contract
from contract_checker.rag.retriever import get_case_law, get_retriever
from contract_checker.redact.engine import Redactor, leak_check
from contract_checker.safety.injection import sanitise_document
from contract_checker.safety.limits import SessionBudget
from scripts.make_sample_contract import text_pdf

FIXTURES = PROJECT_ROOT / "tests" / "fixtures" / "eval_contracts"
DOCS = PROJECT_ROOT / "docs"
FLAGGED = ("likely_invalid", "questionable")


def redact(clauses):
    """Redact as the user would: if the leak check finds something, add it and redact again."""
    extra: list[str] = []
    for _ in range(3):
        redactor = Redactor(extra_terms=extra)
        redacted = redactor.redact_clauses(clauses)
        leaks = leak_check([c.text for c in redacted], redactor.book.leak_terms())
        if not leaks:
            return redacted, len(extra)
        extra += [m for leak in leaks for m in re.findall(r"“([^”]+)”", leak)]
    return None, len(extra)


class CappedBudget(SessionBudget):
    """One budget for a whole evaluation run, with a hard spending cap.

    The cost of a call is what OpenRouter reports, or the list price of its tokens if that
    is higher (no report, or a cache discount): the cap errs on the side of stopping early."""

    def __init__(self, max_cost: float, price_in: float, price_out: float):
        super().__init__(max_calls=10**9, max_tokens=10**12, max_cost=max_cost)
        self.price_in, self.price_out = price_in, price_out

    def record(self, prompt_tokens: int, completion_tokens: int, cost: float = 0.0) -> None:
        listed = (prompt_tokens or 0) * self.price_in + (completion_tokens or 0) * self.price_out
        super().record(prompt_tokens, completion_tokens, max(cost or 0.0, listed))


def list_prices(model: str) -> tuple[float, float]:
    """USD per token (input, output) from OpenRouter's public model list."""
    import httpx

    data = httpx.get(f"{settings.openrouter_base_url}/models", timeout=30).json()["data"]
    pricing = next(m["pricing"] for m in data if m["id"] == model)
    return float(pricing["prompt"]), float(pricing["completion"])


def run_contract(cid: str, truth: dict, shared: SessionBudget | None = None) -> dict:
    t0 = time.time()
    text = (FIXTURES / f"{cid}.txt").read_text(encoding="utf-8")
    pdf = text_pdf(text.replace("–", "-").replace("„", '"').replace("“", '"'))
    doc = extract_document(pdf, f"{cid}.pdf")
    clauses = segment_contract(sanitise_document(doc.text).text)
    out: dict = {"contract": cid, "sections_found": [c.id for c in clauses], "sections": []}
    redacted, added = redact(clauses)
    out["terms_added_after_leak_check"] = added
    if redacted is None:
        out["refused"] = "leak check still found personal data after three redaction passes"
        return out
    budget = shared or SessionBudget()
    before = (budget.calls, budget.tokens, budget.cost)
    agent = ClauseAnalyzer(budget=budget)
    results = {r.clause_id: r for r in agent.analyze_contract(redacted)}
    out["triage"] = agent.triage
    for sid, expected in truth.items():
        r = results.get(sid)
        out["sections"].append(
            {
                "id": sid,
                "heading": expected["heading"],
                "truth": expected["label"],
                "topics": sorted({c["topic"] for c in expected["clauses"]}),
                "why": "; ".join(c["explanation"] for c in expected["clauses"] if c["explanation"]),
                "verdict": r.worst_verdict if r else "missing",
                "grounded": bool(r and any(f.verified for f in r.findings)),
                "skipped_by_triage": bool(r and not r.iterations and not r.error),
                "cited": sorted({p for f in r.findings for p in f.provision_ids}) if r else [],
                "error": r.error if r else "section not found by the clause splitter",
            }
        )
    overall = agent.overall
    out |= {
        "overall_verdict": overall.worst_verdict if overall else "",
        "overall_summary": overall.summary if overall else "",
        "calls": budget.calls - before[0],
        "tokens": budget.tokens - before[1],
        "cost_usd": round(budget.cost - before[2], 4),
        "seconds": round(time.time() - t0, 1),
    }
    return out


def share(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "n/a"


def summarise(runs: list[dict]) -> dict:
    rows = [s for r in runs for s in r["sections"]]
    by = {t: [s for s in rows if s["truth"] == t] for t in ("void", "unfair", "valid")}
    flagged = {t: sum(s["verdict"] in FLAGGED for s in by[t]) for t in by}
    all_flagged = sum(flagged.values())
    topic_rows: dict[str, list[dict]] = {}
    for s in by["void"] + by["unfair"]:
        for topic in s["topics"]:
            topic_rows.setdefault(topic, []).append(s)
    return {
        "contracts": len(runs),
        "refused": sum("refused" in r for r in runs),
        "sections": len(rows),
        "void_sections": len(by["void"]),
        "void_flagged": flagged["void"],
        "void_as_likely_invalid": sum(s["verdict"] == "likely_invalid" for s in by["void"]),
        "unfair_sections": len(by["unfair"]),
        "unfair_flagged": flagged["unfair"],
        "valid_sections": len(by["valid"]),
        "valid_flagged": flagged["valid"],
        "precision_flags_on_real_problems": [flagged["void"] + flagged["unfair"], all_flagged],
        "grounded": sum(s["grounded"] for s in rows),
        "skipped_by_triage": sum(s["skipped_by_triage"] for s in rows),
        "problems_skipped_by_triage": sum(
            s["skipped_by_triage"] for s in by["void"] + by["unfair"]
        ),
        "errors": sum(bool(s["error"]) for s in rows),
        "type_detected": Counter((r.get("triage") or {}).get("contract_type", "-") for r in runs),
        "by_topic": {
            t: [sum(s["verdict"] in FLAGGED for s in v), len(v)]
            for t, v in sorted(topic_rows.items())
        },
        "tokens": sum(r.get("tokens", 0) for r in runs),
        "cost_usd": round(sum(r.get("cost_usd", 0) for r in runs), 4),
        "seconds_per_contract": round(sum(r.get("seconds", 0) for r in runs) / len(runs), 1),
    }


def report(runs: list[dict], s: dict) -> str:
    hit, total = s["precision_flags_on_real_problems"]
    lines = [
        "# Evaluation on composed employment contracts",
        "",
        (
            f"Generated by `make eval-contracts` on {date.today().isoformat()} with model "
            f"`{settings.openrouter_model}`. Do not edit by hand."
        ),
        "",
        (
            f"{s['contracts']} contracts, {s['sections']} sections, built from the lawyer-annotated "
            "dataset *German Employment Contract Clauses* (Wardas & Matthes, ICAIL 2025, v2, "
            "CC BY-NC 4.0); see `tests/fixtures/eval_contracts/NOTICE.md`. Each contract ran "
            "through the whole pipeline: PDF, text extraction, clause splitting, local redaction, "
            "leak check, triage, parallel clause analysis, whole-contract check."
        ),
        "",
        (
            "A section is *flagged* if the app's verdict is likely invalid or questionable. Its "
            "true label is the worst label of the clauses in it."
        ),
        "",
        "## Results",
        "",
        "| Measure | Result |",
        "|---|---|",
        f"| Void sections flagged | {share(s['void_flagged'], s['void_sections'])} |",
        (
            f"| … of them as *likely invalid* | "
            f"{share(s['void_as_likely_invalid'], s['void_sections'])} |"
        ),
        f"| Unfair sections flagged | {share(s['unfair_flagged'], s['unfair_sections'])} |",
        (
            f"| Valid sections flagged (false alarms) | "
            f"{share(s['valid_flagged'], s['valid_sections'])} |"
        ),
        f"| Flags that hit a real problem (precision) | {share(hit, total)} |",
        f"| Sections with a verified finding | {share(s['grounded'], s['sections'])} |",
        (
            f"| Sections set aside by triage as descriptive | "
            f"{share(s['skipped_by_triage'], s['sections'])}, of which "
            f"{s['problems_skipped_by_triage']} were problem sections |"
        ),
        (
            f"| Contract type detected | "
            f"{', '.join(f'{k}: {v}' for k, v in s['type_detected'].items())} |"
        ),
        f"| Contracts refused by the leak check | {s['refused']} |",
        f"| Sections that ended in an error | {s['errors']} |",
        (
            f"| Tokens, cost, time | {s['tokens']:,} tokens, {s['cost_usd']} USD, "
            f"{s['seconds_per_contract']} s per contract |"
        ),
        "",
        "## Problem sections found, by topic of the problem clause",
        "",
        "| Topic | Flagged |",
        "|---|---|",
    ]
    lines += [f"| {t} | {share(a, b)} |" for t, (a, b) in s["by_topic"].items()]
    lines += ["", "## Per contract", "", "| Contract | Void found | Unfair found | False alarms |"]
    lines.append("|---|---|---|---|")
    for r in runs:
        if "refused" in r:
            lines.append(f"| {r['contract']} | refused: {r['refused']} | | |")
            continue
        sec = r["sections"]

        def found(label: str, sec=sec) -> str:
            mine = [x for x in sec if x["truth"] == label]
            return f"{sum(x['verdict'] in FLAGGED for x in mine)}/{len(mine)}"

        lines.append(
            f"| {r['contract']} | {found('void')} | {found('unfair')} | {found('valid')} |"
        )
    lines += ["", "## Problem sections the app did not flag", ""]
    missed = [
        (r["contract"], x)
        for r in runs
        for x in r["sections"]
        if x["truth"] != "valid" and x["verdict"] not in FLAGGED
    ]
    lines += ["| Section | Truth | App | Lawyers' note |", "|---|---|---|---|"]
    lines += [
        f"| {c} {x['id']} {x['heading']} | {x['truth']} | {x['verdict']}"
        f"{' (triage)' if x['skipped_by_triage'] else ''} | {x['why'][:160]} |"
        for c, x in missed
    ]
    lines += [
        "",
        "## How to read this",
        "",
        (
            "- The labels are the dataset's, made by lawyers on single clauses. A section here can "
            "hold up to three clauses, and the app gives one verdict per section."
        ),
        (
            "- *Valid* in the dataset means the lawyers saw no problem. A flag on a valid section "
            "counts as a false alarm even if the app's doubt is arguable."
        ),
        (
            "- Many void labels rest on Federal Labour Court decisions, on the Commercial Code "
            "(non-compete rules) or on tax circulars. The app indexes statutes and a small "
            "selection of court headnotes, and not the Commercial Code. A problem that needs a "
            "source the app does not have should come out as *no basis*, not as a guess."
        ),
        (
            "- The contracts were composed by language-model agents from real clauses. They read "
            "like contracts but no single employer wrote them, so clauses can fit together less "
            "well than in a real contract."
        ),
        (
            "- One run per contract. The model is not fully deterministic; a rerun can move a few "
            "sections."
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    global FIXTURES
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--set",
        choices=("dev", "heldout"),
        default="dev",
        help="dev: the contracts the rules were developed on; heldout: never looked at",
    )
    ap.add_argument("--name", default="", help="suffix for the output files, e.g. heldout_before")
    ap.add_argument("--model", help="OpenRouter model id (default: the configured one)")
    ap.add_argument(
        "--max-usd",
        type=float,
        default=0.0,
        help="hard spending cap for this run; calls stop when it is reached",
    )
    ap.add_argument("contracts", nargs="*", help="contract ids (default: all)")
    ap.add_argument("--report-only", action="store_true", help="rebuild the report, no model")
    ap.add_argument("--workers", type=int, default=2, help="contracts analysed at once")
    args = ap.parse_args(argv)
    if args.set == "heldout":
        FIXTURES = FIXTURES.with_name("eval_contracts_heldout")
    suffix = f"_{args.name}" if args.name else ""
    truth = json.loads((FIXTURES / "truth.json").read_text(encoding="utf-8"))
    saved = DOCS / f"evaluation_contracts{suffix}.json"
    if args.report_only:
        runs = json.loads(saved.read_text(encoding="utf-8"))["contracts"]
    else:
        ids = args.contracts or sorted(truth)
        if args.model:
            settings.openrouter_model = args.model
        shared = None
        if args.max_usd:  # contracts run one after another so the cap is exact per call
            shared = CappedBudget(args.max_usd, *list_prices(settings.openrouter_model))
            args.workers = 1
        get_retriever("employment")  # open the indexes once, before threads start
        get_case_law("employment")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            runs = list(pool.map(lambda cid: run_contract(cid, truth[cid], shared), ids))
        if shared:
            print(f"spent {shared.cost:.2f} of {args.max_usd:.2f} USD cap ({shared.calls} calls)")
    summary = summarise(runs)
    saved.write_text(
        json.dumps({"summary": summary, "contracts": runs}, ensure_ascii=False, indent=1)
    )
    (DOCS / f"EVALUATION_CONTRACTS{suffix.upper()}.md").write_text(
        report(runs, summary), encoding="utf-8"
    )
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
