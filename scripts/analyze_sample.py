"""End-to-end run on a contract from the command line (no UI):

    uv run python scripts/analyze_sample.py                       # data/samples/sample_mietvertrag.pdf
    uv run python scripts/analyze_sample.py path/to/contract.pdf  # any PDF / image
    uv run python scripts/analyze_sample.py --clauses "§ 5" "§ 9" # only some clauses
    uv run python scripts/analyze_sample.py --dry-run             # everything except the LLM calls

Pipeline: extract → segment → redact (local) → triage, parallel clause analysis and
whole-contract check via OpenRouter. Works for tenancy and employment contracts.
Writes a JSON report next to the input file (<name>.analysis.json) containing the
findings, the full tool trace and the exact requests that were sent.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from contract_checker.analysis.agent import ClauseAnalyzer
from contract_checker.analysis.schemas import VERDICT_LABELS
from contract_checker.config import settings
from contract_checker.intake.extract import extract_document
from contract_checker.intake.segment import segment_contract
from contract_checker.redact.engine import Redactor, leak_check
from contract_checker.safety.injection import sanitise_document

DEFAULT_INPUT = settings.samples_dir / "sample_mietvertrag.pdf"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("path", nargs="?", default=str(DEFAULT_INPUT))
    ap.add_argument(
        "--clauses", nargs="*", help="clause ids to analyse (default: all but Präambel)"
    )
    ap.add_argument("--dry-run", action="store_true", help="stop before calling the model")
    ap.add_argument("--language", default=settings.answer_language)
    args = ap.parse_args(argv)

    path = Path(args.path)
    if not path.exists():
        print(f"not found: {path} (run `make samples` first?)")
        return 1

    t0 = time.time()
    doc = extract_document(path.read_bytes(), path.name)
    scan = sanitise_document(doc.text)
    clauses = segment_contract(scan.text)
    print(f"{path.name}: {doc.summary()}, {len(clauses)} clauses")
    for h in doc.hidden:
        print(f"  security: hidden text on page {h.page} ({h.reason}) excluded: {h.text[:80]!r}")
    for f in scan.removed:
        print(f"  security: instruction-like line removed ({f.pattern}): {f.excerpt[:80]!r}")

    redactor = Redactor()
    redacted = redactor.redact_clauses(clauses)
    leaks = leak_check([c.text for c in redacted], redactor.book.leak_terms())
    print(f"redacted {len(redactor.book.mapping)} distinct values; leak check: {leaks or 'clean'}")
    if leaks:
        print("refusing to send text with possible leaks")
        return 2
    if args.dry_run:
        for c in redacted:
            print(f"\n--- {c.id} {c.heading}\n{c.text}")
        return 0

    todo = [
        c
        for c in redacted
        if (args.clauses and c.id in args.clauses) or (not args.clauses and c.id != "Präambel")
    ]
    agent = ClauseAnalyzer(language=args.language)
    print(f"\nanalysing {len(todo)} clauses with {agent.llm.model} …")
    keep = {c.id for c in todo}
    results = agent.analyze_contract(
        redacted, skip_ids=[c.id for c in redacted if c.id not in keep]
    )
    plan = agent.triage
    print(
        f"triage: {plan.get('contract_type')} contract, analysed as {plan.get('analyse_as')}; "
        f"descriptive: {plan.get('descriptive')}; {plan.get('note', '')}"
    )
    if not plan.get("supported"):
        print("contract type not supported; nothing was checked")
        return 3
    shown = [*results, *([agent.overall] if agent.overall else [])]
    for n, res in enumerate(shown, start=1):
        c = res
        tools = ", ".join(t.name for t in res.tool_trace)
        print(
            f"\n[{n}/{len(shown)}] {c.clause_id} {c.heading}  "
            f"({res.elapsed_s}s, {res.iterations} turns: {tools})"
        )
        if res.error:
            print(f"   ERROR {res.error}")
        for note in res.security_notes:
            print(f"   SECURITY {note}")
        for f in res.findings:
            ids = ", ".join(f.provision_ids) or "–"
            flag = "" if f.verified else " (unverified)"
            print(f"   {VERDICT_LABELS[f.verdict]}{flag} — {ids}")
            if f.quote:
                print(f"   „{f.quote}“")
            print(f"   {f.reasoning}")
        if res.rejected_findings:
            print(f"   rejected attempts: {len(res.rejected_findings)}")

    report = {
        "input": path.name,
        "model": agent.llm.model,
        "language": args.language,
        "elapsed_s": round(time.time() - t0, 1),
        "redaction": {"distinct_values": len(redactor.book.mapping), "leaks": leaks},
        "triage": plan,
        "results": [r.model_dump() for r in results],
        "overall": agent.overall.model_dump() if agent.overall else None,
        "budget": agent.budget.summary(),
        "cost_usd": round(agent.budget.cost, 4),
        "requests": [r.model_dump() for r in agent.request_log],
    }
    out = path.with_suffix(".analysis.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tokens = sum(r.prompt_tokens + r.completion_tokens for r in results)
    print(f"\n{len(results)} clauses, {tokens} tokens, {report['elapsed_s']}s → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
