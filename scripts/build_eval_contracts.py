"""Build the test contracts in tests/fixtures/eval_contracts/ from the plans.

    uv run python scripts/build_eval_contracts.py                         # development set
    uv run python scripts/build_eval_contracts.py eval_contracts_heldout  # held-out test set

A plan (plans.json) names fictional parties and, per section, the numbers of clauses from
the dataset "German Employment Contract Clauses" (Wardas & Matthes, ICAIL 2025, version
v2_2025-01, CC BY-NC 4.0). The clause texts and their labels (valid, unfair, void) come
from that dataset unchanged; lawyers assigned the labels. The plans were composed by
language-model agents that saw the labels and chose clauses by number only.

Writes one <id>.txt per contract and truth.json (the labels per section).
"""

from __future__ import annotations

import json
import sys

import httpx

from contract_checker.config import PROJECT_ROOT, settings

URL = (
    "https://raw.githubusercontent.com/sebischair/Employment-Contract-Clauses-German/main/"
    "v2_2025-01/data/clauses.json"
)
# "eval_contracts" is the development set, "eval_contracts_heldout" the held-out test set
OUT = PROJECT_ROOT / "tests" / "fixtures" / (sys.argv[1] if len(sys.argv) > 1 else "eval_contracts")
SEVERITY = {"valid": 0, "unfair": 1, "void": 2}


def dataset() -> list[dict]:
    cached = settings.data_dir / "eval" / "clauses.json"
    if not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(httpx.get(URL, follow_redirects=True, timeout=60).content)
    return json.loads(cached.read_text(encoding="utf-8"))


def body(text: str) -> str:
    """Clause text as one block. A line that starts like a heading would be read as a new
    section by the splitter, so such lines are joined to the line before."""
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    out: list[str] = []
    for line in lines:
        if out and line.startswith(("§", "Art")):
            out[-1] += " " + line
        else:
            out.append(line)
    return "\n".join(out)


def contract_text(plan: dict, clauses: list[dict]) -> str:
    er, ee = plan["employer"], plan["employee"]
    parts = [
        "Arbeitsvertrag",
        "zwischen",
        (
            f"der {er['name']}, {er['address']}, vertreten durch {er['represented_by']}\n"
            '– nachfolgend "Arbeitgeber" –'
        ),
        "und",
        (
            f"{ee['name']}, geboren am {ee['born']}, wohnhaft {ee['address']}\n"
            '– nachfolgend "Arbeitnehmer" –'
        ),
    ]
    for n, section in enumerate(plan["sections"], start=1):
        texts = [body(clauses[i]["content"]) for i in section["clauses"]]
        if len(texts) > 1:
            texts = [f"({k}) {t}" for k, t in enumerate(texts, start=1)]
        parts.append(f"§ {n} {section['heading']}\n" + "\n".join(texts))
    parts.append(f"{plan['city']}, den {plan['date']}")
    parts.append(
        f"{er['represented_by']} (Arbeitgeber)                    {ee['name']} (Arbeitnehmer)"
    )
    return "\n\n".join(parts) + "\n"


def main() -> int:
    clauses = dataset()
    plans = json.loads((OUT / "plans.json").read_text(encoding="utf-8"))
    truth = {}
    for plan in plans:
        (OUT / f"{plan['contract_id']}.txt").write_text(contract_text(plan, clauses), "utf-8")
        sections = {}
        for n, section in enumerate(plan["sections"], start=1):
            used = [clauses[i] for i in section["clauses"]]
            labels = [c["true_label"] for c in used]
            sections[f"§ {n}"] = {
                "heading": section["heading"],
                "label": max(labels, key=SEVERITY.get),  # the worst clause decides
                "clauses": [
                    {
                        "dataset_index": i,
                        "label": c["true_label"],
                        "topic": c["topic"],
                        "explanation": c.get("true_explanation", ""),
                    }
                    for i, c in zip(section["clauses"], used, strict=True)
                ],
            }
        truth[plan["contract_id"]] = sections
        counts = {k: sum(s["label"] == k for s in sections.values()) for k in SEVERITY}
        print(plan["contract_id"], len(sections), "sections", counts)
    (OUT / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
