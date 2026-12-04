"""The analysis as a PDF report the user can keep or hand to a lawyer.

Built on this machine with PyMuPDF from the results already on screen: no model call and
nothing sent anywhere. Clause texts are the redacted ones, so the report can be passed on
without exposing names, addresses or account numbers.
"""

from __future__ import annotations

import io
from datetime import date
from html import escape

import pymupdf

from ..analysis.schemas import VERDICT_LABELS, ClauseAnalysis
from ..redact.engine import RedactedClause

COLOURS = {
    "likely_invalid": "#a3392b",
    "questionable": "#8a5a00",
    "compliant": "#1f7a4d",
    "no_basis": "#5d6963",
}
CSS = """
body { font-family: sans-serif; font-size: 10pt; line-height: 1.4; color: #1b2420; }
h1 { font-size: 19pt; margin: 0 0 2pt 0; }
h2 { font-size: 13pt; margin: 16pt 0 4pt 0; }
h3 { font-size: 11pt; margin: 12pt 0 2pt 0; }
p { margin: 3pt 0; }
.meta, .note { color: #5d6963; font-size: 9pt; }
.clause { background-color: #f0f2f0; padding: 5pt; font-size: 9pt; }
.quote { margin-left: 10pt; color: #37423d; font-style: italic; }
td, th { padding: 3pt 8pt 3pt 0; text-align: left; font-size: 10pt; }
"""


def _text(value: str) -> str:
    """Escaped text with line breaks kept."""
    return escape(value or "").replace("\n", "<br/>")


def _verdict(verdict: str) -> str:
    return f'<b style="color:{COLOURS[verdict]}">{escape(VERDICT_LABELS[verdict])}</b>'


def _section(r: ClauseAnalysis, clause_text: str, citations: dict[str, str]) -> str:
    parts = [
        f"<h3>{_text(f'{r.clause_id} {r.heading}'.strip())} — {_verdict(r.worst_verdict)}</h3>"
    ]
    if clause_text:
        parts.append(f'<p class="clause">{_text(clause_text)}</p>')
    if r.error:
        parts.append('<p class="note">This clause could not be checked.</p>')
    for f in r.findings:
        line = _verdict(f.verdict)
        if not f.verified:
            line += " · no verified legal basis found"
        if f.review == "rejected":
            line += " · marked as wrong by you" + (
                f": {_text(f.review_comment)}" if f.review_comment else ""
            )
        parts.append(f"<p>{line}</p>")
        if f.provision_ids:
            cited = ", ".join(citations.get(p, p) for p in f.provision_ids)
            parts.append(f"<p>Based on: {_text(cited)}</p>")
        if f.quote:
            parts.append(f'<p class="quote">{_text(f.quote)}</p>')
        if f.reasoning:
            parts.append(f"<p>{_text(f.reasoning)}</p>")
    return "".join(parts)


def report_html(
    results: list[ClauseAnalysis],
    clauses: list[RedactedClause],
    citations: dict[str, str],
    overall: ClauseAnalysis | None = None,
    source_name: str = "",
    contract_type: str = "",
) -> str:
    """`citations` maps source ids to readable citations ("BGB-551" → "§ 551 BGB")."""
    texts = {c.id: c.text for c in clauses}
    counts = {v: sum(r.worst_verdict == v for r in results) for v in VERDICT_LABELS}
    rows = "".join(f"<tr><td>{_verdict(v)}</td><td>{n}</td></tr>" for v, n in counts.items())
    head = (
        "<h1>Contract check report</h1>"
        f'<p class="meta">{_text(source_name) or "Contract"} · {_text(contract_type)} contract · '
        f"{date.today():%d.%m.%Y} · {len(results)} clauses checked</p>"
        '<p class="note">This report was produced by software that compares contract clauses '
        "with the text of German statutes and selected court decisions. It is not legal "
        "advice and has not been reviewed by a lawyer. Names and other personal data are "
        "replaced by placeholders such as [PERSON_1].</p>"
        f"<h2>Summary</h2><table>{rows}</table>"
    )
    whole = ""
    if overall:
        whole = (
            "<h2>Whole contract</h2>"
            f"<p>{_text(overall.summary)}</p>"
            + _section(overall, "", citations).split("</h3>", 1)[1]
        )
    body = "".join(_section(r, texts.get(r.clause_id, ""), citations) for r in results)
    return f"{head}{whole}<h2>Clause by clause</h2>{body}"


def build_report_pdf(*args, **kwargs) -> bytes:
    """The report as PDF bytes (A4). Takes the arguments of `report_html`."""
    story = pymupdf.Story(html=report_html(*args, **kwargs), user_css=CSS)
    page, margin = pymupdf.paper_rect("a4"), 54
    buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    more = True
    while more:
        device = writer.begin_page(page)
        more, _ = story.place(page + (margin, margin, -margin, -margin))
        story.draw(device)
        writer.end_page()
    writer.close()
    return buffer.getvalue()
