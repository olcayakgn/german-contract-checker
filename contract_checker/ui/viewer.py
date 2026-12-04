"""Streamlit wrapper for the document viewer component (contract_checker/ui/doc_viewer).

The component is plain HTML + JS that speaks Streamlit's component protocol
directly (componentReady / render / setComponentValue), so there is no npm
build. It shows the redacted pages with one coloured region per clause; hover
shows a short explanation, a click returns the clause id to Python.
"""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit.components.v1 as components

from ..analysis.schemas import VERDICT_LABELS, ClauseAnalysis
from ..intake.layout import ClauseRegion, base_id

_DIR = Path(__file__).parent / "doc_viewer"
_component = components.declare_component("contract_doc_viewer", path=str(_DIR))

VERDICT_COLORS = {
    "likely_invalid": "#d64545",
    "questionable": "#e39a2d",
    "compliant": "#3f9d5a",
    "no_basis": "#8a8f98",
}
UNANALYSED_COLOR = "#5b8def"
TOOLTIP_CHARS = 240


def _short(text: str, n: int = TOOLTIP_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_regions(
    regions: list[ClauseRegion], results: list[ClauseAnalysis], headings: dict[str, str]
) -> list[dict]:
    by_clause = {base_id(r.clause_id): r for r in results}
    out = []
    for reg in regions:
        res = by_clause.get(reg.clause_id)
        heading = headings.get(reg.clause_id, "")
        if res is None:
            color, label = UNANALYSED_COLOR, f"{reg.clause_id} {heading} — not analysed yet"
            tooltip = "Run the analysis to see a verdict for this clause."
        else:
            worst = res.worst_verdict
            color = VERDICT_COLORS[worst]
            label = f"{reg.clause_id} {heading} — {VERDICT_LABELS[worst]}"
            main = next((f for f in res.findings if f.verdict == worst), None)
            parts = []
            if main is not None:
                if main.provision_ids:
                    parts.append("Cited: " + ", ".join(main.provision_ids) + ".")
                parts.append(_short(main.reasoning))
            tooltip = " ".join(parts) or "No finding recorded."
        out.append(
            {
                **reg.as_dict(),
                "color": color,
                "label": _escape(label.strip()),
                "tooltip": _escape(tooltip),
            }
        )
    return out


def legend(include_unanalysed: bool) -> list[dict]:
    items = [{"label": VERDICT_LABELS[v], "color": c} for v, c in VERDICT_COLORS.items()]
    if include_unanalysed:
        items.append({"label": "Not analysed yet", "color": UNANALYSED_COLOR})
    return items


def document_viewer(
    pages: list[bytes], regions: list[dict], legend_items: list[dict], key: str = "doc_viewer"
) -> dict | None:
    """Render the viewer; returns {'clause_id', 'ts'} after a click, else None."""
    return _component(
        pages=[base64.b64encode(p).decode("ascii") for p in pages],
        regions=regions,
        legend=legend_items,
        key=key,
        default=None,
    )
