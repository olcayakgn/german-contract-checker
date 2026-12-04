"""Where each clause sits on the page.

Walks the document's lines in reading order (PDF text layer, or OCR lines for
scans), switches the current clause whenever a line is a clause heading — using
the same heading rules as the segmenter — and accumulates one bounding box per
clause and page. Coordinates are fractions of the page size, so they can be
drawn over any rendering of the page regardless of DPI.
"""

from __future__ import annotations

from dataclasses import dataclass

import pymupdf

from .extract import ExtractedDocument
from .segment import _match_heading


@dataclass
class ClauseRegion:
    clause_id: str  # base id, e.g. "§ 5" (split parts "§ 5 (1/2)" map to the base id)
    page: int  # 0-based
    x0: float
    y0: float
    x1: float
    y1: float

    def as_dict(self) -> dict:
        return {
            "clause_id": self.clause_id,
            "page": self.page,
            "x0": self.x0,
            "y0": self.y0,
            "x1": self.x1,
            "y1": self.y1,
        }


def base_id(clause_id: str) -> str:
    return clause_id.split(" (")[0]


@dataclass
class _Line:
    page: int
    text: str
    bbox: tuple[float, float, float, float]  # fractions


def _pdf_lines(pdf_bytes: bytes) -> list[_Line]:
    out: list[_Line] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for pno, page in enumerate(doc):
            w, h = page.rect.width or 1, page.rect.height or 1
            for block in page.get_text("dict").get("blocks", []):
                for line in block.get("lines", []):
                    text = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
                    if not text:
                        continue
                    x0, y0, x1, y1 = line["bbox"]
                    out.append(_Line(pno, text, (x0 / w, y0 / h, x1 / w, y1 / h)))
    return _reading_order(out)


def _reading_order(lines: list[_Line]) -> list[_Line]:
    """Sort lines by page, then top to bottom, then left to right.

    PyMuPDF reports lines in content-stream order, and the placeholder labels drawn
    into redaction boxes are appended at the end of the page's stream — after the
    last heading on the page. Taken in that order, the party block of the preamble
    would be assigned to the last clause of page 1."""
    return sorted(lines, key=lambda ln: (ln.page, round(ln.bbox[1], 3), ln.bbox[0]))


def _ocr_lines(extracted: ExtractedDocument) -> list[_Line]:
    out: list[_Line] = []
    for pno, page in enumerate(extracted.pages):
        if not page.words or not page.size:
            continue
        w, h = page.size
        groups: dict[tuple[int, int, int], list] = {}
        for word in page.words:
            groups.setdefault(word.line, []).append(word)
        for key in sorted(groups):
            ws = groups[key]
            text = " ".join(x.text for x in ws).strip()
            if not text:
                continue
            x0 = min(x.left for x in ws) / w
            y0 = min(x.top for x in ws) / h
            x1 = max(x.left + x.width for x in ws) / w
            y1 = max(x.top + x.height for x in ws) / h
            out.append(_Line(pno, text, (x0, y0, x1, y1)))
    return out


def _assign(lines: list[_Line], clause_ids: list[str]) -> list[ClauseRegion]:
    known = [base_id(c) for c in clause_ids]
    known_set = set(known)
    current = "Präambel" if "Präambel" in known_set else (known[0] if known else "Präambel")
    boxes: dict[tuple[str, int], list[float]] = {}
    for ln in lines:
        hit = _match_heading(ln.text)
        if hit and hit[0] in known_set:
            current = hit[0]
        key = (current, ln.page)
        x0, y0, x1, y1 = ln.bbox
        if key in boxes:
            b = boxes[key]
            b[0], b[1], b[2], b[3] = min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1)
        else:
            boxes[key] = [x0, y0, x1, y1]
    pad = 0.004
    return [
        ClauseRegion(
            cid,
            page,
            max(0.0, b[0] - pad),
            max(0.0, b[1] - pad),
            min(1.0, b[2] + pad),
            min(1.0, b[3] + pad),
        )
        for (cid, page), b in boxes.items()
        if cid in known_set
    ]


def clause_regions(
    extracted: ExtractedDocument, clause_ids: list[str], pdf_bytes: bytes | None = None
) -> list[ClauseRegion]:
    """Regions for the given clause ids.

    `pdf_bytes` is used for text-layer PDFs (ideally the redacted PDF, whose pages
    are what the viewer shows; headings are not redacted, so either works). Scans
    and images use the OCR word boxes kept on the extracted pages.
    """
    text_layer = bool(pdf_bytes) and all(p.method == "text" for p in extracted.pages)
    lines = _pdf_lines(pdf_bytes) if text_layer else _ocr_lines(extracted)
    return _assign(lines, clause_ids)
