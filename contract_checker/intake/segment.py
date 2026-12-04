"""Split contract text into clauses.

German contracts number their clauses in a handful of ways — "§ 7", "7.",
"7.1", "Artikel 7", "Ziffer 7", "VII." — and put sub-numbering "(1) … (2)" or
"a) … b)" inside a clause. A clause starts where a numbered heading starts a
line; everything before the first heading is the preamble (parties, object).
If no numbering is found at all, paragraphs are grouped into clause-sized
blocks so that the rest of the pipeline still works.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MAX_CLAUSE_CHARS = 2500
FALLBACK_TARGET_CHARS = 900

# Order matters: more specific patterns first. Each has a 'num' group.
_HEADING_PATTERNS = [
    re.compile(r"^(?P<num>§\s*\d{1,3}[a-z]?)\b\.?\s*(?P<title>.*)$"),
    re.compile(
        r"^(?P<num>(?:Artikel|Art\.|Ziffer|Ziff\.|Nr\.|Punkt)\s*\d{1,3}[a-z]?)\b\.?\s*(?P<title>.*)$",
        re.IGNORECASE,
    ),
    re.compile(r"^(?P<num>\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\.?\s+(?P<title>\S.*)$"),
    re.compile(r"^(?P<num>\d{1,2})\.\s+(?P<title>[A-ZÄÖÜ].*)$"),
    re.compile(r"^(?P<num>[IVX]{1,5})\.\s+(?P<title>[A-ZÄÖÜ].*)$"),
]
_SUBNUM = re.compile(r"^(\(\d+\)|\d+\)|[a-z]\)|[a-z]{2}\)|-|•)\s")
_PAGE_NOISE = re.compile(r"^(Seite\s+\d+(\s*(von|/)\s*\d+)?|-\s*\d+\s*-|\d{1,2})$", re.IGNORECASE)


@dataclass
class Clause:
    id: str  # '§ 7', '7.1', 'Präambel', '§ 7 (2/2)'
    index: int
    heading: str
    text: str
    chars: int = 0


def _match_heading(line: str) -> tuple[str, str] | None:
    line = line.strip()
    if len(line) > 120 or _SUBNUM.match(line):
        return None
    for pat in _HEADING_PATTERNS:
        m = pat.match(line)
        if m:
            num = re.sub(r"\s+", " ", m.group("num").strip())
            title = m.group("title").strip(" :-–—")
            # "1. Der Mieter zahlt …" is a sentence, not a heading: titles are short, no final period
            if pat is _HEADING_PATTERNS[3] and (len(title) > 60 or title.endswith(".")):
                return None
            # "31.03. des folgenden Kalenderjahres …" is a date at the start of a wrapped
            # line, not section 31.03: section numbers have no leading zeros
            if pat is _HEADING_PATTERNS[2] and re.search(r"(?:^|\.)0\d", num):
                return None
            return num, title
    return None


def looks_like_heading(line: str) -> bool:
    return _match_heading(line) is not None


def _split_long(clause: Clause, max_chars: int) -> list[Clause]:
    if clause.chars <= max_chars:
        return [clause]
    paras = [p for p in clause.text.split("\n") if p.strip()]
    parts: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for p in paras:
        if cur and size + len(p) > max_chars:
            parts.append(cur)
            cur, size = [], 0
        cur.append(p)
        size += len(p) + 1
    if cur:
        parts.append(cur)
    if len(parts) == 1:
        return [clause]
    out = []
    for i, part in enumerate(parts, start=1):
        text = "\n".join(part)
        out.append(
            Clause(
                id=f"{clause.id} ({i}/{len(parts)})",
                index=clause.index,
                heading=clause.heading,
                text=text,
                chars=len(text),
            )
        )
    return out


def segment_contract(text: str, max_chars: int = MAX_CLAUSE_CHARS) -> list[Clause]:
    lines = [ln.rstrip() for ln in text.replace("\r", "").split("\n")]
    clauses: list[Clause] = []
    cur_id, cur_heading, buf = "Präambel", "", []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            clauses.append(Clause(cur_id, len(clauses), cur_heading, body, len(body)))

    for ln in lines:
        stripped = ln.strip()
        if _PAGE_NOISE.match(stripped):
            continue
        hit = _match_heading(stripped)
        if hit:
            flush()
            cur_id, cur_heading, buf = hit[0], hit[1], []
            continue
        buf.append(stripped)
    flush()

    if all(c.id == "Präambel" for c in clauses):  # no numbering found → paragraph blocks
        clauses = _fallback_blocks(text)

    out: list[Clause] = []
    for c in clauses:
        out.extend(_split_long(c, max_chars))
    for i, c in enumerate(out):
        c.index = i
    return out


def _fallback_blocks(text: str, target: int = FALLBACK_TARGET_CHARS) -> list[Clause]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paras:
        return []
    blocks: list[str] = []
    cur, size = [], 0
    for p in paras:
        if cur and size + len(p) > target:
            blocks.append("\n".join(cur))
            cur, size = [], 0
        cur.append(p)
        size += len(p) + 1
    if cur:
        blocks.append("\n".join(cur))
    return [Clause(f"Abschnitt {i}", i - 1, "", b, len(b)) for i, b in enumerate(blocks, start=1)]
