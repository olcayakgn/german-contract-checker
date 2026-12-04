"""Turn provisions into retrieval chunks.

One chunk per Absatz, each prefixed with the provision heading so that the
embedding carries the context ("§ 551 BGB – Begrenzung und Anlage von
Mietsicherheiten (Abs. 1)"). Very long Absätze (the Betriebskosten catalogue in
§ 2 BetrKV, for example) are split at numbered items, repeating the lead-in
sentence, so that one vector does not have to stand for twenty topics.

Retrieval results are later aggregated back to whole provisions; the LLM
always sees the full § text, the chunking only decides what is matched.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..ingest.models import Provision

MAX_CHUNK_CHARS = 1200
_ITEM_START = re.compile(r"^(\d+[a-z]?\.|[a-z]\)|[ivx]+\.)\s", re.IGNORECASE)


@dataclass(frozen=True)
class Chunk:
    id: str
    provision_id: str
    para_num: str  # '1', '2a', '' (unnumbered); for split items also 'part n'
    text: str  # what gets embedded
    body: str  # the matched passage without the heading prefix


def _heading(p: Provision, para_num: str) -> str:
    h = p.heading()
    return f"{h} (Abs. {para_num})" if para_num else h


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split a long Absatz at numbered items into groups of at most `max_chars`."""
    lines = text.splitlines()
    if len(text) <= max_chars or len(lines) < 3:
        return [text]
    lead = lines[0] if not _ITEM_START.match(lines[0]) else ""
    groups: list[list[str]] = []
    current: list[str] = []
    size = 0
    for ln in lines[1:] if lead else lines:
        starts_item = bool(_ITEM_START.match(ln))
        if current and starts_item and size + len(ln) > max_chars:
            groups.append(current)
            current, size = [], 0
        current.append(ln)
        size += len(ln) + 1
    if current:
        groups.append(current)
    if len(groups) == 1:
        return [text]
    return [("\n".join([lead, *g]) if lead else "\n".join(g)) for g in groups]


def provision_chunks(p: Provision, max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    paras = p.paragraphs or [type("P", (), {"num": "", "text": p.text})()]
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for i, para in enumerate(paras):
        parts = _split_long(para.text, max_chars)
        for j, body in enumerate(parts):
            suffix = f"#{para.num or i + 1}" + (f".{j + 1}" if len(parts) > 1 else "")
            if f"{p.id}{suffix}" in seen:  # a statute that numbers two Absätze alike
                suffix += f"~{i + 1}"
            seen.add(f"{p.id}{suffix}")
            chunks.append(
                Chunk(
                    id=f"{p.id}{suffix}",
                    provision_id=p.id,
                    para_num=para.num,
                    text=f"{_heading(p, para.num)}\n{body}",
                    body=body,
                )
            )
    return chunks
