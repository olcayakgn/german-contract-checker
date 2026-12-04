"""Parser for the XML export of gesetze-im-internet.de (DTD `gii-norm.dtd`).

Layout of such a file, reduced to what matters here:

    <dokumente doknr="BJNR001950896">
      <norm doknr="…">                      ← statute-level record (no <enbez>)
        <metadaten>
          <jurabk>BGB</jurabk> <kurzue>…</kurzue> <langue>…</langue>
          <standangabe><standtyp>Stand</standtyp><standkommentar>Zuletzt geändert …</standkommentar></standangabe>
        </metadaten> …
      </norm>
      <norm doknr="…">                      ← structural heading (no <enbez>)
        <metadaten><gliederungseinheit>
          <gliederungskennzahl>020050080010</gliederungskennzahl>
          <gliederungsbez>Untertitel 2</gliederungsbez>
          <gliederungstitel>Mietverhältnisse über Wohnraum</gliederungstitel>
        </gliederungseinheit></metadaten>
      </norm>
      <norm doknr="…">                      ← one §
        <metadaten>
          <enbez>§ 551</enbez> <titel>Begrenzung und Anlage von Mietsicherheiten</titel>
          <gliederungseinheit>…innermost heading…</gliederungseinheit>
        </metadaten>
        <textdaten>
          <text><Content><P>(1) …</P><P>(2) …</P></Content></text>
          <fussnoten><Content>…</Content></fussnoten>
        </textdaten>
      </norm>
    </dokumente>

`gliederungskennzahl` encodes the heading hierarchy in 3-digit groups, which is
how the Buch/Abschnitt/Titel path of a § is reconstructed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from lxml import etree

from .models import Paragraph, Provision
from .sources import LawSource, parse_section

# Elements whose content is not statutory text.
_DROP_TAGS = {"FnR", "IMG", "kommentar", "Revision"}
_SECTION_LABEL_RE = re.compile(r"^(?:§|Art\.?|Artikel)\s*\d+[a-z]{0,2}$", re.IGNORECASE)
_ANLAGE_RE = re.compile(r"^Anlage(?:\s+\d+[a-z]?)?", re.IGNORECASE)
_ABSATZ_RE = re.compile(r"^\((\d+[a-z]?)\)\s*")
_REPEALED_RE = re.compile(
    r"^[\s(\[]*(weggefallen|aufgehoben|gegenstandslos)[\s)\]]*\.?$", re.IGNORECASE
)


@dataclass
class ParsedLaw:
    jurabk: str
    title_short: str
    title_long: str
    version_note: str
    provisions: list[Provision] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # enbez of dropped norms, for reporting


# --------------------------------------------------------------------------- text rendering
def _render(el: etree._Element) -> str:
    """Flatten gii content markup to plain text, keeping list and paragraph breaks."""
    tag = etree.QName(el).localname
    if tag in _DROP_TAGS:
        return ""
    if tag == "BR":
        return "\n"
    parts: list[str] = [el.text or ""]
    for child in el:
        parts.append(_render(child))
        parts.append(child.tail or "")
    s = "".join(parts)
    if tag == "DT":  # list marker, e.g. "1." or "a)"
        return s.strip() + " "
    if tag in ("DD", "LA", "P", "Title", "Subtitle", "pre", "row", "tr"):
        return s.strip() + "\n"
    if tag in ("entry", "td", "th"):  # CALS table cells (gii) / HTML cells
        return s.strip() + " | "
    if tag in ("DL", "table"):
        return "\n" + s.strip() + "\n"
    return s


def _clean(text: str) -> str:
    lines = [re.sub(r"[ \t ]+", " ", ln).strip(" |") for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _content_blocks(textdaten: etree._Element | None, child: str) -> list[str]:
    """Top-level blocks (usually one per Absatz) of <textdaten>/<child>/<Content>."""
    if textdaten is None:
        return []
    node = textdaten.find(child)
    content = node.find("Content") if node is not None else None
    if content is None:
        return []
    blocks = [_clean(_render(p)) for p in content if etree.QName(p).localname == "P"]
    blocks = [b for b in blocks if b]
    if not blocks:  # content without <P> wrappers
        whole = _clean(_render(content))
        blocks = [whole] if whole else []
    return blocks


def _paragraphs(blocks: list[str]) -> list[Paragraph]:
    out: list[Paragraph] = []
    for b in blocks:
        m = _ABSATZ_RE.match(b)
        out.append(Paragraph(num=m.group(1) if m else "", text=b))
    return out


# --------------------------------------------------------------------------- metadata helpers
def _text(el: etree._Element | None, path: str) -> str:
    if el is None:
        return ""
    node = el.find(path)
    return _clean(_render(node)) if node is not None else ""


class _HeadingStack:
    """Tracks the Buch/Abschnitt/Titel… headings seen so far, in document order.

    Heading norms carry a `gliederungskennzahl` whose length (3 digits per level)
    gives the nesting depth: '020' → level 1, '020050' → level 2, and so on.
    The § norms that follow a heading belong to it until the next heading of the
    same or a higher level.
    """

    def __init__(self) -> None:
        self._stack: list[tuple[int, str]] = []

    def update(self, ge: etree._Element | None) -> None:
        if ge is None:
            return
        kz = _text(ge, "gliederungskennzahl")
        label = " ".join(
            x for x in (_text(ge, "gliederungsbez"), _text(ge, "gliederungstitel")) if x
        )
        if not kz or not label:
            return
        level = max(1, len(kz) // 3)
        self._stack = [(lv, lb) for lv, lb in self._stack if lv < level]
        self._stack.append((level, label))

    def path(self) -> list[str]:
        return [lb for _, lb in self._stack]


def _section_key(enbez: str) -> tuple[str, str] | None:
    """('551', '§ 551') for sections, ('Anlage-1', 'Anlage 1') for annexes, None otherwise."""
    enbez = enbez.strip()
    if _SECTION_LABEL_RE.match(enbez):
        parsed = parse_section(enbez)
        if parsed:
            number, suffix = parsed
            return f"{number}{suffix}", enbez
    m = _ANLAGE_RE.match(enbez)
    if m:
        short = m.group(0).strip()
        return re.sub(r"\s+", "-", short), short
    return None


def _source_url(slug: str, enbez: str, key: str) -> str:
    base = f"https://www.gesetze-im-internet.de/{slug}/"
    if enbez.startswith("§"):
        return f"{base}__{key}.html"
    if key.lower().startswith("anlage"):
        return f"{base}{key.lower().replace('-', '_')}.html"
    return base


# --------------------------------------------------------------------------- main entry
def parse_gii_xml(
    xml_bytes: bytes, source: LawSource, retrieved_at: str | None = None
) -> ParsedLaw:
    """Parse one gesetze-im-internet XML export into Provision records.

    Only norms that are real sections (or annexes, for statutes ingested whole)
    and inside `source.include` are returned. Repealed sections are skipped.
    """
    parser = etree.XMLParser(
        remove_comments=True, resolve_entities=False, load_dtd=False, no_network=True
    )
    root = etree.fromstring(xml_bytes, parser=parser)
    retrieved_at = retrieved_at or date.today().isoformat()

    norms = root.findall("norm")
    head_meta = norms[0].find("metadaten") if norms else None
    jurabk = _text(head_meta, "jurabk") or source.abbrev
    title_short = _text(head_meta, "kurzue")
    title_long = _text(head_meta, "langue") or source.title
    version_note = ""
    if head_meta is not None:
        for st in head_meta.findall("standangabe"):
            if _text(st, "standtyp").lower() == "stand":
                version_note = _text(st, "standkommentar")
    law = ParsedLaw(jurabk, title_short, title_long, version_note)
    headings = _HeadingStack()

    for norm in norms:
        meta = norm.find("metadaten")
        enbez = _text(meta, "enbez")
        if not enbez:
            # statute header or structural heading (Buch/Abschnitt/Titel …)
            headings.update(meta.find("gliederungseinheit") if meta is not None else None)
            continue
        keyed = _section_key(enbez)
        if keyed is None:
            law.skipped.append(enbez)
            continue
        key, label = keyed
        is_section = label.startswith(("§", "Art"))
        if source.include is not None and not is_section:
            law.skipped.append(enbez)
            continue
        if is_section and not source.in_scope(label):
            continue  # silently out of the configured § ranges

        textdaten = norm.find("textdaten")
        blocks = _content_blocks(textdaten, "text")
        text = "\n".join(blocks)
        if not text or _REPEALED_RE.match(text):
            law.skipped.append(enbez)
            continue

        law.provisions.append(
            Provision(
                id=f"{source.abbrev}-{key}",
                law=source.abbrev,
                law_title=title_long,
                section=key,
                label=label,
                title=_text(meta, "titel"),
                path=headings.path(),
                text=text,
                paragraphs=_paragraphs(blocks),
                footnotes="\n".join(_content_blocks(textdaten, "fussnoten")),
                source_url=_source_url(source.slug, enbez, key),
                doknr=norm.get("doknr", ""),
                version_note=version_note,
                retrieved_at=retrieved_at,
            )
        )
    return law
