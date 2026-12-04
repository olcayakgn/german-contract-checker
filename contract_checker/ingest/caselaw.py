"""Court decisions from rechtsprechung-im-internet.de, the federal case-law portal.

The portal (Federal Ministry of Justice / Federal Office of Justice) publishes decisions
of the federal courts from 2010 onward, anonymised, "zur freien Nutzung und
Weiterverwendung". A table of contents (`rii-toc.xml`) lists every decision with court,
date, file number and a link to a zip holding one XML file.

Scope, on purpose narrow:
- tenancy: Federal Court of Justice, 8th civil senate, appeals on points of law (VIII ZR),
  that apply the tenancy sections of the BGB;
- employment: Federal Labour Court appeals (AZR) that apply individual employment law: the
  control of standard terms and the employment sections of the BGB, or one of the indexed
  employment statutes.
Only decisions with headnotes are kept, and only the headnotes are stored (see
`docs/DECISIONS.md`, phase 8). A decision becomes a `Provision` with `corpus="caselaw"`, so
retrieval, the tools and the quote check treat it like a statute section.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import httpx
from lxml import etree

from .download import USER_AGENT
from .models import Paragraph, Provision

TOC_URL = "https://www.rechtsprechung-im-internet.de/rii-toc.xml"
DOC_URL = (
    "https://www.rechtsprechung-im-internet.de/jportal/?quelle=jlink&docid={doknr}"
    "&psml=bsjrsprod.psml&max=true"
)
COURT_NAMES = {"BGH": "Bundesgerichtshof", "BAG": "Bundesarbeitsgericht"}
_BGB_SECTION = re.compile(r"§\s*(\d+)[a-z]?\b[^,;]*?\bBGB")


@dataclass(frozen=True)
class CaseLawScope:
    court: str  # prefix of <gericht> in the table of contents
    docket: str  # register mark inside the file number, e.g. "ZR"
    sections: tuple[tuple[int, int], ...]  # BGB § ranges a decision must apply, or …
    laws: tuple[str, ...] = ()  # … one of these statutes


SCOPES: dict[str, CaseLawScope] = {
    "tenancy": CaseLawScope("BGH 8. Zivilsenat", "ZR", ((535, 580),)),
    # First only decisions on standard terms (§§ 305–310) were kept: 123. Contracts from a
    # lawyer-annotated dataset showed that most objections rest on other rulings (secondary
    # employment, illness, confidentiality), so every decision that applies individual
    # employment law is kept. Collective law alone (TVG, BetrVG) stays out.
    "employment": CaseLawScope(
        "BAG",
        "AZR",
        ((305, 310), (611, 630)),
        laws=(
            "KSchG",
            "TzBfG",
            "ArbZG",
            "BUrlG",
            "MiLoG",
            "NachwG",
            "EntgFG",
            "AGG",
            "GewO",
            "HGB",
        ),
    ),
}


@dataclass(frozen=True)
class TocEntry:
    court: str
    decided: str  # YYYYMMDD
    file_number: str
    link: str

    @property
    def doknr(self) -> str:
        return self.link.rsplit("/", 1)[-1].removeprefix("jb-").removesuffix(".zip")


def parse_toc(xml_bytes: bytes) -> list[TocEntry]:
    root = etree.fromstring(
        xml_bytes, parser=etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
    )
    return [
        TocEntry(
            item.findtext("gericht") or "",
            item.findtext("entsch-datum") or "",
            item.findtext("aktenzeichen") or "",
            item.findtext("link") or "",
        )
        for item in root.findall("item")
    ]


def select(entries: list[TocEntry], contract_type: str, since_year: int) -> list[TocEntry]:
    """The decisions worth downloading for a contract type (court, register mark, year)."""
    scope = SCOPES[contract_type]
    return [
        e
        for e in entries
        if e.court.startswith(scope.court)
        and scope.docket in e.file_number.split()
        and e.decided[:4].isdigit()
        and int(e.decided[:4]) >= since_year
    ]


def _paragraphs(node) -> list[str]:
    """Text of every non-empty <p> below `node`, whitespace collapsed."""
    if node is None:
        return []
    out = [" ".join("".join(p.itertext()).split()) for p in node.iter("p")]
    return [t for t in out if t]


def decision_id(court: str, file_number: str) -> str:
    return f"{court}-" + re.sub(r"[^A-Za-z0-9]+", "-", file_number).strip("-")


def parse_decision(xml_bytes: bytes, contract_type: str) -> Provision | None:
    """One decision as a Provision, or None if it is out of scope or has no headnote."""
    root = etree.fromstring(
        xml_bytes, parser=etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True)
    )
    norms = " ".join((root.findtext("norm") or "").split())
    numbers = [int(n) for n in _BGB_SECTION.findall(norms)]
    scope = SCOPES[contract_type]
    in_sections = any(lo <= n <= hi for n in numbers for lo, hi in scope.sections)
    if not in_sections and not any(re.search(rf"\b{law}\b", norms) for law in scope.laws):
        return None
    headnotes = _paragraphs(root.find("leitsatz"))
    if not headnotes:
        return None
    court = root.findtext("gertyp") or ""
    file_number = root.findtext("aktenzeichen") or ""
    decided = datetime.strptime(root.findtext("entsch-datum") or "", "%Y%m%d").date()
    kind = root.findtext("doktyp") or "Entscheidung"
    doknr = root.findtext("doknr") or ""
    return Provision(
        id=decision_id(court, file_number),
        law=court,
        law_title=COURT_NAMES.get(court, court),
        section=file_number,
        label=f"{court}, {kind} vom {decided:%d.%m.%Y} – {file_number}",
        title=" ".join(_paragraphs(root.find("titelzeile"))),
        path=[root.findtext("spruchkoerper") or ""],
        text="\n".join(headnotes),
        paragraphs=[Paragraph(num=str(n), text=t) for n, t in enumerate(headnotes, start=1)],
        source="rechtsprechung-im-internet.de",
        source_url=DOC_URL.format(doknr=doknr),
        doknr=doknr,
        retrieved_at=date.today().isoformat(),
        corpus="caselaw",
        decided=decided.isoformat(),
        norms=norms,
    )


def _fetch(entry: TocEntry, raw_dir: Path, client: httpx.Client) -> bytes | None:
    """XML of one decision, from the cache or the portal. None if it cannot be had."""
    cached = raw_dir / f"{entry.doknr}.zip"
    if not cached.exists():
        try:
            resp = client.get(entry.link.replace("http://", "https://"))
            resp.raise_for_status()
        except httpx.HTTPError:
            return None
        cached.write_bytes(resp.content)
    try:
        with zipfile.ZipFile(io.BytesIO(cached.read_bytes())) as zf:
            return zf.read(zf.namelist()[0])
    except (zipfile.BadZipFile, IndexError):
        cached.unlink(missing_ok=True)
        return None


def jsonl_path(out_dir: Path, contract_type: str) -> Path:
    return out_dir / f"{contract_type}.jsonl"


def build_caselaw(
    contract_type: str,
    raw_dir: Path,
    out_dir: Path,
    since_year: int,
    toc: bytes | None = None,
    fetch: Callable[[TocEntry], bytes | None] | None = None,
    workers: int = 4,
) -> dict:
    """Download (or read cached) decisions in scope, keep those with headnotes, write JSONL.

    Returns the manifest: what was listed, fetched and kept."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(headers=headers, follow_redirects=True, timeout=60.0) as client:
        toc = toc or client.get(TOC_URL).raise_for_status().content
        listed = select(parse_toc(toc), contract_type, since_year)
        fetch = fetch or (lambda entry: _fetch(entry, raw_dir, client))
        with ThreadPoolExecutor(max_workers=workers) as pool:  # a few at a time: be polite
            xmls = list(pool.map(fetch, listed))
    kept: dict[str, Provision] = {}
    unreadable = 0
    for xml in xmls:
        try:
            decision = parse_decision(xml, contract_type) if xml else None
        except (etree.XMLSyntaxError, ValueError):  # a broken file must not stop the build
            unreadable += 1
            continue
        if decision is None:
            continue
        if decision.id in kept:  # the same file number decided twice (e.g. after remand)
            decision.id += "-" + decision.decided
        kept[decision.id] = decision
    with jsonl_path(out_dir, contract_type).open("w", encoding="utf-8") as fh:
        for decision in kept.values():
            fh.write(decision.model_dump_json() + "\n")
    years = sorted(d.decided[:4] for d in kept.values())
    manifest = {
        "contract_type": contract_type,
        "source": TOC_URL,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "since_year": since_year,
        "listed": len(listed),
        "fetched": sum(x is not None for x in xmls),
        "unreadable": unreadable,
        "kept": len(kept),
        "years": [years[0], years[-1]] if years else [],
    }
    (out_dir / f"manifest_{contract_type}.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_caselaw(out_dir: Path, contract_type: str) -> list[Provision]:
    path = jsonl_path(out_dir, contract_type)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [Provision.model_validate_json(line) for line in fh if line.strip()]
