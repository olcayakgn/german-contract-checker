"""Build and load the statute corpus (`data/laws/processed/*.jsonl` + manifest)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .download import fetch_law_xml
from .gii_parser import parse_gii_xml
from .models import Provision
from .sources import EXPECTED_PROVISIONS, LawSource, sources_for

MANIFEST_NAME = "manifest.json"  # written before there was a second contract type


def manifest_path(out_dir: Path, contract_type: str) -> Path:
    return out_dir / f"manifest_{contract_type}.json"


Fetcher = Callable[[LawSource], bytes]


@dataclass
class LawReport:
    abbrev: str
    title: str
    version_note: str
    kept: int
    skipped: list[str]
    out_file: Path


@dataclass
class BuildReport:
    contract_type: str
    laws: list[LawReport] = field(default_factory=list)
    missing_expected: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(lr.kept for lr in self.laws)

    @property
    def ok(self) -> bool:
        return not self.errors and not self.missing_expected

    def render(self) -> str:
        lines = [
            f"Corpus '{self.contract_type}': {self.total} provisions from {len(self.laws)} statutes"
        ]
        for lr in self.laws:
            lines.append(
                f"  {lr.abbrev:<12} {lr.kept:>4} §§   {lr.version_note or '(no version note)'}"
            )
            if lr.skipped:
                shown = ", ".join(lr.skipped[:6]) + (" …" if len(lr.skipped) > 6 else "")
                lines.append(f"  {'':<12}      skipped {len(lr.skipped)}: {shown}")
        for e in self.errors:
            lines.append(f"  ERROR  {e}")
        if self.missing_expected:
            lines.append(f"  MISSING expected provisions: {', '.join(self.missing_expected)}")
        lines.append("  sanity check passed" if self.ok else "  sanity check FAILED")
        return "\n".join(lines)


def jsonl_path(source: LawSource, out_dir: Path) -> Path:
    return out_dir / f"{source.slug}.jsonl"


def build_corpus(
    contract_type: str,
    raw_dir: Path,
    out_dir: Path,
    *,
    skip_download: bool = False,
    force: bool = False,
    fetcher: Fetcher | None = None,
) -> BuildReport:
    """Download (or read cached) XML for every statute of `contract_type`, parse, write JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report = BuildReport(contract_type)
    fetch = fetcher or (
        lambda src: fetch_law_xml(src, raw_dir, skip_download=skip_download, force=force)
    )
    seen_ids: set[str] = set()
    manifest: dict = {
        "contract_type": contract_type,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "laws": [],
    }

    for src in sources_for(contract_type):
        try:
            parsed = parse_gii_xml(fetch(src), src)
        except Exception as exc:  # noqa: BLE001 — keep going, report at the end
            report.errors.append(f"{src.abbrev}: {exc}")
            continue
        out_file = jsonl_path(src, out_dir)
        with out_file.open("w", encoding="utf-8") as fh:
            for p in parsed.provisions:
                fh.write(p.model_dump_json() + "\n")
                seen_ids.add(p.id)
        report.laws.append(
            LawReport(
                src.abbrev,
                parsed.title_long,
                parsed.version_note,
                len(parsed.provisions),
                parsed.skipped,
                out_file,
            )
        )
        manifest["laws"].append(
            {
                "abbrev": src.abbrev,
                "slug": src.slug,
                "title": parsed.title_long,
                "version_note": parsed.version_note,
                "provisions": len(parsed.provisions),
                "include": src.include,
                "file": out_file.name,
                "source_url": src.xml_url,
            }
        )

    report.missing_expected = [
        pid for pid in EXPECTED_PROVISIONS.get(contract_type, ()) if pid not in seen_ids
    ]
    manifest["total"] = report.total
    manifest["sanity_ok"] = report.ok
    manifest_path(out_dir, contract_type).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    return report


def load_manifest(out_dir: Path, contract_type: str) -> dict | None:
    for p in (manifest_path(out_dir, contract_type), out_dir / MANIFEST_NAME):
        if p.exists():
            return json.loads(p.read_text())
    return None


def load_corpus(out_dir: Path, contract_type: str | None = None) -> list[Provision]:
    """All provisions on disk, optionally limited to the statutes of one contract type."""
    files = (
        [jsonl_path(s, out_dir) for s in sources_for(contract_type)]
        if contract_type
        else sorted(out_dir.glob("*.jsonl"))
    )
    provisions: list[Provision] = []
    for f in files:
        if not f.exists():
            continue
        with f.open(encoding="utf-8") as fh:
            provisions.extend(Provision.model_validate_json(line) for line in fh if line.strip())
    return provisions
