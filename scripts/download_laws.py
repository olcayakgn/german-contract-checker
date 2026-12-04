"""Download the statutes of a contract type from gesetze-im-internet.de and
parse them into data/laws/processed/<slug>.jsonl (one record per §).

    uv run python scripts/download_laws.py                 # tenancy corpus
    uv run python scripts/download_laws.py --skip-download # parse zips already in data/laws/raw
    uv run python scripts/download_laws.py --force         # re-download everything
    uv run python scripts/download_laws.py --list          # show what would be fetched
"""

from __future__ import annotations

import argparse
import sys

from contract_checker.config import settings
from contract_checker.ingest.corpus import build_corpus
from contract_checker.ingest.sources import sources_for


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--contract-type", default=settings.contract_type)
    ap.add_argument("--skip-download", action="store_true", help="only parse cached zips")
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    ap.add_argument("--list", action="store_true", help="list sources and exit")
    args = ap.parse_args(argv)

    settings.ensure_dirs()
    srcs = sources_for(args.contract_type)
    if args.list:
        print(f"Corpus '{args.contract_type}': {len(srcs)} statutes")
        for s in srcs:
            scope = (
                "all §§"
                if s.focus is None
                else "all §§, search focus " + ", ".join(f"§§ {lo}–{hi}" for lo, hi in s.focus)
            )
            print(f"  {s.abbrev:<12} {s.title:<48} {scope}\n  {'':<12} {s.xml_url}")
        return 0

    print(f"Fetching {len(srcs)} statutes into {settings.laws_raw_dir} …")
    report = build_corpus(
        args.contract_type,
        settings.laws_raw_dir,
        settings.laws_processed_dir,
        skip_download=args.skip_download,
        force=args.force,
    )
    print(report.render())
    print(f"\nProcessed files: {settings.laws_processed_dir}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
