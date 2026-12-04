"""Download court decisions from rechtsprechung-im-internet.de and keep those in scope.

    uv run python scripts/download_caselaw.py                      # tenancy and employment
    uv run python scripts/download_caselaw.py --contract-type tenancy --years 20

Decisions are cached as zips in data/caselaw/raw; a second run only parses.
The portal starts in 2010, so asking for more years returns what exists.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from contract_checker.config import settings
from contract_checker.ingest.caselaw import SCOPES, build_caselaw


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--contract-type", choices=sorted(SCOPES), action="append")
    ap.add_argument("--years", type=int, default=20, help="how many years back (default 20)")
    ap.add_argument(
        "--toc",
        help="a saved copy of rii-toc.xml: re-select from the cached decisions without network",
    )
    args = ap.parse_args(argv)
    since = date.today().year - args.years
    for contract_type in args.contract_type or sorted(SCOPES):
        m = build_caselaw(
            contract_type,
            settings.caselaw_raw_dir,
            settings.caselaw_processed_dir,
            since,
            toc=Path(args.toc).read_bytes() if args.toc else None,
        )
        print(
            f"{contract_type}: {m['listed']} decisions listed since {since}, {m['fetched']} "
            f"fetched, {m['kept']} kept (in scope, with headnotes), years {m['years']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
