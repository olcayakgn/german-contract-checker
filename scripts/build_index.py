"""Embed the processed statutes into the local ChromaDB index and run smoke queries.

    uv run python scripts/build_index.py              # build (or update) the tenancy index
    uv run python scripts/build_index.py --rebuild    # drop and re-embed everything
    uv run python scripts/build_index.py --query "Kaution in Höhe von vier Monatsmieten"
    uv run python scripts/build_index.py --embedder hashing   # offline smoke run, no model

The first run downloads the embedding model (BAAI/bge-m3, ~2.2 GB) from
Hugging Face into the local cache; later runs are offline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from contract_checker.config import settings
from contract_checker.rag.embeddings import make_embedder
from contract_checker.rag.retriever import Retriever

# Typical tenancy-contract phrasings; the ids are what a lawyer would expect on top.
SMOKE_QUERIES: list[tuple[str, tuple[str, ...]]] = [
    ("Der Mieter zahlt eine Kaution in Höhe von vier Monatsmieten.", ("BGB-551",)),
    (
        "Der Mieter hat die Schönheitsreparaturen alle drei Jahre auf eigene Kosten auszuführen.",
        ("BGB-535", "BGB-307", "BGB-538"),
    ),
    ("Die Kündigungsfrist für den Mieter beträgt sechs Monate.", ("BGB-573c",)),
    (
        "Der Vermieter kann die Miete jederzeit nach billigem Ermessen erhöhen.",
        ("BGB-557", "BGB-558"),
    ),
    ("Die Kosten der Hausverwaltung trägt der Mieter als Betriebskosten.", ("BetrKV-1", "BGB-556")),
    ("Die Heizkosten werden zu 100 % nach Wohnfläche umgelegt.", ("HeizkostenV-7",)),
    ("Der Mieter verzichtet auf sein Recht zur Minderung der Miete.", ("BGB-536", "BGB-536d")),
    (
        "Bei Auszug zahlt der Mieter eine Bearbeitungsgebühr an den Makler.",
        ("WoVermRG-2", "WoVermRG-3"),
    ),
    (
        "Die Miete liegt mehr als 20 % über der ortsüblichen Vergleichsmiete.",
        ("WiStrG-5", "BGB-556d"),
    ),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--contract-type", default=settings.contract_type)
    ap.add_argument(
        "--corpus",
        choices=("statute", "caselaw"),
        default="statute",
        help="statutes (default) or the court decisions from scripts/download_caselaw.py",
    )
    ap.add_argument("--rebuild", action="store_true", help="drop the collection and re-embed")
    ap.add_argument("--embedder", default=settings.embedding_model, help="model name or 'hashing'")
    ap.add_argument("--query", help="run a single query against the index and exit")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--no-smoke", action="store_true", help="skip the smoke queries")
    args = ap.parse_args(argv)

    settings.ensure_dirs()
    embedder = make_embedder(args.embedder)
    retriever = Retriever(args.contract_type, embedder=embedder, corpus=args.corpus)
    provisions = retriever.provisions
    if not provisions:
        print("Nothing to index — run `make laws` (statutes) or `make caselaw` first.")
        return 1
    if args.corpus == "caselaw":
        args.no_smoke = True  # the smoke queries expect statute sections
    index = retriever.index

    if args.query:
        for h in retriever.search(args.query, top_k=args.top_k):
            print(f"{h.score:.3f}  {h.provision.heading()}  [Abs. {h.matched_paragraph or '-'}]")
        return 0

    if index.exists() and not args.rebuild:
        stored = index.embedder_name()
        if stored and stored != embedder.name:
            print(f"Index was built with '{stored}', now using '{embedder.name}' — rebuilding.")
            args.rebuild = True

    t0 = time.time()
    print(f"Embedding {len(provisions)} provisions with {embedder.name} …")
    n_chunks = retriever.build_index(rebuild=args.rebuild)
    print(f"Indexed {n_chunks} chunks in {time.time() - t0:.1f}s -> {settings.chroma_dir}")

    if args.no_smoke:
        return 0

    print("\nSmoke queries (expected ids in brackets, ✓ = found in top-k):")
    report = {
        "embedder": embedder.name,
        "provisions": len(provisions),
        "focus_provisions": len(retriever.focus_ids),
        "chunks": n_chunks,
        "queries": [],
    }
    found_total = whole_total = 0
    for q, expected in SMOKE_QUERIES:
        hits = retriever.search(q, top_k=args.top_k)
        ids = [h.provision.id for h in hits]
        ok = any(e in ids for e in expected)
        found_total += int(ok)
        # the same query without scoping, to show what the focus is worth
        whole = [h.provision.id for h in retriever.search(q, top_k=args.top_k, whole_law=True)]
        whole_total += int(any(e in whole for e in expected))
        print(f"\n{'✓' if ok else '✗'} {q}")
        for h in hits:
            mark = "*" if h.provision.id in expected else " "
            print(f"   {mark} {h.score:.3f}  {h.provision.heading()}")
        report["queries"].append(
            {"query": q, "expected": expected, "top": ids, "ok": ok, "top_whole_law": whole}
        )
    report["hits_focus"], report["hits_whole_law"] = found_total, whole_total
    print(f"\n{found_total}/{len(SMOKE_QUERIES)} smoke queries hit an expected provision.")
    print(f"{whole_total}/{len(SMOKE_QUERIES)} without scoping (whole_law).")
    report_path = settings.chroma_dir / f"index_report_{args.contract_type}.json"  # statutes
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report written to {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
