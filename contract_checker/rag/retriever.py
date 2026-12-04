"""Provision-level hybrid retrieval over the local index.

Dense (bge-m3 / ChromaDB) and lexical (BM25) rankings over the same chunks are
fused with reciprocal-rank fusion, then aggregated to whole provisions.

The retriever is the only way the analysis layer obtains statute text. The
three operations map 1:1 onto the tools the LLM gets later:

    search(query)         -> search_law
    get(law, section)     -> get_provision
    laws()                -> list_indexed_laws
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from ..config import Settings
from ..config import settings as default_settings
from ..ingest.caselaw import load_caselaw
from ..ingest.corpus import load_corpus, load_manifest
from ..ingest.models import Provision
from ..ingest.sources import parse_section, sources_for
from .chunking import Chunk, provision_chunks
from .embeddings import Embedder, make_embedder
from .lexical import BM25Index, expand_query, rrf_fuse, synonyms_for
from .store import LawIndex, collection_name


@dataclass
class Hit:
    provision: Provision
    score: float  # fused rank score (higher is better; only meaningful relative to other hits)
    matched_paragraph: str  # Absatz number of the best-matching chunk ('' if unnumbered)
    matched_text: str  # the chunk body that matched
    dense_score: float = 0.0  # cosine similarity of the best dense chunk, 0 if lexical-only
    sources: tuple[str, ...] = ()  # which rankers found it: ('dense', 'lexical')

    def as_dict(self, max_chars: int | None = None) -> dict:
        text = self.provision.text
        if max_chars and len(text) > max_chars:
            text = text[:max_chars].rstrip() + " …"
        return {
            "id": self.provision.id,
            "citation": self.provision.citation,
            "title": self.provision.title,
            "path": self.provision.path,
            "score": round(self.score, 4),
            "dense_score": round(self.dense_score, 3),
            "matched_paragraph": self.matched_paragraph,
            "text": text,
        }


class IndexNotBuilt(RuntimeError):
    pass


class Retriever:
    def __init__(
        self,
        contract_type: str,
        cfg: Settings = default_settings,
        embedder: Embedder | None = None,
        corpus: str = "statute",
    ):
        """`corpus` is "statute" or "caselaw": court decisions are a second, separate index
        with the same search, so the agent decides which source it asks."""
        self.contract_type = contract_type
        self.corpus = corpus
        self.cfg = cfg
        self.embedder = embedder or make_embedder(cfg.embedding_model)
        name = collection_name(cfg.chroma_collection, contract_type)
        self.index = LawIndex(
            cfg.chroma_dir, name if corpus == "statute" else f"{name}_{corpus}", self.embedder
        )
        if corpus == "caselaw":
            self.provisions = load_caselaw(cfg.caselaw_processed_dir, contract_type)
            self.manifest: dict = {}
        else:
            self.provisions = load_corpus(cfg.laws_processed_dir, contract_type)
            self.manifest = load_manifest(cfg.laws_processed_dir, contract_type) or {}
        self.by_id: dict[str, Provision] = {p.id: p for p in self.provisions}
        # Lexical side is rebuilt in memory from the corpus on every start (milliseconds).
        self.chunks: dict[str, Chunk] = {
            c.id: c for p in self.provisions for c in provision_chunks(p)
        }
        # Scoping: whole statutes are indexed, but the default search only covers each
        # statute's focus (for the BGB: tenancy law and the general rules a clause check
        # needs). The focus has its own BM25 index, so word statistics from family or
        # inheritance law cannot shift its ranking.
        if corpus == "caselaw":  # the decisions are already selected by scope
            self.focus_ids = set(self.by_id)
        else:
            focus = {s.abbrev: s for s in sources_for(contract_type)}
            self.focus_ids = {p.id for p in self.provisions if focus[p.law].in_focus(p.section)}
        self.lexical_all = self._bm25(self.chunks.values())
        self.lexical = self._bm25(
            c for c in self.chunks.values() if c.provision_id in self.focus_ids
        )

    def _bm25(self, chunks) -> BM25Index:
        chunks = list(chunks)
        return BM25Index(
            ids=[c.id for c in chunks],
            texts=[c.text for c in chunks],
            laws=[self.by_id[c.provision_id].law for c in chunks],
        )

    def build_index(self, rebuild: bool = False) -> int:
        return self.index.build(self.provisions, rebuild=rebuild, focus_ids=self.focus_ids)

    # ------------------------------------------------------------------ search
    def search(
        self,
        query: str,
        top_k: int | None = None,
        law: str | None = None,
        whole_law: bool = False,
    ) -> list[Hit]:
        """Hybrid search; returns whole provisions ranked by their best-matching Absatz.

        By default only the focus of each statute is searched; `whole_law` searches all."""
        if not self.index.exists():
            raise IndexNotBuilt("Vector index is empty — run `make index` first.")
        k = top_k or self.cfg.top_k
        law = self._normalize_law(law) if law else None
        expanded = expand_query(query, synonyms_for(self.contract_type))
        pool = k * 4

        dense = self.index.query(expanded, top_k=pool, law=law, focus_only=not whole_law)
        bm25 = self.lexical_all if whole_law else self.lexical
        lexical = bm25.query(expanded, top_k=pool, law=law)
        dense_by_id = {h.chunk_id: h for h in dense}
        lexical_ids = {h.chunk_id for h in lexical}
        fused = rrf_fuse([[h.chunk_id for h in dense], [h.chunk_id for h in lexical]])

        best: dict[str, Hit] = {}
        for cid, score in sorted(fused.items(), key=lambda kv: kv[1], reverse=True):
            chunk = self.chunks.get(cid)
            if chunk is None or chunk.provision_id in best:
                continue  # first chunk per provision is its best-ranked one
            p = self.by_id[chunk.provision_id]
            d = dense_by_id.get(cid)
            srcs = tuple(
                n for n, ok in (("dense", d is not None), ("lexical", cid in lexical_ids)) if ok
            )
            best[p.id] = Hit(p, score, chunk.para_num, chunk.body, d.score if d else 0.0, srcs)
            if len(best) >= k:
                break
        return list(best.values())

    # ------------------------------------------------------------------ exact lookup
    def get(self, law: str, section: str) -> Provision | None:
        """Exact lookup, tolerant of '§ 551', '551', 'bgb', 'BGB'."""
        law_n = self._normalize_law(law)
        parsed = parse_section(section)
        key = f"{parsed[0]}{parsed[1]}" if parsed else re.sub(r"\s+", "-", section.strip())
        return self.by_id.get(f"{law_n}-{key}")

    def _normalize_law(self, law: str) -> str:
        wanted = re.sub(r"[^a-z0-9]", "", law.lower())
        for p in self.provisions:
            if re.sub(r"[^a-z0-9]", "", p.law.lower()) == wanted:
                return p.law
        return law  # unknown; lookups will simply miss

    # ------------------------------------------------------------------ corpus description
    def laws(self) -> list[dict]:
        out = []
        focus = {s.abbrev: s.focus for s in sources_for(self.contract_type)}
        for entry in self.manifest.get("laws", []):
            if entry["abbrev"] not in focus:
                continue  # the manifest lists every statute on disk, also other contract types
            inc = focus[entry["abbrev"]]
            out.append(
                {
                    "abbrev": entry["abbrev"],
                    "title": entry["title"],
                    "provisions": entry["provisions"],
                    "sections": "all"
                    if inc is None
                    else "all; search_law covers "
                    + ", ".join(f"§§ {lo}–{hi}" for lo, hi in inc)
                    + " unless whole_law is set",
                    "version_note": entry.get("version_note", ""),
                    "source_url": entry.get("source_url", ""),
                }
            )
        return out

    def status(self) -> dict:
        return {
            "contract_type": self.contract_type,
            "provisions": len(self.provisions),
            "chunks": self.index.count(),
            "embedder": self.index.embedder_name() or self.embedder.name,
            "built": self.manifest.get("built_at", ""),
        }


@lru_cache(maxsize=4)
def get_retriever(contract_type: str) -> Retriever:
    """Process-wide cached retriever (model + index are expensive to open)."""
    return Retriever(contract_type)


@lru_cache(maxsize=4)
def get_case_law(contract_type: str) -> Retriever | None:
    """The court-decision index of a contract type, or None if none was downloaded/built."""
    if not load_caselaw(default_settings.caselaw_processed_dir, contract_type):
        return None  # checked first: opening a retriever loads the embedding model
    retriever = Retriever(contract_type, corpus="caselaw")
    return retriever if retriever.index.exists() else None
