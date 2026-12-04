"""Persistent local vector index (ChromaDB) over provision chunks.

Embeddings are always computed by our own `Embedder` and passed in explicitly,
so Chroma never downloads or runs an embedding model of its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb

from ..ingest.models import Provision
from .chunking import Chunk, provision_chunks
from .embeddings import Embedder


def collection_name(base: str, contract_type: str) -> str:
    return f"{base}_{contract_type}"


@dataclass(frozen=True)
class ChunkHit:
    chunk_id: str
    provision_id: str
    para_num: str
    score: float  # cosine similarity in [-1, 1]; higher is better
    body: str


class LawIndex:
    def __init__(self, chroma_dir: Path, name: str, embedder: Embedder):
        self._client = chromadb.PersistentClient(path=str(chroma_dir))
        self._name = name
        self._embedder = embedder
        self._col = None

    # ------------------------------------------------------------------ lifecycle
    def _collection(self, create: bool = False):
        if self._col is None:
            if create:
                self._col = self._client.get_or_create_collection(
                    self._name,
                    metadata={"hnsw:space": "cosine", "embedder": self._embedder.name},
                    embedding_function=None,
                )
            else:
                self._col = self._client.get_collection(self._name, embedding_function=None)
        return self._col

    def exists(self) -> bool:
        return any(c.name == self._name for c in self._client.list_collections())

    def count(self) -> int:
        return self._collection().count() if self.exists() else 0

    def embedder_name(self) -> str | None:
        if not self.exists():
            return None
        return (self._collection().metadata or {}).get("embedder")

    def drop(self) -> None:
        if self.exists():
            self._client.delete_collection(self._name)
        self._col = None

    # ------------------------------------------------------------------ build
    def build(
        self,
        provisions: list[Provision],
        rebuild: bool = False,
        batch_size: int = 64,
        focus_ids: set[str] | None = None,
    ) -> int:
        """Embed and upsert all chunks of `provisions`. Returns the number of chunks.

        `focus_ids`: provisions the default search covers (None: all of them)."""
        if rebuild:
            self.drop()
        col = self._collection(create=True)
        chunks: list[Chunk] = [c for p in provisions for c in provision_chunks(p)]
        by_id = {p.id: p for p in provisions}
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            col.upsert(
                ids=[c.id for c in batch],
                embeddings=self._embedder.encode_documents([c.text for c in batch]),
                documents=[c.body for c in batch],
                metadatas=[
                    {
                        "provision_id": c.provision_id,
                        "law": by_id[c.provision_id].law,
                        "section": by_id[c.provision_id].section,
                        "label": by_id[c.provision_id].label,
                        "title": by_id[c.provision_id].title,
                        "para_num": c.para_num,
                        "focus": focus_ids is None or c.provision_id in focus_ids,
                    }
                    for c in batch
                ],
            )
        return len(chunks)

    # ------------------------------------------------------------------ query
    def query(
        self, text: str, top_k: int = 10, law: str | None = None, focus_only: bool = False
    ) -> list[ChunkHit]:
        col = self._collection()
        n = min(max(top_k, 1), max(col.count(), 1))
        conditions = ([{"law": law}] if law else []) + ([{"focus": True}] if focus_only else [])
        where = {"$and": conditions} if len(conditions) == 2 else (conditions or [None])[0]
        res = col.query(
            query_embeddings=self._embedder.encode_queries([text]),
            n_results=n,
            where=where,
            include=["distances", "metadatas", "documents"],
        )
        hits: list[ChunkHit] = []
        for cid, dist, meta, doc in zip(
            res["ids"][0],
            res["distances"][0],
            res["metadatas"][0],
            res["documents"][0],
            strict=True,
        ):
            hits.append(
                ChunkHit(
                    chunk_id=cid,
                    provision_id=meta["provision_id"],
                    para_num=meta.get("para_num", ""),
                    score=1.0 - float(dist),
                    body=doc or "",
                )
            )
        return hits
