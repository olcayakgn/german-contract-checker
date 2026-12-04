"""Local text embeddings (sentence-transformers). Nothing here touches the network
except the one-time model download from Hugging Face."""

from __future__ import annotations

import hashlib
import math
import re
import threading
from functools import lru_cache
from typing import Protocol


class Embedder(Protocol):
    name: str

    def encode_documents(self, texts: list[str]) -> list[list[float]]: ...

    def encode_queries(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Wraps a sentence-transformers model; loads lazily on first use.

    bge-m3 needs no prefixes. The e5 family expects 'query: ' / 'passage: ',
    which is handled automatically if such a model is configured.
    """

    def __init__(self, model_name: str, device: str | None = None, batch_size: int = 16):
        self.name = model_name
        self._device = device
        self._batch_size = batch_size
        self._model = None
        self._is_e5 = "e5" in model_name.lower()
        # Clauses are analysed in parallel and share this model. Encoding from several
        # threads at once hangs PyTorch's Apple-GPU backend (seen in a real run: an endless
        # loop inside the Metal shader cache), so one text batch is encoded at a time. An
        # encode takes milliseconds; the model calls that dominate the run stay parallel.
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name, device=self._device)
        return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            vecs = self._load().encode(
                texts,
                batch_size=self._batch_size,
                normalize_embeddings=True,
                show_progress_bar=len(texts) > 64,
                convert_to_numpy=True,
            )
        return vecs.tolist()

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode([f"passage: {t}" for t in texts] if self._is_e5 else texts)

    def encode_queries(self, texts: list[str]) -> list[list[float]]:
        return self._encode([f"query: {t}" for t in texts] if self._is_e5 else texts)


class HashingEmbedder:
    """Deterministic bag-of-words embedder for tests and offline smoke runs.

    Tokens are hashed into `dim` buckets; cosine similarity then reflects word
    overlap. Good enough to exercise the index and retriever logic without a
    model download; not meant for real retrieval quality.
    """

    name = "hashing-bow"
    _token_re = re.compile(r"[a-zäöüß0-9§]+", re.IGNORECASE)

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in self._token_re.findall(text.lower()):
            if len(tok) < 3:
                continue
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def encode_queries(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


@lru_cache(maxsize=2)
def make_embedder(model_name: str) -> Embedder:
    """Factory used by the app and scripts; 'hashing' selects the offline test embedder.

    Cached: there is one index per contract type and source, and each would otherwise load
    its own copy of the embedding model (about 2 GB)."""
    if model_name == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(model_name)
