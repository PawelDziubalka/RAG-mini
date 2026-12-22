"""Hybrid retrieval: BM25 + embeddings, merged with Reciprocal Rank Fusion (RRF).

BM25 scores and cosine similarities are on different scales, so adding them
needs tuning. RRF uses only the rank in each list: score = sum(1 / (60 + rank)).
A chunk ranked high by either method rises to the top, with no weights to tune.

Mode "rerank" takes the best hybrid results and lets a reranker put them in order.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from .bm25 import BM25
from .chunking import Chunk

Mode = Literal["bm25", "vector", "hybrid", "rerank"]
RRF_K = 60          # constant from the original RRF paper (Cormack et al., 2009)
CANDIDATES = 20     # how deep each ranking goes before fusion
RERANK_DEPTH = 12   # how many hybrid results the reranker reads


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    def order(self, query: str, texts: list[str]) -> list[int]: ...


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None    # 1-based rank in the keyword list, None if outside CANDIDATES
    vector_rank: int | None  # 1-based rank in the embedding list


def rrf(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Fuse several rankings (lists of item indexes, best first) into one score per item."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return scores


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None, reranker: Reranker | None = None):
        self.chunks = chunks
        self.bm25 = BM25([c.text for c in chunks])
        self.embedder = embedder
        self.reranker = reranker
        self.vectors = embedder.embed_documents([c.text for c in chunks]) if embedder else None

    def _bm25_ranking(self, query: str) -> list[int]:
        s = self.bm25.scores(query)
        return [int(i) for i in np.argsort(-s, kind="stable")[:CANDIDATES] if s[i] > 0]

    def _vector_ranking(self, query: str) -> list[int]:
        if self.embedder is None:
            raise ValueError("vector and hybrid search need an embedder")
        s = self.vectors @ self.embedder.embed_query(query)
        return [int(i) for i in np.argsort(-s, kind="stable")[:CANDIDATES]]

    def search(self, query: str, k: int = 5, mode: Mode = "hybrid") -> list[Hit]:
        if mode == "rerank":
            return self._reranked(query, k)
        lexical = self._bm25_ranking(query) if mode in ("bm25", "hybrid") else []
        semantic = self._vector_ranking(query) if mode in ("vector", "hybrid") else []
        lex_rank = {idx: r for r, idx in enumerate(lexical, start=1)}
        sem_rank = {idx: r for r, idx in enumerate(semantic, start=1)}
        fused = rrf([r for r in (lexical, semantic) if r])
        best = sorted(fused, key=lambda i: (-fused[i], i))[:k]
        return [Hit(self.chunks[i], fused[i], lex_rank.get(i), sem_rank.get(i)) for i in best]

    def _reranked(self, query: str, k: int) -> list[Hit]:
        if self.reranker is None:
            raise ValueError("rerank search needs a reranker")
        hits = self.search(query, k=max(k, RERANK_DEPTH), mode="hybrid")
        return [hits[i] for i in self.reranker.order(query, [h.chunk.text for h in hits])][:k]
