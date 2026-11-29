"""Embedding with task prefixes and an on-disk cache.

nomic-embed-text is trained with task prefixes: documents are embedded as
"search_document: ..." and questions as "search_query: ...". Leaving them out
makes retrieval noticeably worse. For other models set RAG_EMBED_PREFIXES=0.

Vectors are cached in .cache/ keyed by a hash of model + text, so only new or
changed chunks are embedded again.
"""
from __future__ import annotations

import hashlib
import os
import pathlib
from typing import Callable

import numpy as np

from . import llm

CACHE_DIR = pathlib.Path(__file__).resolve().parent.parent / ".cache"
USE_PREFIXES = os.environ.get("RAG_EMBED_PREFIXES", "1") != "0"


class OllamaEmbedder:
    def __init__(self, model: str | None = None, embed_fn: Callable[[list[str]], np.ndarray] | None = None,
                 cache_dir: pathlib.Path | None = CACHE_DIR):
        self.model = model or llm.EMBED_MODEL
        self._embed = embed_fn or (lambda texts: llm.embed(texts, self.model))
        self.cache_path = cache_dir / f"embeddings-{self.model.replace(':', '_').replace('/', '_')}.npz" if cache_dir else None

    def _prefix(self, kind: str, text: str) -> str:
        return f"{kind}: {text}" if USE_PREFIXES else text

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        inputs = [self._prefix("search_document", t) for t in texts]
        keys = [hashlib.sha1(f"{self.model}\n{t}".encode()).hexdigest() for t in inputs]
        cache = self._load_cache()
        missing = [i for i, k in enumerate(keys) if k not in cache]
        if missing:
            vectors = self._embed([inputs[i] for i in missing])
            for i, v in zip(missing, vectors):
                cache[keys[i]] = v
            self._save_cache(cache)
        return np.stack([cache[k] for k in keys])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self._prefix("search_query", text)])[0]

    def _load_cache(self) -> dict[str, np.ndarray]:
        if not self.cache_path or not self.cache_path.exists():
            return {}
        data = np.load(self.cache_path)
        return dict(zip(data["keys"].tolist(), data["vectors"]))

    def _save_cache(self, cache: dict[str, np.ndarray]) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(exist_ok=True)
        np.savez(self.cache_path, keys=np.array(list(cache)), vectors=np.stack(list(cache.values())))
