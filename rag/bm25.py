"""Okapi BM25 keyword search, written out in full (about 30 lines) instead of a library.

Embeddings are good at paraphrases ("users can't sign in") but weak at exact
identifiers: ticket numbers, error codes, command names. BM25 covers those.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")   # keeps "inc-1003", "pg_wal", "10.42.8.0/24"
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i if in is it its of on or "
    "our should that the their them there this to was we what when which who why will with "
    "you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase tokens; a compound like "pg_wal" also yields its parts ("pg", "wal")."""
    out = []
    for tok in TOKEN.findall(text.lower()):
        parts = re.split(r"[-_./]", tok)
        out += [tok] + parts if len(parts) > 1 else [tok]
    return [t for t in out if t not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], dtype=np.float32)
        self.avg_len = float(self.lens.mean()) if len(docs) else 0.0
        df = Counter(term for tf in self.tfs for term in tf)
        n = len(docs)
        # Lucene-style IDF: stays positive even for terms that appear in most documents
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tfs), dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.lens / (self.avg_len or 1.0))
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            tf = np.array([d[term] for d in self.tfs], dtype=np.float32)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out
