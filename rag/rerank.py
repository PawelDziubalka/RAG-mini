"""Reranking with the local chat model.

Hybrid search compares the question with each chunk separately and only by words or
vectors. The reranker lets a model read the question and the best candidates together
and put them in order. It is slower (one model call per search), so it only sees the
candidates that hybrid search has already found.
"""
from __future__ import annotations

import json
from typing import Callable

from . import llm

PROMPT = """You rank search results for engineers of a managed IT services team.
Order the numbered passages by how directly they help to answer the question, best first.
If the question has several parts, put a passage for each part near the top.
Reply with JSON only: {"ranking": [<passage numbers, best first>]}"""

SCHEMA = {"type": "object", "required": ["ranking"],
          "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}}}


def parse_ranking(raw: str, n: int) -> list[int]:
    """Turn the model's reply into an order of 0-based indexes that always contains all n items.

    Numbers that don't exist and repeats are dropped, and passages the model left out keep
    their original order at the end. An unusable reply therefore changes nothing.
    """
    try:
        ranking = json.loads(raw)["ranking"]
    except (json.JSONDecodeError, KeyError, TypeError):
        ranking = []
    if not isinstance(ranking, list):
        ranking = []
    order = [x - 1 for x in ranking if type(x) is int and 1 <= x <= n]
    return list(dict.fromkeys(order + list(range(n))))


class LLMReranker:
    def __init__(self, chat: Callable[..., str] = llm.chat):
        self.chat = chat

    def order(self, query: str, texts: list[str]) -> list[int]:
        """Indexes of ``texts``, the most useful first."""
        if len(texts) < 2:
            return list(range(len(texts)))
        passages = "\n\n".join(f"[{n}]\n{t}" for n, t in enumerate(texts, start=1))
        return parse_ranking(self.chat(PROMPT, f"Question: {query}\n\nPassages:\n\n{passages}", schema=SCHEMA),
                             len(texts))
