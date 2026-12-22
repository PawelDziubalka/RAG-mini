"""Generate a source-cited answer and verify the citations.

The model sees the retrieved chunks as numbered sources [1]..[k] and must cite
them after each fact. Numbers are easier for small models to copy correctly
than long chunk ids; we map them back to chunk ids afterwards.

Verification is deterministic (no second model call):
  - every cited number must point to a source the model was actually given;
  - an answer that is not a refusal must cite at least one source;
  - sentences without any citation are counted and reported.
A failed check does not hide the answer, it marks it as unverified.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from . import llm
from .retrieval import Hit, Mode, Retriever

REFUSAL = "I don't know based on the available documents."

SYSTEM_PROMPT = f"""You are an assistant for engineers of a managed IT services team.
Answer ONLY from the numbered sources below the question. Rules:
- After every sentence that states a fact, cite its source number(s) in square brackets, e.g. [2] or [1][3].
- Do not use outside knowledge. Do not guess commands, numbers or names that are not in the sources.
- If the sources do not contain the answer, reply with exactly: {REFUSAL}
- Be concise: at most 5 sentences or a short numbered list of steps."""

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit]
    refused: bool
    cited: list[int] = field(default_factory=list)          # valid source numbers, in order of first use
    invalid_citations: list[int] = field(default_factory=list)
    uncited_sentences: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)        # searches made; more than one if a query was rewritten

    @property
    def verified(self) -> bool:
        if self.refused:
            return not self.cited and not self.invalid_citations
        return bool(self.cited) and not self.invalid_citations

    @property
    def cited_chunk_ids(self) -> list[str]:
        return [self.hits[n - 1].chunk.id for n in self.cited]


def format_sources(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{n}] ({h.chunk.id})\n{h.chunk.text}" for n, h in enumerate(hits, start=1))


def is_refusal(text: str) -> bool:
    return "don't know based on the available documents" in text.lower().replace("’", "'")


def check_citations(text: str, n_sources: int) -> tuple[list[int], list[int], list[str]]:
    """Return (valid cited numbers, invalid numbers, sentences without a citation)."""
    valid, invalid = [], []
    for group in CITATION.findall(text):
        for num in (int(x) for x in group.split(",")):
            target = valid if 1 <= num <= n_sources else invalid
            if num not in target:
                target.append(num)
    uncited = []
    for sentence in SENTENCE_END.split(text):
        s = sentence.strip()
        # ignore headings, list numbers and very short fragments
        if len(s.split()) >= 5 and not CITATION.search(s) and not s.endswith(":"):
            uncited.append(s)
    return valid, invalid, uncited


def answer(question: str, retriever: Retriever, k: int = 5, mode: Mode = "hybrid",
           chat: Callable[..., str] = llm.chat) -> Answer:
    hits = retriever.search(question, k=k, mode=mode)
    ans = generate(question, hits, chat) if hits else Answer(question, REFUSAL, hits, refused=True)
    ans.queries = [question]
    return ans


def generate(question: str, hits: list[Hit], chat: Callable[..., str] = llm.chat) -> Answer:
    """Write an answer from the given chunks and check its citations."""
    text = chat(SYSTEM_PROMPT, f"Question: {question}\n\nSources:\n\n{format_sources(hits)}")
    refused = is_refusal(text)
    valid, invalid, uncited = check_citations(text, len(hits))
    return Answer(question, text, hits, refused, valid, invalid, [] if refused else uncited)
