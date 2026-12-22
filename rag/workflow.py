"""Corrective RAG as a LangGraph state machine.

  retrieve -> grade -> generate            the sources are enough
                    -> rewrite -> retrieve  something is missing: search again with a better query
                    -> refuse               still missing after MAX_SEARCHES

``rag.answer.answer`` always searches once and leaves the decision to refuse to the
model that writes the answer. Here a separate step decides whether the sources are
enough before anything is written. The grader has to copy the sentences that contain
the answer, and code checks that they really appear in the sources: a "yes" without
a real quote counts as a "no".
"""
from __future__ import annotations

import json
import re
from typing import Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from . import llm
from .answer import REFUSAL, Answer, format_sources, generate
from .retrieval import Hit, Mode, Retriever

MAX_SEARCHES = 2

GRADE_PROMPT = """You check whether numbered sources are enough to answer a question. You do not answer it.
Reply with JSON only:
{"evidence": ["<sentence copied word for word from a source>", ...], "sufficient": true|false, "missing": "<what is missing>"}
- evidence: for every part of the question, the sentence that answers it. Empty if there is none.
- sufficient: true only if the evidence states the specific facts the question asks for.
  A source about the same topic, or about a similar system, customer or value, is not enough.
  Users describe problems in everyday words: a source that states the same thing in technical terms counts.
- missing: the facts that are still missing, in a few words. Empty if sufficient is true."""

# The order matters: the model quotes first and judges after. The limits matter too: without them
# a small model sometimes argues with itself inside "missing" for thousands of characters.
GRADE_SCHEMA = {"type": "object", "required": ["evidence", "sufficient", "missing"],
                "properties": {"evidence": {"type": "array", "maxItems": 4,
                                            "items": {"type": "string", "maxLength": 300}},
                               "sufficient": {"type": "boolean"},
                               "missing": {"type": "string", "maxLength": 200}}}

REWRITE_PROMPT = """You improve search queries for a knowledge base of IT runbooks and resolved tickets.
Write one new query for the missing facts, with the technical terms a runbook would use.
Do not repeat a query that was already tried. Reply with JSON only: {"query": "<new query>"}"""

REWRITE_SCHEMA = {"type": "object", "required": ["query"], "properties": {"query": {"type": "string", "maxLength": 200}}}


class State(TypedDict, total=False):
    question: str            # what the user asked, never changed
    queries: list[str]       # every query so far, the last one is current
    hits: list[Hit]          # what the model will see as sources
    evidence: list[str]      # quotes that were found in the sources
    sufficient: bool
    missing: str
    answer: Answer


def _words(text: str) -> str:
    """Only letters and digits, so Markdown, line breaks and quotation marks don't matter."""
    return f" {' '.join(re.findall(r'[a-z0-9]+', text.lower()))} "


def supports(hit: Hit, quote: str) -> bool:
    """Does the quote really appear in this source?"""
    return bool(quote.strip()) and _words(quote).strip() != "" and _words(quote) in _words(hit.chunk.text)


def _load(raw: str) -> dict:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def build_graph(retriever: Retriever, k: int = 5, mode: Mode = "hybrid", chat: Callable[..., str] = llm.chat):
    def retrieve(state: State) -> State:
        queries = state.get("queries") or [state["question"]]
        # chunks that already gave evidence stay, so a second search can add the other half of an answer
        kept = [h for h in state.get("hits", []) if any(supports(h, q) for q in state.get("evidence", []))]
        seen = {h.chunk.id for h in kept}
        new = [h for h in retriever.search(queries[-1], k=k, mode=mode) if h.chunk.id not in seen]
        return {"queries": queries, "hits": (kept + new)[:k]}

    def grade(state: State) -> State:
        if not state["hits"]:
            return {"evidence": [], "sufficient": False, "missing": state["question"]}
        verdict = _load(chat(GRADE_PROMPT, f"Question: {state['question']}\n\nSources:\n\n"
                                           f"{format_sources(state['hits'])}", schema=GRADE_SCHEMA))
        quotes = verdict.get("evidence")
        quotes = [q for q in quotes if isinstance(q, str)] if isinstance(quotes, list) else []
        evidence = [q for q in quotes if any(supports(h, q) for h in state["hits"])]
        return {"evidence": evidence, "sufficient": verdict.get("sufficient") is True and bool(evidence),
                "missing": str(verdict.get("missing") or "")}

    def rewrite(state: State) -> State:
        tried = "\n".join(f"- {q}" for q in state["queries"])
        better = _load(chat(REWRITE_PROMPT, f"Question: {state['question']}\n\nMissing: {state['missing']}\n\n"
                                            f"Already tried:\n{tried}", schema=REWRITE_SCHEMA)).get("query")
        return {"queries": state["queries"] + [str(better or state["missing"] or state["question"])]}

    def write_answer(state: State) -> State:
        return {"answer": generate(state["question"], state["hits"], chat)}

    def refuse(state: State) -> State:
        return {"answer": Answer(state["question"], REFUSAL, state["hits"], refused=True)}

    def after_grade(state: State) -> Literal["generate", "rewrite", "refuse"]:
        if state["sufficient"]:
            return "generate"
        return "rewrite" if len(state["queries"]) < MAX_SEARCHES else "refuse"

    g = StateGraph(State)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("rewrite", rewrite)
    g.add_node("generate", write_answer)
    g.add_node("refuse", refuse)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade)
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", END)
    g.add_edge("refuse", END)
    return g.compile()


def corrective_answer(question: str, retriever: Retriever, k: int = 5, mode: Mode = "hybrid",
                      chat: Callable[..., str] = llm.chat,
                      on_step: Callable[[str, State], None] | None = None) -> Answer:
    """Same result type as ``answer``. ``on_step`` gets every node's name and what it changed."""
    state: State = {}
    for update in build_graph(retriever, k, mode, chat).stream({"question": question}, stream_mode="updates"):
        for node, change in update.items():
            state.update(change)
            if on_step:
                on_step(node, change)
    ans = state["answer"]
    ans.queries = state["queries"]
    return ans
