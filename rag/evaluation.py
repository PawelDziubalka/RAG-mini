"""Evaluation of retrieval and answers against a small golden set (eval/questions.jsonl).

Retrieval (no chat model needed):
  recall@k  share of the expected source documents found in the top k chunks
  hit@k     share of questions with at least one expected source in the top k
  MRR       mean of 1 / rank of the first relevant chunk (0 if not in the top 10)

Answers (needs the chat model):
  answerable questions:   answered (not refused), citations verified,
                          faithful and correct according to an LLM judge
  unanswerable questions: correctly refused

Every question has a kind, so results can be compared per kind:
  direct        reuses the words of the documents
  paraphrase    describes the problem the way a user would, without the documents' terms
  multi         needs facts from two documents
  unanswerable  a topic the documents don't cover
  near_miss     unanswerable, but the documents contain something very similar
"""
from __future__ import annotations

import json
import pathlib
from typing import Callable

from . import llm
from .answer import Answer, format_sources
from .retrieval import Mode, Retriever

QUESTIONS = pathlib.Path(__file__).resolve().parent.parent / "eval" / "questions.jsonl"

JUDGE_PROMPT = """You grade answers of a retrieval-augmented assistant. Reply with JSON only:
{"faithful": true|false, "correct": true|false, "reason": "<one sentence>"}
faithful: every factual claim in the ANSWER is supported by the SOURCES (citation numbers refer to them).
correct: the ANSWER agrees with the REFERENCE answer on the key facts (it may add supported details)."""


JUDGE_SCHEMA = {"type": "object", "required": ["faithful", "correct", "reason"],
                "properties": {"faithful": {"type": "boolean"}, "correct": {"type": "boolean"},
                               "reason": {"type": "string"}}}


def load_questions(path: pathlib.Path = QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieval_metrics(retriever: Retriever, questions: list[dict], mode: Mode,
                      ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, float]:
    qs = [q for q in questions if q["answerable"]]
    depth = max(max(ks), 10)
    sums = {f"recall@{k}": 0.0 for k in ks} | {f"hit@{k}": 0.0 for k in ks} | {"mrr": 0.0}
    for q in qs:
        expected = set(q["sources"])
        sources = [h.chunk.source for h in retriever.search(q["question"], k=depth, mode=mode)]
        for k in ks:
            found = expected & set(sources[:k])
            sums[f"recall@{k}"] += len(found) / len(expected)
            sums[f"hit@{k}"] += 1.0 if found else 0.0
        first = next((r for r, s in enumerate(sources, start=1) if s in expected), None)
        sums["mrr"] += 1.0 / first if first else 0.0
    return {name: total / len(qs) for name, total in sums.items()}


def by_kind(items: list[dict]) -> dict[str, list[dict]]:
    """Group questions or records by kind, in the order the kinds first appear."""
    groups: dict[str, list[dict]] = {}
    for item in items:
        groups.setdefault(item["kind"], []).append(item)
    return groups


def judge(question: dict, ans: Answer, chat: Callable[..., str] = llm.chat) -> dict:
    user = (f"QUESTION: {question['question']}\n\nREFERENCE: {question['reference']}\n\n"
            f"ANSWER: {ans.text}\n\nSOURCES:\n\n{format_sources(ans.hits)}")
    raw = chat(JUDGE_PROMPT, user, schema=JUDGE_SCHEMA)
    try:
        verdict = json.loads(raw)
        return {"faithful": bool(verdict.get("faithful")), "correct": bool(verdict.get("correct")),
                "reason": str(verdict.get("reason", ""))}
    except json.JSONDecodeError:
        return {"faithful": False, "correct": False, "reason": f"judge returned invalid JSON: {raw[:200]}"}


def answer_metrics(records: list[dict]) -> dict[str, float]:
    """Summarize per-question records produced by the eval script."""
    pos = [r for r in records if r["answerable"]]
    neg = [r for r in records if not r["answerable"]]
    rate = lambda rs, key: sum(1 for r in rs if r[key]) / len(rs) if rs else 0.0
    return {
        "answered": rate(pos, "answered"),
        "citations_verified": rate(pos, "verified"),
        "faithful (judge)": rate(pos, "faithful"),
        "correct (judge)": rate(pos, "correct"),
        "refused_unanswerable": rate(neg, "refused"),
    }
