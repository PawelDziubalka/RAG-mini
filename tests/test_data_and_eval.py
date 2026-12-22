"""Checks on the real knowledge base and golden set, plus the metric code."""
import json

from rag.chunking import Chunk
from rag.corpus import DATA_DIR, load_corpus
from rag.evaluation import answer_metrics, load_questions, retrieval_metrics
from rag.retrieval import Retriever


def test_corpus_ids_are_unique():
    chunks = load_corpus()
    assert len({c.id for c in chunks}) == len(chunks)


def test_tickets_point_to_existing_runbooks():
    runbooks = {p.name for p in (DATA_DIR / "runbooks").glob("*.md")}
    for line in (DATA_DIR / "tickets" / "resolved.jsonl").read_text(encoding="utf-8").splitlines():
        assert json.loads(line)["runbook"] in runbooks


def test_golden_set_is_consistent_with_corpus():
    sources = {c.source for c in load_corpus()}
    questions = load_questions()
    assert len({q["id"] for q in questions}) == len(questions)
    for q in questions:
        if q["answerable"]:
            assert q["sources"] and set(q["sources"]) <= sources, q["id"]
            assert q["reference"], q["id"]
        else:
            assert not q["sources"], q["id"]
        assert q["kind"] in ({"direct", "paraphrase", "multi"} if q["answerable"] else {"unanswerable", "near_miss"})
        assert q["kind"] != "multi" or len(q["sources"]) >= 2, q["id"]


def test_retrieval_metrics_on_toy_data():
    chunks = [Chunk("a#1", "a", "a", "backup retention days"), Chunk("b#1", "b", "b", "vpn tunnel")]
    qs = [{"question": "vpn tunnel", "sources": ["b"], "answerable": True},
          {"question": "backup retention", "sources": ["a", "b"], "answerable": True},
          {"question": "nothing", "sources": [], "answerable": False}]
    m = retrieval_metrics(Retriever(chunks, None), qs, mode="bm25", ks=(1,))
    assert m["hit@1"] == 1.0
    assert m["recall@1"] == 0.75        # (1 + 1/2) / 2
    assert m["mrr"] == 1.0


def test_answer_metrics():
    records = [{"answerable": True, "answered": True, "verified": True, "faithful": True, "correct": False, "refused": False},
               {"answerable": True, "answered": False, "verified": True, "faithful": False, "correct": False, "refused": True},
               {"answerable": False, "answered": False, "verified": True, "faithful": False, "correct": False, "refused": True}]
    m = answer_metrics(records)
    assert m["answered"] == 0.5 and m["correct (judge)"] == 0.0 and m["refused_unanswerable"] == 1.0
