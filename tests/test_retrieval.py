import pytest

from rag.bm25 import BM25, tokenize
from rag.chunking import Chunk
from rag.retrieval import Retriever, rrf


def chunk(i, text):
    return Chunk(id=f"d{i}", source=f"d{i}", title=f"d{i}", text=text)


def test_tokenizer_keeps_identifiers_and_drops_stopwords():
    assert tokenize("What fixed INC-1003 in pg_wal?") == [
        "fixed", "inc-1003", "inc", "1003", "pg_wal", "pg", "wal"]


def test_bm25_ranks_exact_identifier_first():
    docs = ["ticket INC-1003 disk full", "ticket INC-1004 disk warning", "certificate renewal"]
    scores = BM25(docs).scores("INC-1003")
    assert scores.argmax() == 0 and scores[0] > 2 * scores[1] and scores[2] == 0


def test_bm25_rare_terms_weigh_more():
    docs = ["disk full alert", "disk usage", "disk io", "replication slot inactive"]
    scores = BM25(docs).scores("disk slot")
    assert scores.argmax() == 3


def test_rrf_rewards_items_ranked_by_both():
    scores = rrf([[0, 1, 2], [2, 1, 0], [1]])
    assert max(scores, key=scores.get) == 1


def test_hybrid_returns_hits_with_both_ranks(fake_embedder):
    chunks = [chunk(0, "nightly backup retention thirty days"),
              chunk(1, "vpn tunnel phase one proposal"),
              chunk(2, "api rate limit 429 retry-after")]
    r = Retriever(chunks, fake_embedder)
    hits = r.search("429 retry-after", k=2)
    assert hits[0].chunk.id == "d2"
    assert hits[0].bm25_rank == 1 and hits[0].vector_rank == 1
    assert len(hits) == 2


def test_bm25_mode_works_without_embedder():
    r = Retriever([chunk(0, "backup"), chunk(1, "vpn")], embedder=None)
    assert [h.chunk.id for h in r.search("vpn", mode="bm25")] == ["d1"]
    with pytest.raises(ValueError):
        r.search("vpn", mode="vector")
