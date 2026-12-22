import json

import pytest

from rag.chunking import Chunk
from rag.rerank import LLMReranker, parse_ranking
from rag.retrieval import Retriever


@pytest.mark.parametrize("raw, expected", [
    ('{"ranking": [3, 1, 2]}', [2, 0, 1]),
    ('{"ranking": [3]}', [2, 0, 1]),                       # the rest keeps its order
    ('{"ranking": [9, 0, 2, 2, "1", true]}', [1, 0, 2]),   # unknown numbers, repeats and wrong types are dropped
    ("not JSON", [0, 1, 2]),
    ('{"ranking": null}', [0, 1, 2]),
    ("[1, 2]", [0, 1, 2]),
])
def test_parse_ranking_always_returns_every_item_once(raw, expected):
    assert parse_ranking(raw, 3) == expected


def test_rerank_mode_reorders_hybrid_results(fake_embedder):
    chunks = [Chunk(f"d{i}", f"d{i}", "t", text) for i, text in
              enumerate(["backup job failed", "backup retention days", "vpn tunnel"])]
    prompts = []

    def fake_chat(system, user, schema=None):
        prompts.append(user)
        return json.dumps({"ranking": [2]})

    r = Retriever(chunks, fake_embedder, LLMReranker(fake_chat))
    before = [h.chunk.id for h in r.search("backup", k=3)]
    after = [h.chunk.id for h in r.search("backup", k=2, mode="rerank")]
    assert after == [before[1], before[0]]
    assert "vpn tunnel" in prompts[0]                      # it reads more candidates than it returns


def test_rerank_mode_needs_a_reranker(fake_embedder):
    with pytest.raises(ValueError):
        Retriever([Chunk("a", "a", "a", "a")], fake_embedder).search("a", mode="rerank")
