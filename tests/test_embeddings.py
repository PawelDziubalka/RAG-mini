import numpy as np

from rag.embeddings import OllamaEmbedder


def test_cache_embeds_only_new_texts_and_uses_prefixes(tmp_path):
    seen = []

    def fake_embed(texts):
        seen.extend(texts)
        return np.ones((len(texts), 4), dtype=np.float32) / 2

    e = OllamaEmbedder(model="test-model", embed_fn=fake_embed, cache_dir=tmp_path)
    e.embed_documents(["alpha", "beta"])
    assert seen == ["search_document: alpha", "search_document: beta"]

    e2 = OllamaEmbedder(model="test-model", embed_fn=fake_embed, cache_dir=tmp_path)
    vectors = e2.embed_documents(["beta", "gamma"])
    assert seen[2:] == ["search_document: gamma"]      # "beta" came from the cache file
    assert vectors.shape == (2, 4)

    e2.embed_query("where")
    assert seen[-1] == "search_query: where"
