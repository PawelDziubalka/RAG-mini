from rag.answer import REFUSAL, answer, check_citations, is_refusal
from rag.chunking import Chunk
from rag.retrieval import Retriever


def test_valid_invalid_and_grouped_citations():
    valid, invalid, uncited = check_citations("Backups run nightly [1]. Kept for 30 days [2, 3]. Also [7].", 3)
    assert valid == [1, 2, 3]
    assert invalid == [7]
    assert uncited == []


def test_uncited_sentences_are_reported():
    text = "Daily backups are kept for thirty days [1]. Monthly backups are kept for twelve months."
    _, _, uncited = check_citations(text, 2)
    assert uncited == ["Monthly backups are kept for twelve months."]


def test_short_fragments_and_list_numbers_are_not_counted():
    _, _, uncited = check_citations("Steps:\n1. Open the dashboard [1].\n2. Check the key [1].", 1)
    assert uncited == []


def test_refusal_detection_tolerates_curly_apostrophe():
    assert is_refusal(REFUSAL)
    assert is_refusal("I don’t know based on the available documents.")
    assert not is_refusal("Backups are kept for 30 days [1].")


def _retriever():
    chunks = [Chunk("b.md#retention", "b.md", "Backups > Retention", "Daily backups are kept for 30 days."),
              Chunk("v.md#intro", "v.md", "VPN", "Tunnels use IPsec.")]
    return Retriever(chunks, embedder=None)


def test_answer_maps_citation_numbers_to_chunk_ids():
    fake_chat = lambda system, user: "Daily backups are kept for 30 days [1]."
    ans = answer("How long are daily backups kept?", _retriever(), mode="bm25", chat=fake_chat)
    assert ans.verified and not ans.refused
    assert ans.cited_chunk_ids == ["b.md#retention"]


def test_answer_with_out_of_range_citation_is_unverified():
    fake_chat = lambda system, user: "Daily backups are kept for 30 days [4]."
    ans = answer("How long are daily backups kept?", _retriever(), mode="bm25", chat=fake_chat)
    assert not ans.verified and ans.invalid_citations == [4]


def test_no_retrieved_chunks_means_refusal_without_calling_the_model():
    def fail(*_):
        raise AssertionError("model must not be called")
    ans = answer("kubernetes", _retriever(), mode="bm25", chat=fail)
    assert ans.refused and ans.verified
