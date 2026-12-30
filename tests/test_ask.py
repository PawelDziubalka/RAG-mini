import pytest

import ask
from rag import Answer


@pytest.mark.parametrize("args, expected", [
    (["q"], "rerank"),
    (["--corrective", "q"], "rerank"),
    (["--mode", "hybrid", "q"], "hybrid"),
    (["--retrieve-only", "q"], "hybrid"),                    # must work without a chat model
    (["--retrieve-only", "--mode", "rerank", "q"], "rerank"),
])
def test_default_search_mode(monkeypatch, args, expected):
    used = []

    class FakeRetriever:
        chunks = []

        def search(self, query, k, mode):
            used.append(mode)
            return []

    def fake_answer(question, retriever, k, mode, on_step=None):
        used.append(mode)
        return Answer(question, "", [], refused=True)

    monkeypatch.setattr("sys.argv", ["ask.py", *args])
    monkeypatch.setattr(ask, "build_retriever", FakeRetriever)
    monkeypatch.setattr(ask, "answer", fake_answer)
    monkeypatch.setattr(ask, "corrective_answer", fake_answer)
    ask.main()
    assert used == [expected]
