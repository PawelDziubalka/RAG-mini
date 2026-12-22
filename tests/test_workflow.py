import json

from rag.answer import REFUSAL
from rag.chunking import Chunk
from rag.retrieval import Hit, Retriever
from rag.workflow import GRADE_PROMPT, REWRITE_PROMPT, corrective_answer, supports

CHUNKS = [
    Chunk("disk.md#alert", "disk.md", "Disk", "A critical disk alert is handled as a P2 incident."),
    Chunk("sla.md#times", "sla.md", "SLA", "| P2 | many users affected | 30 minutes | 8 hours |"),
    Chunk("vpn.md#intro", "vpn.md", "VPN", "Tunnels use IPsec."),
]


class FakeChat:
    """Plays back prepared replies for each step and records which steps were called."""

    def __init__(self, grades=(), queries=(), answer=""):
        self.grades, self.queries, self.answer = list(grades), list(queries), answer
        self.calls = []

    def __call__(self, system, user, schema=None):
        if system == GRADE_PROMPT:
            self.calls.append("grade")
            reply = self.grades.pop(0)
            return reply if isinstance(reply, str) else json.dumps(reply)
        if system == REWRITE_PROMPT:
            self.calls.append("rewrite")
            return json.dumps({"query": self.queries.pop(0)})
        self.calls.append("generate")
        return self.answer


def grade(sufficient, *evidence, missing=""):
    return {"evidence": list(evidence), "sufficient": sufficient, "missing": missing}


def run(chat, question="critical disk alert", k=1):
    return corrective_answer(question, Retriever(CHUNKS, None), k=k, mode="bm25", chat=chat)


def test_enough_sources_means_one_search_and_an_answer():
    chat = FakeChat([grade(True, "handled as a P2 incident")], answer="It is a P2 incident [1].")
    ans = run(chat)
    assert ans.verified and ans.queries == ["critical disk alert"]
    assert chat.calls == ["grade", "generate"]


def test_second_search_adds_the_missing_half_and_keeps_the_first():
    chat = FakeChat([grade(False, "handled as a P2 incident", missing="response time"),
                     grade(True, "handled as a P2 incident", "P2 | many users affected | 30 minutes")],
                    queries=["P2 many users affected minutes"], answer="P2 [1], 30 minutes [2].")
    ans = run(chat, k=2)
    assert ans.queries == ["critical disk alert", "P2 many users affected minutes"]
    assert ans.cited_chunk_ids == ["disk.md#alert", "sla.md#times"]


def test_gives_up_after_two_searches_without_writing_an_answer():
    chat = FakeChat([grade(False), grade(False)], queries=["disk alert phone number"])
    ans = run(chat)
    assert ans.refused and ans.verified and ans.text == REFUSAL
    assert chat.calls == ["grade", "rewrite", "grade"]


def test_a_yes_with_an_invented_quote_counts_as_no():
    chat = FakeChat([grade(True, "Call the on-call engineer at 555-0100.")] * 2, queries=["disk alert phone"])
    assert run(chat).refused


def test_unusable_grader_reply_leads_to_a_refusal_not_a_crash():
    assert run(FakeChat(["not JSON", "[]"], queries=["disk"])).refused


def test_no_search_results_skip_the_grader():
    chat = FakeChat([], queries=["zeppelin"])
    assert run(chat, question="kubernetes").refused
    assert chat.calls == ["rewrite"]


def test_quote_check_ignores_formatting_but_not_words():
    hit = Hit(CHUNKS[1], 1.0, 1, None)
    assert supports(hit, "P2 many users affected, 30 minutes")
    assert not supports(hit, "P2 many users affected, 3 minutes")
    assert not supports(hit, "0 minutes")                  # whole words only
    assert not supports(hit, "...")
