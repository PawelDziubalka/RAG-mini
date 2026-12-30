"""Ask the knowledge base a question.

  python ask.py "How long do we keep daily backups?"
  python ask.py --mode bm25 --k 3 "What fixed INC-1003?"
  python ask.py --retrieve-only "VPN tunnel down"       # no chat model needed
  python ask.py --corrective "A factory has gone dark on our screens. How long before we lose data?"
"""
import argparse

from rag import Answer, Hit, answer, build_retriever, corrective_answer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="+")
    ap.add_argument("--k", type=int, default=5, help="number of chunks given to the model")
    ap.add_argument("--mode", choices=["rerank", "hybrid", "bm25", "vector"],
                    help="rerank = hybrid results put in order by the chat model. Default: rerank for answers, "
                         "hybrid with --retrieve-only, so that it needs no chat model")
    ap.add_argument("--retrieve-only", action="store_true", help="show retrieved chunks, skip the answer")
    ap.add_argument("--corrective", action="store_true",
                    help="check the sources first; rewrite the query and search again if something is missing")
    a = ap.parse_args()
    q = " ".join(a.question)
    mode = a.mode or ("hybrid" if a.retrieve_only else "rerank")

    retriever = build_retriever()
    if a.corrective and not a.retrieve_only:
        print_answer(corrective_answer(q, retriever, k=a.k, mode=mode, on_step=print_step))
        return
    if a.retrieve_only:
        print_hits(retriever.search(q, k=a.k, mode=mode), mode, len(retriever.chunks))
        return
    ans = answer(q, retriever, k=a.k, mode=mode)
    print_hits(ans.hits, mode, len(retriever.chunks))       # the search that was used: a second one would rerank twice
    print_answer(ans)


def print_hits(hits: list[Hit], mode: str, n_chunks: int) -> None:
    print(f"Retrieved ({mode}, {n_chunks} chunks indexed):")
    for n, h in enumerate(hits, start=1):
        print(f"  [{n}] {h.chunk.id:<55} bm25 #{h.bm25_rank or '-':<3} vector #{h.vector_rank or '-'}")


def print_step(node: str, change: dict) -> None:
    """Show what one node of the corrective workflow did."""
    if node == "retrieve":
        print(f"retrieve  {change['queries'][-1]!r}")
        for n, h in enumerate(change["hits"], start=1):
            print(f"            [{n}] {h.chunk.id}")
    elif node == "grade":
        print("grade     " + ("enough" if change["sufficient"] else f"not enough, missing: {change['missing'] or '-'}"))
        for quote in change["evidence"]:
            print(f"            quote: {quote}")
    elif node != "rewrite":        # the new query is printed by the next retrieve
        print(node)


def print_answer(ans: Answer) -> None:
    print(f"\n{ans.text}\n")
    if ans.refused:
        print("Status: refused (the sources do not answer the question)")
        return
    print("Sources:", ", ".join(f"[{n}] {ans.hits[n - 1].chunk.id}" for n in ans.cited) or "none")
    if ans.invalid_citations:
        print("WARNING: cites sources it was not given:", ans.invalid_citations)
    if ans.uncited_sentences:
        print(f"WARNING: {len(ans.uncited_sentences)} sentence(s) without a citation")
    print("Status:", "citations verified" if ans.verified else "UNVERIFIED, check the sources")


if __name__ == "__main__":
    main()
