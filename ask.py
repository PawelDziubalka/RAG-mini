"""Ask the knowledge base a question.

  python ask.py "How long do we keep daily backups?"
  python ask.py --mode bm25 --k 3 "What fixed INC-1003?"
  python ask.py --retrieve-only "VPN tunnel down"       # no chat model needed
"""
import argparse

from rag import answer, build_retriever


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="+")
    ap.add_argument("--k", type=int, default=5, help="number of chunks given to the model")
    ap.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    ap.add_argument("--retrieve-only", action="store_true", help="show retrieved chunks, skip the answer")
    a = ap.parse_args()
    q = " ".join(a.question)

    retriever = build_retriever()
    hits = retriever.search(q, k=a.k, mode=a.mode)
    print(f"Retrieved ({a.mode}, {len(retriever.chunks)} chunks indexed):")
    for n, h in enumerate(hits, start=1):
        print(f"  [{n}] {h.chunk.id:<55} bm25 #{h.bm25_rank or '-':<3} vector #{h.vector_rank or '-'}")
    if a.retrieve_only:
        return

    ans = answer(q, retriever, k=a.k, mode=a.mode)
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
