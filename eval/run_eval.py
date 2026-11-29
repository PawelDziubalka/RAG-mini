"""Run the evaluation.

  python eval/run_eval.py                  # retrieval: bm25 vs vector vs hybrid (embeddings only)
  python eval/run_eval.py --answers        # also answers + LLM judge (uses the chat model)
  python eval/run_eval.py --answers --limit 5
Per-question details are written to eval/results/latest.json.
"""
import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import answer, build_retriever, llm  # noqa: E402
from rag.evaluation import answer_metrics, judge, load_questions, retrieval_metrics  # noqa: E402


def print_table(rows: dict[str, dict[str, float]]) -> None:
    cols = list(next(iter(rows.values())))
    print(f"{'':<8}" + "".join(f"{c:>11}" for c in cols))
    for name, m in rows.items():
        print(f"{name:<8}" + "".join(f"{m[c]:>11.2f}" for c in cols))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="store_true", help="also generate and judge answers")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (answers)")
    a = ap.parse_args()

    questions = load_questions()
    retriever = build_retriever()
    n_pos = sum(q["answerable"] for q in questions)
    print(f"{len(retriever.chunks)} chunks, {len(questions)} questions "
          f"({n_pos} answerable, {len(questions) - n_pos} unanswerable), embeddings: {llm.EMBED_MODEL}\n")

    rows = {mode: retrieval_metrics(retriever, questions, mode) for mode in ("bm25", "vector", "hybrid")}
    print("Retrieval (answerable questions):")
    print_table(rows)
    out = {"embed_model": llm.EMBED_MODEL, "retrieval": rows}

    if a.answers:
        print(f"\nAnswers with {llm.LLM_MODEL} (hybrid, k={a.k}):")
        records = []
        for q in questions[: a.limit or None]:
            t0 = time.perf_counter()
            ans = answer(q["question"], retriever, k=a.k)
            verdict = judge(q, ans) if q["answerable"] and not ans.refused else {}
            rec = {"id": q["id"], "answerable": q["answerable"], "refused": ans.refused,
                   "answered": not ans.refused, "verified": ans.verified,
                   "faithful": verdict.get("faithful", False), "correct": verdict.get("correct", False),
                   "judge_reason": verdict.get("reason", ""), "cited": ans.cited_chunk_ids,
                   "invalid_citations": ans.invalid_citations,
                   "uncited_sentences": len(ans.uncited_sentences),
                   "seconds": round(time.perf_counter() - t0, 1), "answer": ans.text}
            records.append(rec)
            mark = ("refused" if ans.refused else "answered") + ("" if q["answerable"] != ans.refused else "  <-- check")
            print(f"  {q['id']}  {mark}")
        summary = answer_metrics(records)
        print()
        for name, value in summary.items():
            print(f"  {name:<22} {value:.2f}")
        out |= {"llm_model": llm.LLM_MODEL, "answers": summary, "records": records}

    results = ROOT / "eval" / "results"
    results.mkdir(exist_ok=True)
    (results / "latest.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDetails: {results / 'latest.json'}")


if __name__ == "__main__":
    main()
