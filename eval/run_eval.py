"""Run the evaluation.

  python eval/run_eval.py                          # retrieval: bm25 vs vector vs hybrid (embeddings only)
  python eval/run_eval.py --rerank                 # also the reranker (uses the chat model)
  python eval/run_eval.py --answers                # also answers + LLM judge, basic vs corrective
  python eval/run_eval.py --answers --pipelines corrective --kinds multi near_miss
Per-question details are written to eval/results/latest.json.
"""
import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import answer, build_retriever, corrective_answer, llm  # noqa: E402
from rag.evaluation import answer_metrics, by_kind, judge, load_questions, retrieval_metrics  # noqa: E402

PIPELINES = {"basic": answer, "corrective": corrective_answer}


def print_table(rows: dict[str, dict[str, float]]) -> None:
    cols = list(next(iter(rows.values())))
    width = max(map(len, rows)) + 2
    print(f"{'':<{width}}" + "".join(f"{c:>14}" for c in cols))
    for name, m in rows.items():
        print(f"{name:<{width}}" + "".join(f"{m[c]:>14.2f}" for c in cols))


def evaluate_answers(pipeline: str, questions: list[dict], retriever, k: int, mode: str) -> list[dict]:
    records = []
    for q in questions:
        t0 = time.perf_counter()
        ans = PIPELINES[pipeline](q["question"], retriever, k=k, mode=mode)
        seconds = round(time.perf_counter() - t0, 1)            # without the judge
        verdict = judge(q, ans) if q["answerable"] and not ans.refused else {}
        rec = {"id": q["id"], "kind": q["kind"], "answerable": q["answerable"], "refused": ans.refused,
               "answered": not ans.refused, "verified": ans.verified,
               "faithful": verdict.get("faithful", False), "correct": verdict.get("correct", False),
               "judge_reason": verdict.get("reason", ""), "queries": ans.queries, "cited": ans.cited_chunk_ids,
               "invalid_citations": ans.invalid_citations,
               "uncited_sentences": len(ans.uncited_sentences),
               "seconds": seconds, "answer": ans.text}
        records.append(rec)
        if (rec["refused"] if q["answerable"] else rec["answered"]) or (q["answerable"] and not rec["correct"]):
            problem = "refused" if ans.refused else "answered" if not q["answerable"] else "judged incorrect"
            print(f"  {q['id']} ({q['kind']}) {problem}: {q['question']}")
    return records


def summarize(records: list[dict]) -> dict[str, float]:
    return answer_metrics(records) | {
        "searches per question": sum(len(r["queries"]) for r in records) / len(records),
        "seconds per question": sum(r["seconds"] for r in records) / len(records)}


def kind_scores(records: list[dict]) -> dict[str, float]:
    """One number per kind: correct answers, or correct refusals for unanswerable questions."""
    return {kind: sum(r["correct"] if r["answerable"] else r["refused"] for r in rs) / len(rs)
            for kind, rs in by_kind(records).items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rerank", action="store_true", help="also measure retrieval with the reranker")
    ap.add_argument("--answers", action="store_true", help="also generate and judge answers")
    ap.add_argument("--pipelines", nargs="+", choices=list(PIPELINES), default=list(PIPELINES))
    ap.add_argument("--mode", choices=["bm25", "vector", "hybrid", "rerank"], default="rerank",
                    help="search for answers (default: rerank, the same as ask.py)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--kinds", nargs="+", help="only these kinds of questions")
    a = ap.parse_args()

    questions = [q for q in load_questions() if not a.kinds or q["kind"] in a.kinds]
    if not questions:
        ap.error("no questions of this kind")
    retriever = build_retriever()
    n_pos = sum(q["answerable"] for q in questions)
    print(f"{len(retriever.chunks)} chunks, {len(questions)} questions "
          f"({n_pos} answerable, {len(questions) - n_pos} unanswerable), embeddings: {llm.EMBED_MODEL}")
    out = {"embed_model": llm.EMBED_MODEL}

    if n_pos:
        modes = ["bm25", "vector", "hybrid"] + ["rerank"] * a.rerank
        out["retrieval"] = {}
        answerable = [q for q in questions if q["answerable"]]
        for kind, qs in ({"all answerable": answerable} | by_kind(answerable)).items():
            out["retrieval"][kind] = {mode: retrieval_metrics(retriever, qs, mode) for mode in modes}
            print(f"\nRetrieval, {kind} ({len(qs)}):")
            print_table(out["retrieval"][kind])

    if a.answers:
        out |= {"llm_model": llm.LLM_MODEL, "answers": {}, "kinds": {}, "records": {}}
        for name in a.pipelines:
            print(f"\nAnswers, {name} ({llm.LLM_MODEL}, {a.mode}, k={a.k}), questions to check:")
            records = evaluate_answers(name, questions, retriever, a.k, a.mode)
            out["records"][name] = records
            out["answers"][name], out["kinds"][name] = summarize(records), kind_scores(records)
        print("\nAnswers:")
        for metric in next(iter(out["answers"].values())):
            print(f"  {metric:<24}" + "".join(f"{name} {m[metric]:.2f}   " for name, m in out["answers"].items()))
        print("\nRight outcome per kind (correct answer, or refusal if unanswerable):")
        print_table(out["kinds"])

    results = ROOT / "eval" / "results"
    results.mkdir(exist_ok=True)
    (results / "latest.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDetails: {results / 'latest.json'}")


if __name__ == "__main__":
    main()
