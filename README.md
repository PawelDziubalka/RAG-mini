# rag-mini

A small, fully local RAG assistant for an IT managed-services team. It answers L1/L2 questions
from **runbooks** and **resolved tickets**, cites its sources, says "I don't know" when the
documents don't cover the question, and comes with an evaluation that measures all of that.
An optional corrective workflow (LangGraph) checks the sources before answering and searches again
when something is missing.

Everything runs on your machine with [Ollama](https://ollama.com): no API keys, and no data
leaves the computer. All runbooks and tickets in `data/` are fictional.

For each question `ask.py` prints the retrieved chunks (with their rank in the keyword and in
the embedding search), the answer with `[n]` citations, the sources those numbers point to, and
whether the citation check passed.

## How it works

```
data/runbooks/*.md ──► heading-aware chunks ─┐
data/tickets/*.jsonl ─► one chunk per ticket ─┤
                                             ├─► BM25 index ───────┐
                                             └─► embeddings (cache) ┤
question ──────────────────────────────────────────────────────────►├─► RRF fusion ─► reranking ─► top-k chunks
                                                                    │
top-k chunks as numbered sources [1]..[k] ─► LLM ─► answer ─► citation check ─► verified / unverified
```

### Corrective workflow (`--corrective`)

```mermaid
graph LR
    question([question]) --> retrieve --> grade
    grade -- enough --> generate --> checked([answer + citation check])
    grade -- something is missing --> rewrite --> retrieve
    grade -- still missing after 2 searches --> refuse --> refusal([I don't know])
```

- **Grading is a separate step.** The basic pipeline leaves the decision to refuse to the model that
  is writing the answer. Here the grader decides first, and `generate` runs only if it says yes.
- **A "yes" needs a quote.** The grader copies the sentences that contain the answer, and code checks
  that they really appear in the sources. An invented quote turns the verdict into a "no".
- **Evidence is kept between searches.** Chunks that already gave a valid quote stay in the sources,
  so the second search can add the other half of a two-document answer.
- **The loop is bounded:** two searches, then a refusal. The grader's output is bounded too, by length
  limits in the JSON Schema. Without them the 9B model sometimes argued with itself inside a text field
  for more than 13,000 characters, over 20 seconds for one call.
- **Why LangGraph here and nowhere else:** this is the only part with a branch and a loop. Search,
  fusion and citation checks stay plain Python.

### Design decisions

- **Chunking by headings, not by character count.** Each runbook section is one chunk and starts
  with its heading path (`Nightly backups and restore > Restore to a point in time`), so a chunk
  still makes sense on its own. Long sections are split on paragraph boundaries; code blocks are
  never split, and `# comments` inside them are not mistaken for headings.
- **Tickets stay whole.** A resolved ticket is short, and the problem only makes sense next to
  its resolution, so each ticket is a single chunk with its ID as the citation.
- **Hybrid search.** Embeddings handle paraphrases ("land on the login page again" finds
  "redirect loop"), BM25 handles exact identifiers (`INC-1003`, `429`, `NO_PROPOSAL_CHOSEN`).
  BM25 is written out in `rag/bm25.py` (about 30 lines) instead of pulling in a library. The
  tokenizer keeps compounds such as `pg_wal` and also indexes their parts.
- **Reciprocal Rank Fusion** merges the two rankings using ranks only
  (`score = Σ 1 / (60 + rank)`), so BM25 scores and cosine similarities never need to be put on
  a common scale or weighted.
- **Reranking, on by default for answers.** The chat model reads the question together with the 12 best
  hybrid results and puts them in order. An unusable reply leaves the hybrid order unchanged. It
  needs no extra model or library, at the cost of one more model call per search, about 0.3 s. It is the
  default because it raised MRR from 0.90 to 0.98 (see Results). `--mode hybrid` turns it off, and
  `--retrieve-only` uses hybrid search, so that it works without a chat model.
- **Task prefixes for nomic-embed-text** (`search_document:` / `search_query:`), which the model
  was trained with. Embeddings are cached in `.cache/` by content hash, so only changed chunks
  are embedded again.
- **Numbered citations, checked in code.** The model gets the chunks as sources `[1]..[k]`;
  numbers are easier for a small model to copy than long IDs. After generation, a deterministic
  check (no second model call) verifies that every cited number refers to a source the model was
  actually given, that a non-refusal cites at least one source, and lists sentences without any
  citation. A failed check doesn't hide the answer, it marks it **UNVERIFIED**.
- **Explicit refusal.** If the sources don't contain the answer, the model must reply with one
  fixed sentence, which the code detects. If retrieval returns nothing, the model isn't called.
- **Temperature 0** for answers and for the judge, so evaluation runs are comparable.

## Quick start

1. Install [Ollama](https://ollama.com/download) and pull the models:
   ```bash
   ollama pull nomic-embed-text
   ollama pull qwen3.5:9b        # or any chat model you have; set RAG_LLM to use it
   ```
2. Install the Python dependencies (Python 3.13 or newer; CI tests 3.13, 3.14 and 3.15):
   ```bash
   python3.15 -m venv .venv && source .venv/bin/activate   # Windows: py -3.15 -m venv .venv; .venv\Scripts\activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```
3. Ask a question:
   ```bash
   python ask.py "How long do we keep daily backups?"
   python ask.py --retrieve-only "VPN tunnel down"     # only the retrieved chunks
   python ask.py --mode bm25 "What fixed INC-1003?"     # compare bm25 / vector / hybrid / rerank
   python ask.py --corrective "How long does a restore of the billing database take?"   # shows every step
   ```

Settings (environment variables): `RAG_LLM` (chat model, default `qwen3.5:9b`), `RAG_EMBED`
(embedding model, default `nomic-embed-text`), `RAG_EMBED_PREFIXES=0` for embedding models
without task prefixes, `RAG_THINK=0` to turn off a reasoning model's thinking, `OLLAMA_HOST`
for a remote Ollama server. LangGraph can send traces to LangSmith, but only if you turn that on
yourself (`LANGSMITH_TRACING`); by default nothing is sent.

## Evaluation

`eval/questions.jsonl` holds 48 questions: 36 answerable ones, each with the documents that
contain the answer and a reference answer, and 12 that the documents do not answer.

| Kind | Questions | What it tests |
|---|---|---|
| direct | 22 | reuses the words of the documents |
| paraphrase | 8 | everyday words instead of the documents' terms ("the padlock runs out" for an expiring certificate) |
| multi | 6 | needs facts from two documents |
| unanswerable | 6 | a topic the documents don't cover |
| near_miss | 6 | unanswerable, but something very similar is there (how long a *backup* took, not a *restore*) |

```bash
python eval/run_eval.py                      # retrieval only: needs just the embedding model
python eval/run_eval.py --rerank             # also the reranker
python eval/run_eval.py --answers            # plus answers and an LLM judge, basic vs corrective
python eval/run_eval.py --answers --mode hybrid      # the same without reranking
python eval/run_eval.py --answers --pipelines corrective --kinds multi near_miss
```

Retrieval is measured on the answerable questions, for each mode and each kind:

| Metric | Meaning |
|---|---|
| recall@k | share of the expected source documents found in the top k chunks |
| hit@k | share of questions with at least one expected source in the top k |
| MRR | mean of 1 / rank of the first relevant chunk |

Answers:

| Metric | Meaning |
|---|---|
| answered | answerable questions that were not refused |
| citations_verified | answerable questions whose answer passed the citation check |
| faithful (judge) | every claim is supported by the retrieved sources, according to the judge |
| correct (judge) | the answer agrees with the reference answer on the key facts |
| refused_unanswerable | unanswerable questions that were correctly refused |

The judge is the same local model, asked for a JSON verdict. Per-question details (answer,
cited chunks, judge's reason, time) go to `eval/results/latest.json`.

### Results

Run on 2026-12-22: `qwen3.5:9b` with thinking turned off (`RAG_THINK=0`) for reranking, grading, answers
and judging, `nomic-embed-text` for embeddings, Ollama on Windows with an RTX 4090.

Retrieval, MRR and recall@5:

| Mode | direct (22) | paraphrase (8) | multi (6) | all (36) |
|---|---|---|---|---|
| bm25 | 1.00 / 1.00 | 0.45 / 0.31 | 0.83 / 0.83 | 0.85 / 0.82 |
| vector | 0.97 / 1.00 | 0.81 / 0.81 | 0.92 / 0.92 | 0.93 / 0.94 |
| hybrid | 0.98 / 1.00 | 0.66 / 0.81 | 0.92 / 0.92 | 0.90 / 0.94 |
| rerank | 1.00 / 1.00 | 0.89 / 0.88 | 1.00 / 1.00 | 0.98 / 0.97 |

Answers (k=5). For answerable questions the score is "correct according to the judge", for the other
two kinds it is "correctly refused":

| Pipeline, search | direct | paraphrase | multi | unanswerable | near_miss | Seconds per question |
|---|---|---|---|---|---|---|
| basic, hybrid | 1.00 | 0.75 | 1.00 | 1.00 | 0.83 | 0.5 |
| corrective, hybrid | 1.00 | 0.62 | 1.00 | 1.00 | 1.00 | 1.3 |
| basic, rerank | 1.00 | 0.88 | 1.00 | 1.00 | 0.83 | 0.9 |
| corrective, rerank | 0.95 | 0.75 | 1.00 | 1.00 | 1.00 | 1.8 |

What these numbers say:

- **The first golden set hid the differences.** On the 22 direct questions every mode is at or near 1.0.
  The paraphrased questions separate them: BM25 finds little when no words are shared, and it even pulls
  hybrid below plain vector search on MRR.
- **Reranking is the clearest gain**, for about 0.3 s per question, so it is the default. The gain is in the
  order of the sources. In final answers it is small: one more correct answer out of 36 for the basic
  pipeline and none in total for the corrective one.
- **The corrective workflow trades answers for safety.** It never answered an unanswerable question, but
  it refused three answerable ones, for example because it would not accept "nothing works for anybody"
  as "service down for all users". The single near_miss that the basic pipeline "answered" was in fact a
  refusal in its own words. So on this set the workflow is not a clear win, and it stays optional.
  It pays off where a wrong answer is worse than no answer. The goal is a version that does neither: no
  answers without sources, and no refusals when the sources are there.
- **The judge is too lenient.** Reading the multi answers by hand gives 5 of 6 in each configuration
  checked (basic and corrective with hybrid, basic with rerank), not 6 of 6. With hybrid search the answer to q37 leaves out
  the 30-minute response time, because that document was not retrieved. With reranking q40 says 12 replicas
  "could still be added" instead of 2. It also passed q32, where the answer opens with a wrong "No, we
  cannot rewind" and then describes how to do it.
- **Verified citations are not the same as a correct answer.** Citation checks passed in every run,
  including all the wrong answers above. They prove where a claim points, not that it follows.

With 6 to 8 questions in a kind, one question moves its score by 0.13 to 0.17. The grader's prompt was
adjusted once after looking at failures on this same set, which did not change the scores.

## Tests

```bash
python -m pytest -q
```

The tests run without Ollama: they use a deterministic fake embedder and a fake chat model. They
cover chunking, the tokenizer and BM25, RRF fusion, reranking with broken model replies, every path of
the corrective workflow, citation checks, refusal handling, the embedding cache, the metric code, and
the consistency of the data and the golden set. CI runs
them on every push.

## Limitations and next steps

- The golden set is small and was written with the same documents in view, and there is no separate
  held-out set.
- The judge is the same model that wrote the answers, and it missed mistakes (see Results). A stronger
  judge model, or human checks, would be more reliable.
- The grader can accept half of the evidence for a two-part question (q37). Splitting a question into
  parts and grading each one would fix that.
- Not yet done: a switch between Ollama and hosted APIs (Anthropic, Azure OpenAI) with token and cost
  logging, and ticket classification with structured output.

## Project layout

```
ask.py                 command-line interface
rag/chunking.py        heading-aware Markdown chunking
rag/corpus.py          loads runbooks and tickets
rag/bm25.py            tokenizer and BM25
rag/embeddings.py      Ollama embeddings with task prefixes and a cache
rag/retrieval.py       bm25 / vector / hybrid search with RRF, optional reranking
rag/rerank.py          reranking with the chat model
rag/answer.py          prompt, generation, citation check, refusal
rag/workflow.py        corrective workflow: grade, rewrite, search again (LangGraph)
rag/evaluation.py      retrieval and answer metrics, LLM judge
rag/llm.py             Ollama chat and embedding calls
eval/questions.jsonl   golden set
eval/run_eval.py       evaluation script
data/                  fictional runbooks and tickets
tests/                 pytest suite (no Ollama needed)
```

## License

MIT
