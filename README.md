# rag-mini

A small, fully local RAG assistant for an IT managed-services team. It answers L1/L2 questions
from **runbooks** and **resolved tickets**, cites its sources, says "I don't know" when the
documents don't cover the question, and comes with an evaluation that measures all of that.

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
question ──────────────────────────────────────────────────────────►├─► RRF fusion ─► top-k chunks
                                                                    │
top-k chunks as numbered sources [1]..[k] ─► LLM ─► answer ─► citation check ─► verified / unverified
```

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
   python ask.py --mode bm25 "What fixed INC-1003?"     # compare bm25 / vector / hybrid
   ```

Settings (environment variables): `RAG_LLM` (chat model, default `qwen3.5:9b`), `RAG_EMBED`
(embedding model, default `nomic-embed-text`), `RAG_EMBED_PREFIXES=0` for embedding models
without task prefixes, `RAG_THINK=0` to turn off a reasoning model's thinking, `OLLAMA_HOST`
for a remote Ollama server.

## Evaluation

`eval/questions.jsonl` holds 28 questions: 22 answerable ones, each with the documents that
contain the answer and a reference answer, and 6 that the documents do not answer (for
example the on-call phone number, which appears nowhere).

```bash
python eval/run_eval.py              # retrieval only: needs just the embedding model
python eval/run_eval.py --answers    # plus answers and an LLM judge
```

Retrieval is measured on the answerable questions, for each mode (bm25, vector, hybrid):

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

First run on 2026-11-29: `qwen3.5:9b` for answers and judging, `nomic-embed-text` for embeddings,
Ollama on Windows with an RTX 4090.

Retrieval (22 answerable questions):

| Mode | recall@1 | recall@3 | recall@5 | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|---|---|---|
| bm25 | 0.77 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| vector | 0.73 | 1.00 | 1.00 | 0.95 | 1.00 | 1.00 | 0.97 |
| hybrid | 0.73 | 1.00 | 1.00 | 0.95 | 1.00 | 1.00 | 0.98 |

Answers (hybrid, k=5): answered 1.00, citations verified 1.00, faithful (judge) 1.00,
correct (judge) 1.00, unanswerable questions refused 1.00 (6 of 6). No answer cited a source it
was not given, and no answer had a sentence without a citation. A full run of 28 questions,
judge calls included, took about 40 seconds (0.3 to 1.9 s per question).

What these numbers say:

- **The golden set is saturated.** With every metric at or near 1.0 it can no longer tell a
  better pipeline from a worse one. The next step is harder questions: paraphrases that share
  no words with the documents, questions that need two documents, and unanswerable questions
  that sit very close to something the documents do cover.
- **Hybrid search does not beat BM25 here.** The questions reuse the documents' vocabulary, so
  keyword search alone ranks the right chunk first. Hybrid costs nothing in quality and should
  pay off once questions are phrased the way users write them.
- **A perfect judge score needs a human check.** The judge is the same model that answered. A
  manual spot check of four answers (q05, q09, q17, q19) found them consistent with the sources.

## Tests

```bash
python -m pytest -q
```

The tests run without Ollama: they use a deterministic fake embedder and a fake chat model. They
cover chunking, the tokenizer and BM25, RRF fusion, citation checks, refusal handling, the
embedding cache, the metric code, and the consistency of the data and the golden set. CI runs
them on every push.

## Limitations and next steps

- The golden set is small and was written by the same author as the documents, so questions
  share a lot of vocabulary with the answers, and the first run saturated it (see Results).
- The judge is the same model that wrote the answers, so it may be lenient with its own
  mistakes. A stronger judge model, or human spot checks, would be more reliable.
- Not yet done: a reranker, a switch between Ollama and hosted APIs (Anthropic, Azure OpenAI)
  with token and cost logging, and ticket classification with structured output.

## Project layout

```
ask.py                 command-line interface
rag/chunking.py        heading-aware Markdown chunking
rag/corpus.py          loads runbooks and tickets
rag/bm25.py            tokenizer and BM25
rag/embeddings.py      Ollama embeddings with task prefixes and a cache
rag/retrieval.py       bm25 / vector / hybrid search with RRF
rag/answer.py          prompt, generation, citation check, refusal
rag/evaluation.py      retrieval and answer metrics, LLM judge
rag/llm.py             Ollama chat and embedding calls
eval/questions.jsonl   golden set
eval/run_eval.py       evaluation script
data/                  fictional runbooks and tickets
tests/                 pytest suite (no Ollama needed)
```

## License

MIT
