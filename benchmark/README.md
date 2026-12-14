# Benchmark

Tracer is evaluated on [MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG) (2,556 queries over
609 news articles). Run `make data` to download it into `data/multihop_rag/` (gitignored, hash-checked).

## Splits

MultiHop-RAG is evaluation-only and has no official test split, so we make our own:

- `splits/dev100.json`: 100 query ids, stratified by `question_type` in proportion to the full set.
- `splits/holdout.json`: the other 2,456 ids.

`make splits` (`benchmark/make_splits.py`) regenerates them byte-for-byte from a fixed seed. Both files
record the seed, per-type counts and the sha256 of `MultiHopRAG.json`. They hold ids only, never
query text or answers. The committed files are the source of truth.

Protocol: we iterate only on dev100, freeze the config, then report the holdout as the headline
number.

## Graph build (`make graph`)

`make graph` rebuilds the graph from `data/extract_cache/` and makes **no LLM calls** by default
(`tracer/graph/build.py`, docstring for the details):

```
make graph NS=tracer-dev FRESH=1     # drop NS first (deletes its data), rebuild, write reports/graph_stats.*
make graph NS=tracer-dev LIMIT=20    # target only the first 20 corpus articles
make graph ALLOW_EXTRACT=1           # extract uncached articles first (spends quota; exit 75 = re-run)
make graph ALLOW_JUDGE=1             # let the entity-resolution judge ask about uncached pairs
```

- **Missing cache entries.** The target set is the articles (all, or `LIMIT=`) that have a current
  cached extraction. The others are listed with counts and skipped, and the stats report them. E2's
  rule still holds: a namespace is only written under a resolution plan built from every article in
  the target set, and that set is exactly the cached articles. When the cache grows, the target set
  and plan change, so rebuild with `FRESH=1` (a build into a namespace built from another article set
  or plan is refused, exit 2). `ALLOW_EXTRACT=1` extracts the missing articles first; on quota it writes
  nothing and exits 75, and the next run resumes from the cache.
- **Judge.** The E2 pair judge only reads its verdict cache (`data/resolve_cache/verdicts.json`). If a
  pair has no cached verdict, the build refuses (exit 2) before any write and says how many calls it
  would need. `ALLOW_JUDGE=1` (or `ALLOW_EXTRACT=1`) lets it call the LLM.
- **Proof of zero calls.** The run's `runs/<run_id>/calls.jsonl` is read back: every line must be a
  cache hit, or there is no file at all. The count is printed and stored in the stats under `build.llm`.
- **Namespace.** `NS` defaults to `SELFGRAPH_NAMESPACE`. `FRESH=1` drops it first, after printing what
  it holds, and only after the cache and judge checks pass. Without `FRESH=1`, a non-empty namespace
  follows E2's stamp rules: the same articles and plan skip every insert, anything else is refused.
- **Stats.** Printed and written to `reports/graph_stats.md` / `.json` (`STATS=prefix` writes them
  elsewhere): articles, entities by type, relations by type (current vs retired versions), MENTIONS,
  average degree and the top 20 entities by degree over current relations, EntityMerge records and the
  merge rules, skipped articles, build time and LLM calls. `uv run python -m tracer.graph.stats
  --namespace NS` prints them for any namespace without building.

## Graph snapshots (`make graph-snapshot`, `make graph-restore`)

```
make graph-snapshot NS=tracer-dev                     # data/snapshots/graph-<date>.jsonl + .meta.json
make graph-restore FILE=data/snapshots/graph-<date>.jsonl NS=tracer-prod
```

The snapshot is SelfGraph's `export_snapshot` (every row, retired versions and passages included), so
deploy restores the graph without paying for extraction again. `graph-restore` refuses a namespace
that holds any data. The `.meta.json` sidecar carries the source namespace's plan stamp and completed
articles; restore writes them as the new namespace's ledger and stamp, so a later `make graph NS=<that
namespace>` behaves as on the original (same articles and plan: nothing to insert). Without the sidecar
the namespace is left unstamped and a resolved build into it is refused rather than guessed. FILE and
OUT paths are relative to the repo root. Snapshots live under `data/` (gitignored).

## Answering (`tracer.pipeline.ask`)

The benchmark and the site call one function, `tracer.pipeline.ask(question, mode)`, with
`mode` = `graph_multihop`, `graph_1hop` or `vector_rag`. It returns an `Answer`: `answer`, `path`
(`[{from, relation, to, article_id, source, date}]`), `citations` (`[{article_id, passage}]`),
`timeline` (`[{date, event, article_id}]`), `superseded`, plus `mode`, `fallback` / `fallback_reason`,
`evidence` (the passages shown), `timings_ms` (`plan`, `retrieve`, `answer`, `total`), `tokens`
(`input`, `output`), `cost_usd` and `llm_calls`.

**Fairness.** All modes answer through `tracer/answer/` with the same `ANSWER_MODEL`, system prompt,
instructions, output schema and parsing (`tracer.llm.complete_json_usage` into `AnswerOutput`), the same
evidence budget (at most 8 passages, 8 graph paths and 3,000 estimated tokens for the whole evidence
block, `tracer/answer/prompt.py`) and the same null rule. Only the evidence block differs: the graph modes
show graph paths and the passages E6 quotes; `vector_rag` shows the retrieved chunks and `Graph paths:
(none)`. The graph modes also make one `PLAN_MODEL` call; `vector_rag` makes none.

**Null answer.** When the evidence does not answer the question, the answer is exactly
`Insufficient information.` The prompt asks for it with a generic "say you don't know" rule (no rule
keyed to question wording). With no evidence at all, no model call is made. Source: the official
MultiHop-RAG repo, commit
[`c1c1287`](https://github.com/yixuantt/MultiHop-RAG/blob/c1c1287aa60a94acf9c4d20c891c9cd611a0f6e8/qa_llama.py#L83-L86),
`qa_llama.py` lines 83-86: *"If the provided information is insufficient to answer the question, respond
'Insufficient Information'."* Its scorer, `qa_evaluate.py` (`has_intersection`), lowercases and compares
whitespace-split words, so the case of "Information" does not matter. Replies that spell the null answer
differently (case, final punctuation) are normalised to the exact string; nothing else about the answer
text is rewritten.

**Fallback (graph modes).** If the graph gives nothing to answer from, the question goes to BM25 over the
corpus passages (E4's chunks and `BM25Index` over the same indexed text, top 8; never the dense
retriever), so a graph mode is a graph system plus a lexical safety net. Reasons: `planner_default`
(the planner's reply was invalid twice), `graph_error` (HydraDB unreadable), `no_seed`, `no_path`,
`empty_evidence` (paths without a quotable passage). Every question appends one line to
`runs/<run_id>/pipeline.jsonl` (mode, question id and hash, fallback and reason, timings, tokens), and
`tracer.pipeline.fallback_stats(run_id)` returns per-mode counts, rate and reasons for V2.

**Invented references.** Citations, timeline entries and superseded facts must name an `article_id` from
the evidence shown, and path hops must match a shown hop; anything else is dropped, counted in
`Answer.dropped` and logged.
