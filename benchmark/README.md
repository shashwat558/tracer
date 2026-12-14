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
