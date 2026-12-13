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
