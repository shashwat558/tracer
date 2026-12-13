# Captain plan: M1 Foundation
staging branch: staging/m1-foundation

## Slice 1 (parallel)
- TRA-2 F1 LLM client wrapper: cache, cost/latency log, spend cap, 429 backoff -> branch captain/tra-2-llm-wrapper
- TRA-3 F2 MultiHop-RAG download script + article/query loaders -> branch captain/tra-3-data-loaders

## Slice 2 (after TRA-3 merged)
- TRA-4 F3 Seeded stratified dev100 + holdout split -> branch captain/tra-4-splits
- TRA-5 F4 Paragraph chunker with article id + offsets -> branch captain/tra-5-chunker

## Moved / excluded tickets and why
- none. Coupling check: F1 = tracer/llm.py + config; F2 = tracer/ingest/articles.py + benchmark/;
  F3 = benchmark/make_splits.py + splits; F4 = tracer/ingest/chunk.py. Only shared files are
  pyproject.toml / uv.lock if deps are added; handled by rebase at merge.
- Linear team has no "In Review" status: merged tickets stay In Progress with a staging-PR comment.
