# Captain plan: M2 Engine
staging branch: staging/m2-engine (from main fdc222c)

## Slice 1 (parallel)
- TRA-6 E1 SelfGraph LLM extraction into HydraDB -> captain/tra-6-extract
- TRA-7 E4 Vector RAG baseline (BM25 + dense + RRF) -> captain/tra-7-vector-baseline
- TRA-8 E5 Question planner -> captain/tra-8-planner
## Slice 2
- TRA-9 E2 Entity resolution + audit (needs E1) -> captain/tra-9-resolve
## Slice 3 (parallel)
- TRA-10 E3 Graph stats + `make graph` rebuild (needs E2) -> captain/tra-10-graph-build
- TRA-11 E6 Seeding + traversal (needs E2, E5) -> captain/tra-11-traverse
## Slice 4
- TRA-12 E7 Answer module + `tracer.pipeline.ask` (needs E4, E6) -> captain/tra-12-answer

## Coupling notes
- E1 and E4 both touch `tracer/llm.py`: E1 adds QuotaExhausted, E4 adds an embedding helper. Each keeps its change local, and whichever merges second rebases.
- E4's retriever lives in `tracer/retrieve/vector.py` (with `benchmark/baseline/` wrapping it), because `tracer.pipeline.ask(mode="vector_rag")` and the E7 BM25 fallback need it and `tracer/` must not import `benchmark/`.
- E4 may add an embedding dependency (`pyproject.toml`/`uv.lock`); nobody else in slice 1 changes dependencies.
- The workers share one local HydraDB (one write lease). Only E1 writes the graph in slice 1, in its own namespace.
- The workers share caches by symlinking `data/{multihop_rag,llm_cache,extract_cache,embed_cache}` from the main checkout.
