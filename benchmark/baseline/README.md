# Vector RAG baseline

The baseline Tracer is compared against: hybrid retrieval (BM25 + dense embeddings, fused with
reciprocal rank fusion, optional cross-encoder reranker) over **the same chunks** the graph system
uses, answered by **the same model and prompt skeleton**. We want this baseline to be strong; a weak
baseline would make the graph system's numbers meaningless.

The engine is in `tracer/retrieve/` (the site's "compare with vector RAG" toggle and
`tracer.pipeline.ask(mode="vector_rag")` call it). This folder only wraps it for the benchmark:

```
uv run python -m benchmark.baseline.vector_rag build            # build/load the index, print stats
uv run python -m benchmark.baseline.vector_rag build --rerank   # same, with the reranker on
```

```python
from tracer.retrieve.vector import build_retriever, default_retriever
chunks = default_retriever().retrieve("question")   # list[Chunk], best first
```

## Choices

| Part | Choice | Why |
|---|---|---|
| Chunks | `tracer.ingest.chunk.chunk_article`, defaults (paragraphs, max 300 / min 50 estimated tokens), 16,045 chunks | identical to the graph system (F4) |
| Indexed text | `"{title}\n{source}, {YYYY-MM-DD}\n\n{chunk text}"` | a contextual header is standard practice for news RAG; the graph system also sees article title, source and date. The returned `Chunk` is unchanged |
| BM25 | own numpy implementation (`tracer/retrieve/bm25.py`), Lucene BM25: `k1=1.2`, `b=0.75`, `idf = ln(1 + (N-df+0.5)/(df+0.5))` | standard defaults; no extra dependency; exposed on its own (`BM25Index`) for E7's fallback |
| Tokenisation | NFKC, lowercase, split on letter/digit runs, drop a fixed English stopword list and single letters (digits kept), Snowball English stemmer (`py_rust_stemmers`) | the usual BM25 preprocessing |
| Dense model (default) | `BAAI/bge-small-en-v1.5` via `fastembed` (ONNX, CPU, 384-dim, ~67 MB) | free, local, strong for its size on MTEB retrieval; no CUDA/torch |
| Query instruction | bge's `"Represent this sentence for searching relevant passages: "` prefix on queries only | what the model authors recommend for short query -> passage retrieval |
| Dense model (option) | `gemini/gemini-embedding-2` (3072-dim, free tier) through `tracer.llm.embed` (cached per text, logged, priced at $0) | set `VECTOR_EMBED_MODEL=gemini/gemini-embedding-2`; not used for the full corpus by default to save free-tier quota |
| Similarity | cosine (unit-normalised vectors, exact dot product over all chunks) | exact search, no ANN approximation error at 16k chunks |
| Candidates | top 50 from BM25 and top 50 from dense (`depth`) | deep enough that fusion can promote chunks either retriever ranks moderately |
| Fusion | RRF, `score = sum 1/(k + rank)`, `k = 60`, equal weights | the constant from Cormack et al. (2009); no tuning on benchmark data |
| Reranker | off by default; `--rerank` / `VECTOR_RERANK=1` reranks the fused top 30 with `Xenova/ms-marco-MiniLM-L-6-v2` (fastembed cross-encoder, CPU) | optional per the ticket; dev100 decides whether it is worth its latency |
| top-k | `8` by default (`VECTOR_TOP_K`, or `k=` per call) | the 4/8/12 sweep on dev100 happens in V3 |
| Determinism | every ranking breaks ties by corpus order (BM25, dense) or best rank then id (RRF) | same input, same output; covered by tests |
| Answering | `tracer.answer.generate.answer_question` (one `ANSWER_MODEL` call, prompt and evidence budget from `tracer/answer/prompt.py`), output `AnswerOutput` `{answer, path, citations, timeline, superseded}` | shared with the graph system; the baseline passes its chunks and an empty path (see `benchmark/README.md`, "Answering") |

Environment knobs: `VECTOR_EMBED_MODEL`, `VECTOR_RERANK_MODEL`, `VECTOR_TOP_K`, `VECTOR_DEPTH`,
`VECTOR_RRF_K`, `VECTOR_RERANK`, `VECTOR_RERANK_DEPTH`, `EMBED_THREADS`.

## Fairness and anti-gaming

- The index is built from `corpus.json` articles only. Nothing in `tracer/retrieve/` reads
  `MultiHopRAG.json`, questions, answers or evidence, and there is no question-template logic.
- All parameters above are textbook defaults chosen before looking at any benchmark result. Only
  top-k (and reranker on/off) is tuned, on dev100, in V3, and logged in `benchmark/tuning_log.md`.
- Latency probes in `build` are article titles, not benchmark queries.

## Caches

- Document embeddings: `data/embed_cache/vector/<model>-<key>.npy` (+ `.json` metadata), where the key
  hashes (embedding model, chunker settings, index format, every chunk id and indexed text). A rebuild
  over an unchanged corpus reads the file instead of re-embedding.
- Model files: `data/embed_cache/models/` (downloaded from HuggingFace on first use).
- API embeddings (`gemini/...`): one file per text under `data/embed_cache/llm/`.

BM25 is rebuilt in memory at load time (a few seconds; no cache needed).
