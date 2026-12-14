"""Vector RAG baseline for the benchmark: a thin wrapper over `tracer.retrieve.vector`.

    uv run python -m benchmark.baseline.vector_rag build   # build/load the index, print stats

Choices and their reasons are in benchmark/baseline/README.md.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from benchmark.harness.corpus import load_corpus
from tracer.answer.generate import answer_question
from tracer.answer.prompt import AnswerOutput, EvidenceBlock, EvidenceItem
from tracer.pipeline import chunk_evidence
from tracer.retrieve.vector import RetrieverConfig, VectorRetriever, build_retriever


def evidence_for(retriever: VectorRetriever, question: str, k: int | None = None) -> list[EvidenceItem]:
    return chunk_evidence(retriever.retrieve(question, k), retriever.articles)


def answer(question: str, retriever: VectorRetriever, *, k: int | None = None) -> AnswerOutput:
    """Retrieve, then answer through the shared answer module (same ANSWER_MODEL, prompt skeleton, output
    parsing, evidence budget and null rule as the graph modes) with the chunks and an empty path.

    The benchmark normally calls ``tracer.pipeline.ask(question, mode="vector_rag")``, which does the
    same with the default retriever; this entry point takes any retriever (e.g. for a top-k sweep).
    """
    block = EvidenceBlock(passages=evidence_for(retriever, question, k), paths=[])
    return answer_question(question, block).output


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def build(embed_model: str | None, rerank: bool, probes: int) -> dict[str, object]:
    """Build (or load) the index over the corpus and measure build time and p50 query latency.

    Latency probes are article titles from the corpus, never benchmark queries.
    """
    articles = load_corpus()
    start = time.perf_counter()
    retriever = build_retriever(articles, embed_model=embed_model, config=RetrieverConfig(rerank=rerank))
    build_s = time.perf_counter() - start
    probe_texts = [a.title for a in articles[:: max(1, len(articles) // probes)]][:probes]
    retriever.retrieve(probe_texts[0])  # warm-up: loads the query model
    latencies = []
    for text in probe_texts:
        t0 = time.perf_counter()
        retriever.retrieve(text)
        latencies.append((time.perf_counter() - t0) * 1000)
    cache = retriever.cache_dir / "vector" if retriever.cache_dir else None
    return {
        "embed_model": retriever.embedder.name,
        "reranker": retriever.reranker.name if retriever.reranker else None,
        "articles": len(articles),
        "chunks": len(retriever.chunks),
        "dim": int(retriever.matrix.shape[1]),
        "build_seconds": round(build_s, 2),
        "vector_cache_bytes": _dir_size(cache) if cache else 0,
        "matrix_bytes": int(retriever.matrix.nbytes),
        "query_p50_ms": round(statistics.median(latencies), 2),
        "probes": len(latencies),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build or load the index and print stats")
    b.add_argument("--embed-model", default=None)
    b.add_argument("--rerank", action="store_true")
    b.add_argument("--probes", type=int, default=50)
    args = parser.parse_args()
    if args.cmd == "build":
        print(json.dumps(build(args.embed_model, args.rerank, args.probes), indent=2))


if __name__ == "__main__":
    main()
