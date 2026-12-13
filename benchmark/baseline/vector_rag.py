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
from tracer import llm
from tracer.answer.prompt import AnswerOutput, EvidenceItem, build_answer_prompt
from tracer.retrieve.vector import RetrieverConfig, VectorRetriever, build_retriever


def evidence_for(retriever: VectorRetriever, question: str, k: int | None = None) -> list[EvidenceItem]:
    items = []
    for n, chunk in enumerate(retriever.retrieve(question, k), start=1):
        article = retriever.article(chunk)
        items.append(
            EvidenceItem(
                id=f"E{n}",
                text=chunk.text,
                ref=chunk.chunk_id,
                title=article.title if article else None,
                source=article.source if article else None,
                published_at=article.published_at if article else None,
            )
        )
    return items


def answer(question: str, retriever: VectorRetriever, *, k: int | None = None) -> AnswerOutput:
    """Retrieve, then answer with ANSWER_MODEL and the shared prompt skeleton (through tracer.llm)."""
    system, user = build_answer_prompt(question, evidence_for(retriever, question, k))
    return llm.complete_json(user, AnswerOutput, purpose="answer", system=system)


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
