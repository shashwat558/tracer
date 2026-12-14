"""Vector RAG baseline retriever: BM25 + dense embeddings, fused with reciprocal rank fusion.

It indexes the same paragraph chunks as the graph system (:func:`tracer.ingest.chunk.chunk_article`) and
returns them unchanged from :meth:`VectorRetriever.retrieve`. Pipeline for one question:

1. BM25 top ``depth`` and dense (cosine) top ``depth`` over all chunks.
2. Reciprocal rank fusion of the two lists with constant ``rrf_k``.
3. Optionally, a cross-encoder reranks the fused top ``rerank_depth`` (off by default).
4. The top ``top_k`` chunks.

Each chunk is indexed (for BM25, dense and the reranker) as a short header (article title, source and
date) above the chunk text; see :func:`index_text`. Document embeddings are cached in
``data/embed_cache/vector/`` keyed by (embedding model, chunker settings, hash of the indexed texts), so
rebuilding the index for an unchanged corpus costs nothing. The retriever never sees queries or answers
from any benchmark: it is built from articles only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from tracer import llm
from tracer.ingest.articles import Article, load_articles
from tracer.ingest.chunk import DEFAULT_MAX_TOKENS, DEFAULT_MIN_TOKENS, Chunk, chunk_article
from tracer.retrieve.bm25 import BM25Index
from tracer.retrieve.embed import Embedder, Reranker, make_embedder, make_reranker
from tracer.retrieve.fusion import DEFAULT_RRF_K, rrf_fuse

INDEX_FORMAT = 1  # bump when index_text() or the cache layout changes
DEFAULT_TOP_K = 8
DEFAULT_DEPTH = 50
DEFAULT_RERANK_DEPTH = 30
EMBED_BLOCK = 1024  # texts per resumable embedding block


def _env_bool(name: str) -> bool | None:
    value = os.environ.get(name)
    return None if value is None or value == "" else value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class RetrieverConfig:
    top_k: int = DEFAULT_TOP_K
    depth: int = DEFAULT_DEPTH  # candidates taken from each of BM25 and dense before fusion
    rrf_k: int = DEFAULT_RRF_K
    rerank: bool = False
    rerank_depth: int = DEFAULT_RERANK_DEPTH

    def __post_init__(self) -> None:
        if min(self.top_k, self.depth, self.rerank_depth) < 1:
            raise ValueError(f"top_k, depth and rerank_depth must be >= 1: {self}")
        if self.rrf_k < 0:
            raise ValueError(f"rrf_k must be >= 0, got {self.rrf_k}")

    @classmethod
    def from_env(cls) -> RetrieverConfig:
        """Defaults overridden by VECTOR_TOP_K, VECTOR_DEPTH, VECTOR_RRF_K, VECTOR_RERANK(_DEPTH)."""
        ints = {
            "top_k": "VECTOR_TOP_K",
            "depth": "VECTOR_DEPTH",
            "rrf_k": "VECTOR_RRF_K",
            "rerank_depth": "VECTOR_RERANK_DEPTH",
        }
        kwargs: dict[str, Any] = {k: int(os.environ[v]) for k, v in ints.items() if os.environ.get(v)}
        if (rerank := _env_bool("VECTOR_RERANK")) is not None:
            kwargs["rerank"] = rerank
        return cls(**kwargs)


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float  # RRF score, or the reranker score when reranking is on
    bm25_rank: int | None  # 1-based rank in the BM25 candidate list, None if not in it
    dense_rank: int | None


def index_text(chunk: Chunk, article: Article | None) -> str:
    """The text indexed for a chunk: title, source and date header, then the chunk text."""
    if article is None:
        return chunk.text
    return f"{article.title}\n{article.source}, {article.published_at:%Y-%m-%d}\n\n{chunk.text}"


def corpus_hash(ids: Sequence[str], texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for i, t in zip(ids, texts, strict=True):
        h.update(i.encode())
        h.update(b"\0")
        h.update(t.encode())
        h.update(b"\0")
    return h.hexdigest()


def embedding_cache_key(
    model: str, chunker: Mapping[str, Any], ids: Sequence[str], texts: Sequence[str]
) -> str:
    blob = json.dumps(
        {"format": INDEX_FORMAT, "model": model, "chunker": dict(chunker), "corpus": corpus_hash(ids, texts)},
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def default_cache_dir() -> Path:
    return llm.data_dir() / "embed_cache"


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return (matrix / np.where(norms == 0, 1, norms)).astype(np.float32)


def _save_npy(path: Path, matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".npy")
    try:
        with os.fdopen(fd, "wb") as f:
            np.save(f, matrix)
        os.replace(tmp, path)  # atomic: a killed build never leaves a half-written file
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_or_embed(
    embedder: Embedder,
    ids: Sequence[str],
    texts: Sequence[str],
    *,
    cache_dir: Path | None,
    chunker: Mapping[str, Any],
    block_size: int = EMBED_BLOCK,
) -> np.ndarray:
    """Unit-normalised document embeddings, read from or written to the on-disk cache.

    Embeds in blocks of `block_size` texts and saves each block as it finishes, so a build that is
    killed resumes where it stopped. The blocks are merged into one file at the end.
    """
    if cache_dir is None:
        return _embed(embedder, list(texts), len(ids))
    key = embedding_cache_key(embedder.name, chunker, ids, texts)
    path = cache_dir / "vector" / f"{_slug(embedder.name)}-{key[:16]}.npy"
    if path.exists():
        matrix = np.load(path)
        if matrix.shape[0] == len(ids):
            return np.asarray(matrix, dtype=np.float32)
    parts_dir = path.with_suffix(".parts")
    start = time.perf_counter()
    blocks = []
    for n, lo in enumerate(range(0, len(texts), block_size)):
        part = parts_dir / f"{n:05d}.npy"
        hi = min(lo + block_size, len(texts))
        if part.exists() and (block := np.load(part)).shape[0] == hi - lo:
            blocks.append(block)
            continue
        block = _embed(embedder, list(texts[lo:hi]), hi - lo)
        _save_npy(part, block)
        blocks.append(block)
    matrix = np.concatenate(blocks).astype(np.float32) if blocks else np.zeros((0, 0), np.float32)
    _save_npy(path, matrix)
    meta = {
        "model": embedder.name,
        "chunker": dict(chunker),
        "format": INDEX_FORMAT,
        "chunks": len(ids),
        "dim": int(matrix.shape[1]) if matrix.ndim == 2 else 0,
        "embed_seconds_this_run": round(time.perf_counter() - start, 2),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    shutil.rmtree(parts_dir, ignore_errors=True)
    return matrix


def _embed(embedder: Embedder, texts: list[str], expected: int) -> np.ndarray:
    matrix = _normalise(embedder.embed_documents(texts)) if texts else np.zeros((0, 0), np.float32)
    if matrix.shape[0] != expected:
        raise ValueError(f"embedder returned {matrix.shape[0]} vectors for {expected} texts")
    return matrix


@dataclass
class VectorRetriever:
    """Hybrid BM25 + dense retriever over a fixed list of chunks."""

    chunks: Sequence[Chunk]
    embedder: Embedder
    config: RetrieverConfig = field(default_factory=RetrieverConfig)
    articles: Mapping[str, Article] = field(default_factory=dict)
    reranker: Reranker | None = None
    cache_dir: Path | None = None
    chunker: Mapping[str, Any] = field(default_factory=lambda: {"chunker": "custom"})

    def __post_init__(self) -> None:
        if self.config.rerank and self.reranker is None:
            raise ValueError("config.rerank is on but no reranker was given")
        self.chunks = list(self.chunks)
        self.ids = [c.chunk_id for c in self.chunks]
        self._by_id = dict(zip(self.ids, self.chunks, strict=True))
        if len(self._by_id) != len(self.ids):
            raise ValueError("duplicate chunk ids")
        self.texts = [index_text(c, self.articles.get(c.article_id)) for c in self.chunks]
        self.bm25 = BM25Index(self.ids, self.texts)
        self.matrix = load_or_embed(
            self.embedder, self.ids, self.texts, cache_dir=self.cache_dir, chunker=self.chunker
        )
        self._text_by_id = dict(zip(self.ids, self.texts, strict=True))

    def dense_search(self, question: str, k: int) -> list[tuple[str, float]]:
        """Top `k` `(chunk_id, cosine)` pairs; ties keep corpus order."""
        if not self.ids:
            return []
        query = _normalise(np.asarray(self.embedder.embed_query(question), dtype=np.float32))
        scores = self.matrix @ query
        order = np.lexsort((np.arange(len(scores)), -scores))
        return [(self.ids[i], float(scores[i])) for i in order[:k]]

    def bm25_search(self, question: str, k: int) -> list[tuple[str, float]]:
        return self.bm25.search(question, k)

    def search(self, question: str, k: int | None = None) -> list[ScoredChunk]:
        """Fused (and optionally reranked) top `k` chunks with their scores and per-retriever ranks."""
        k = self.config.top_k if k is None else k
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        cfg = self.config
        sparse = [i for i, _ in self.bm25_search(question, cfg.depth)]
        dense = [i for i, _ in self.dense_search(question, cfg.depth)]
        fused = rrf_fuse([sparse, dense], k=cfg.rrf_k)
        if cfg.rerank and self.reranker is not None and fused:
            pool = fused[: max(cfg.rerank_depth, k)]
            scores = self.reranker.score(question, [self._text_by_id[i] for i, _ in pool])
            order = sorted(range(len(pool)), key=lambda j: (-scores[j], j))
            fused = [(pool[j][0], scores[j]) for j in order]
        sparse_rank = {d: r for r, d in enumerate(sparse, start=1)}
        dense_rank = {d: r for r, d in enumerate(dense, start=1)}
        return [ScoredChunk(self._by_id[d], s, sparse_rank.get(d), dense_rank.get(d)) for d, s in fused[:k]]

    def retrieve(self, question: str, k: int | None = None) -> list[Chunk]:
        """The top `k` (default ``config.top_k``) chunks for `question`, best first."""
        return [s.chunk for s in self.search(question, k)]

    def article(self, chunk: Chunk) -> Article | None:
        return self.articles.get(chunk.article_id)


def corpus_path() -> Path:
    return Path(os.environ.get("TRACER_CORPUS_PATH") or llm.data_dir() / "multihop_rag" / "corpus.json")


def build_retriever(
    articles: Sequence[Article] | None = None,
    *,
    embed_model: str | None = None,
    config: RetrieverConfig | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    min_tokens: int = DEFAULT_MIN_TOKENS,
    cache_dir: Path | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> VectorRetriever:
    """Chunk `articles` (default: the corpus at :func:`corpus_path`) and build a cached retriever."""
    if articles is None:
        articles = load_articles(corpus_path())
    config = config or RetrieverConfig.from_env()
    embedder = embedder or make_embedder(embed_model)
    if config.rerank and reranker is None:
        reranker = make_reranker()
    chunks = [c for a in articles for c in chunk_article(a, max_tokens=max_tokens, min_tokens=min_tokens)]
    return VectorRetriever(
        chunks=chunks,
        embedder=embedder,
        config=config,
        articles={a.id: a for a in articles},
        reranker=reranker,
        cache_dir=cache_dir or default_cache_dir(),
        chunker={"chunker": "paragraph", "max_tokens": max_tokens, "min_tokens": min_tokens},
    )


@lru_cache(maxsize=1)
def default_retriever() -> VectorRetriever:
    """Process-wide retriever over the default corpus (for the site and `tracer.pipeline`)."""
    return build_retriever()
