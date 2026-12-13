"""BM25, RRF fusion and the hybrid retriever with a tiny fake embedder: no models, no network."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from tracer.ingest.articles import Article
from tracer.ingest.chunk import Chunk
from tracer.retrieve.bm25 import BM25Index, tokenize
from tracer.retrieve.fusion import rrf_fuse
from tracer.retrieve.vector import (
    RetrieverConfig,
    VectorRetriever,
    build_retriever,
    index_text,
    load_or_embed,
)

DIM = 64


class FakeEmbedder:
    """Hashed bag of words: texts sharing words get similar vectors. Counts its calls."""

    name = "fake/bow-64"

    def __init__(self) -> None:
        self.document_calls = 0

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        for tok in tokenize(text):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
        return v

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.document_calls += 1
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, DIM), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class ReverseReranker:
    """Prefers longer texts, so its order differs from the fused order."""

    name = "fake/length"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(len(t)) for t in texts]


def _chunk(aid: str, i: int, text: str) -> Chunk:
    return Chunk(chunk_id=f"{aid}#{i}", article_id=aid, ordinal=i, start=0, end=len(text), text=text)


CHUNKS = [
    _chunk("a1", 0, "The central bank raised interest rates by half a point on Tuesday."),
    _chunk("a1", 1, "Markets fell sharply after the rate decision surprised investors."),
    _chunk("a2", 0, "A new smartphone with a foldable screen was unveiled at the trade show."),
    _chunk("a2", 1, "The phone maker said shipments start in the spring."),
    _chunk("a3", 0, "The football club signed a striker from a rival team for a record fee."),
    _chunk("a3", 1, "Fans celebrated the signing outside the stadium on Sunday evening."),
]


def _retriever(**kwargs: object) -> VectorRetriever:
    return VectorRetriever(chunks=CHUNKS, embedder=FakeEmbedder(), **kwargs)  # type: ignore[arg-type]


# --- RRF -------------------------------------------------------------------------------------------------


def test_rrf_scores_follow_the_formula() -> None:
    fused = dict(rrf_fuse([["a", "b", "c"], ["b", "c", "d"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 62)
    assert fused["d"] == pytest.approx(1 / 63)


def test_rrf_order_rewards_agreement() -> None:
    assert [d for d, _ in rrf_fuse([["a", "b", "c"], ["b", "c", "d"]])] == ["b", "c", "a", "d"]


def test_rrf_ties_are_deterministic() -> None:
    # x and y have identical scores (rank 1 + rank 2); the tie breaks by best rank, then id
    first = rrf_fuse([["y", "x"], ["x", "y"]])
    second = rrf_fuse([["x", "y"], ["y", "x"]])
    assert first == second
    assert [d for d, _ in first] == ["x", "y"]


def test_rrf_weights_and_duplicates() -> None:
    fused = dict(rrf_fuse([["a", "a", "b"], ["b"]], k=0, weights=[1.0, 3.0]))
    assert fused["a"] == pytest.approx(1.0)  # the repeated "a" counts once, at rank 1
    assert fused["b"] == pytest.approx(1 / 3 + 3.0)  # positions are not compacted: "b" is rank 3


def test_rrf_empty_inputs() -> None:
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


@pytest.mark.parametrize(
    "kwargs",
    [{"k": -1}, {"weights": [1.0]}, {"weights": [1.0, -0.5]}],
)
def test_rrf_rejects_bad_arguments(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        rrf_fuse([["a"], ["b"]], **kwargs)  # type: ignore[arg-type]


# --- BM25 ------------------------------------------------------------------------------------------------


def test_tokenize_lowercases_stems_and_drops_stopwords() -> None:
    assert tokenize("The Companies are RUNNING in the U.S. since 2023!") == ["compani", "run", "sinc", "2023"]
    assert tokenize("") == []


def test_bm25_ranks_matching_documents_first() -> None:
    index = BM25Index([c.chunk_id for c in CHUNKS], [c.text for c in CHUNKS])
    hits = index.search("interest rate decision", 3)
    assert {d for d, _ in hits[:2]} == {"a1#0", "a1#1"}
    assert all(score > 0 for _, score in hits)
    assert index.search("cryptocurrency", 5) == []  # no matching term -> nothing


def test_bm25_ties_keep_corpus_order() -> None:
    index = BM25Index(["z", "y", "x"], ["apple pie", "apple pie", "banana"])
    assert [d for d, _ in index.search("apple", 3)] == ["z", "y"]


def test_bm25_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        BM25Index(["a", "a"], ["x", "y"])
    with pytest.raises(ValueError):
        BM25Index(["a"], ["x", "y"])
    with pytest.raises(ValueError):
        BM25Index(["a"], ["x"]).search("x", 0)


# --- hybrid retriever ------------------------------------------------------------------------------------


def test_retrieve_returns_original_chunks_best_first() -> None:
    retriever = _retriever(config=RetrieverConfig(top_k=2))
    got = retriever.retrieve("Why did markets fall after the rate decision?")
    assert len(got) == 2
    assert got[0] is CHUNKS[1]  # same Chunk objects, unchanged
    assert {c.article_id for c in got} == {"a1"}


def test_ranking_is_deterministic() -> None:
    q = "phone shipments in spring"
    runs = [_retriever().search(q, 6) for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]
    assert runs[0][0].chunk.chunk_id == "a2#1"
    assert runs[0][0].bm25_rank == 1 and runs[0][0].dense_rank == 1


def test_search_scores_are_rrf_of_both_lists() -> None:
    retriever = _retriever(config=RetrieverConfig(rrf_k=60))
    for hit in retriever.search("football striker signing", 6):
        expected = sum(1 / (60 + r) for r in (hit.bm25_rank, hit.dense_rank) if r is not None)
        assert hit.score == pytest.approx(expected)


def test_top_k_override() -> None:
    retriever = _retriever(config=RetrieverConfig(top_k=4))
    assert len(retriever.retrieve("rates")) <= 4
    assert len(retriever.retrieve("the club signed a striker", k=1)) == 1
    with pytest.raises(ValueError):
        retriever.retrieve("rates", k=0)


def test_reranker_reorders_fused_candidates() -> None:
    plain = _retriever().search("signing striker club", 6)
    reranked = _retriever(config=RetrieverConfig(rerank=True), reranker=ReverseReranker()).search(
        "signing striker club", 6
    )
    assert {h.chunk.chunk_id for h in reranked} == {h.chunk.chunk_id for h in plain}
    lengths = [len(h.chunk.text) for h in reranked]
    assert lengths == sorted(lengths, reverse=True)


def test_rerank_flag_without_reranker_fails() -> None:
    with pytest.raises(ValueError, match="no reranker"):
        _retriever(config=RetrieverConfig(rerank=True))


def test_bad_config_fails() -> None:
    with pytest.raises(ValueError):
        RetrieverConfig(top_k=0)
    with pytest.raises(ValueError):
        RetrieverConfig(rrf_k=-1)


def test_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VECTOR_TOP_K", "12")
    monkeypatch.setenv("VECTOR_RERANK", "true")
    cfg = RetrieverConfig.from_env()
    assert cfg.top_k == 12 and cfg.rerank and cfg.rrf_k == 60


def test_duplicate_chunk_ids_fail() -> None:
    with pytest.raises(ValueError):
        VectorRetriever(chunks=[CHUNKS[0], CHUNKS[0]], embedder=FakeEmbedder())


# --- corpus build and embedding cache --------------------------------------------------------------------


def _article(n: int, body: str) -> Article:
    return Article(
        id=f"a_{n:016d}",
        title=f"Headline {n}",
        source="Example News",
        published_at=datetime(2023, 10, n + 1, tzinfo=UTC),
        category="business",
        url=f"https://example.com/{n}",
        body=body,
    )


ARTICLES = [
    _article(1, "The central bank raised interest rates.\n\nInflation slowed in September."),
    _article(2, "A smartphone maker unveiled a foldable phone.\n\nShipments start next year."),
]


def test_index_text_has_article_header() -> None:
    chunk = _chunk(ARTICLES[0].id, 0, "Body text.")
    assert index_text(chunk, ARTICLES[0]) == "Headline 1\nExample News, 2023-10-02\n\nBody text."
    assert index_text(chunk, None) == "Body text."


def test_build_retriever_uses_shared_chunker_and_caches_embeddings(tmp_path: Path) -> None:
    emb = FakeEmbedder()
    cfg = RetrieverConfig(rerank=False)
    first = build_retriever(ARTICLES, embedder=emb, config=cfg, cache_dir=tmp_path, min_tokens=0)
    assert [c.chunk_id for c in first.chunks] == [
        f"{ARTICLES[0].id}#0",
        f"{ARTICLES[0].id}#1",
        f"{ARTICLES[1].id}#0",
        f"{ARTICLES[1].id}#1",
    ]
    assert emb.document_calls == 1
    assert len(list((tmp_path / "vector").glob("*.npy"))) == 1

    second = build_retriever(ARTICLES, embedder=emb, config=cfg, cache_dir=tmp_path, min_tokens=0)
    assert emb.document_calls == 1  # served from the cache
    np.testing.assert_array_equal(first.matrix, second.matrix)
    assert second.retrieve("foldable phone", k=1)[0].article_id == ARTICLES[1].id
    assert second.article(second.chunks[0]) == ARTICLES[0]

    # different chunker settings -> different cache key -> embedded again
    build_retriever(ARTICLES, embedder=emb, config=cfg, cache_dir=tmp_path, min_tokens=50)
    assert emb.document_calls == 2


class FlakyEmbedder(FakeEmbedder):
    """Fails on its Nth call to embed_documents, like a build killed halfway."""

    def __init__(self, fail_on: int) -> None:
        super().__init__()
        self.fail_on = fail_on

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if self.document_calls + 1 == self.fail_on:
            self.document_calls += 1
            raise RuntimeError("killed")
        return super().embed_documents(texts)


def test_interrupted_embedding_resumes_from_saved_blocks(tmp_path: Path) -> None:
    ids = [c.chunk_id for c in CHUNKS]
    texts = [c.text for c in CHUNKS]
    chunker = {"chunker": "test"}
    flaky = FlakyEmbedder(fail_on=3)
    with pytest.raises(RuntimeError, match="killed"):
        load_or_embed(flaky, ids, texts, cache_dir=tmp_path, chunker=chunker, block_size=2)
    assert flaky.document_calls == 3  # two blocks saved, the third failed

    resumed = FakeEmbedder()
    matrix = load_or_embed(resumed, ids, texts, cache_dir=tmp_path, chunker=chunker, block_size=2)
    assert resumed.document_calls == 1  # only the missing block
    assert matrix.shape == (len(CHUNKS), DIM)
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, rtol=1e-5)
    assert not list((tmp_path / "vector").glob("*.parts"))  # parts cleaned up after the merge
