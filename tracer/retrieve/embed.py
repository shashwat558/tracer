"""Text embedders and the optional cross-encoder reranker for dense retrieval.

- Default: a local ONNX model through ``fastembed`` (``BAAI/bge-small-en-v1.5``, 384-dim, CPU, free).
- ``gemini/...`` names (e.g. ``gemini/gemini-embedding-2``) go through :func:`tracer.llm.embed`, so they
  are cached, logged and priced like every other model call.

Models download from HuggingFace into ``data/embed_cache/models/`` on first use.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from tracer import llm

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
LITELLM_PREFIXES = ("gemini/",)
# Query instructions recommended by the model authors for short-query -> passage retrieval.
QUERY_PREFIX = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


def model_cache_dir() -> Path:
    return llm.data_dir() / "embed_cache" / "models"


class Embedder(Protocol):
    """Turns documents and queries into vectors (rows of a float32 matrix)."""

    name: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    """Scores `(query, text)` pairs; higher is more relevant."""

    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


def _threads() -> int | None:
    value = os.environ.get("EMBED_THREADS")
    return int(value) if value else None


class FastEmbedEmbedder:
    """A local ONNX embedding model (CPU)."""

    def __init__(self, name: str = DEFAULT_EMBED_MODEL, *, batch_size: int = 64) -> None:
        self.name = name
        self.batch_size = batch_size
        self.query_prefix = QUERY_PREFIX.get(name, "")
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(self.name, cache_dir=str(model_cache_dir()), threads=_threads())
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        vectors = list(self._load().embed(list(texts), batch_size=self.batch_size))
        return np.asarray(vectors, dtype=np.float32).reshape(len(vectors), -1)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(next(iter(self._load().embed([self.query_prefix + text]))), dtype=np.float32)


class LiteLLMEmbedder:
    """An API embedding model through :func:`tracer.llm.embed` (cached on disk, logged, priced)."""

    def __init__(self, name: str, **params: Any) -> None:
        self.name = name
        self.params = params

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        vectors = llm.embed(list(texts), model=self.name, **self.params)
        return np.asarray(vectors, dtype=np.float32).reshape(len(vectors), -1)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(llm.embed([text], model=self.name, **self.params)[0], dtype=np.float32)


class FastEmbedReranker:
    """A local ONNX cross-encoder (CPU)."""

    def __init__(self, name: str = DEFAULT_RERANK_MODEL, *, batch_size: int = 32) -> None:
        self.name = name
        self.batch_size = batch_size
        self._model: Any = None

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(self.name, cache_dir=str(model_cache_dir()), threads=_threads())
        return [float(s) for s in self._model.rerank(query, list(texts), batch_size=self.batch_size)]


def make_embedder(name: str | None = None) -> Embedder:
    """`gemini/...` -> :class:`LiteLLMEmbedder`; anything else is a fastembed model name."""
    name = name or os.environ.get("VECTOR_EMBED_MODEL") or DEFAULT_EMBED_MODEL
    if name.startswith(LITELLM_PREFIXES):
        return LiteLLMEmbedder(name)
    return FastEmbedEmbedder(name)


def make_reranker(name: str | None = None) -> Reranker:
    return FastEmbedReranker(name or os.environ.get("VECTOR_RERANK_MODEL") or DEFAULT_RERANK_MODEL)
