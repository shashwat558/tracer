"""Benchmark corpus: the 609 MultiHop-RAG articles, loaded with the product's Article model."""

from __future__ import annotations

from pathlib import Path

from benchmark.harness.paths import CORPUS_FILE, DATA_DIR
from tracer.ingest.articles import Article, load_articles

EXPECTED_ARTICLES = 609


def load_corpus(
    path: Path = DATA_DIR / CORPUS_FILE, expected_count: int = EXPECTED_ARTICLES
) -> list[Article]:
    return load_articles(path, expected_count=expected_count)
