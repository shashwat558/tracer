import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tracer.ingest.articles import Article, article_id, load_articles

FIXTURE = Path(__file__).parent / "fixtures" / "multihop_tiny" / "corpus.json"


def test_load_articles_typed_and_normalised() -> None:
    articles = load_articles(FIXTURE, expected_count=2)
    first, second = articles
    assert isinstance(first, Article)
    assert first.id == article_id("https://a.example/alpha")
    assert first.id.startswith("a_") and len(first.id) == 18
    assert (first.title, first.source, first.category, first.author) == (
        "Alpha wins",
        "Wire A",
        "sports",
        "Ann",
    )
    # +05:30 offset is normalised to UTC
    assert second.published_at == datetime(2023, 11, 2, 3, 0, tzinfo=UTC)
    assert second.model_dump(mode="json")["published_at"] == "2023-11-02T03:00:00Z"
    assert second.author is None


def test_article_ids_are_stable() -> None:
    assert [a.id for a in load_articles(FIXTURE)] == [a.id for a in load_articles(FIXTURE)]


def test_count_mismatch_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected 609 articles, got 2"):
        load_articles(FIXTURE, expected_count=609)


def test_naive_timestamp_rejected(tmp_path: Path) -> None:
    records = json.loads(FIXTURE.read_text())
    records[0]["published_at"] = "2023-10-01T14:00:29"
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError):
        load_articles(path)


def test_duplicate_urls_rejected(tmp_path: Path) -> None:
    records = json.loads(FIXTURE.read_text())
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps([records[0], records[0]]))
    with pytest.raises(ValueError, match="duplicate"):
        load_articles(path)
