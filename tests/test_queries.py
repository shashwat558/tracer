import json
from pathlib import Path

import pytest

from benchmark.harness.queries import evidence_article_ids, load_queries, query_id
from tracer.ingest.articles import article_id, load_articles

FIXTURES = Path(__file__).parent / "fixtures" / "multihop_tiny"
TINY_TYPES = {"comparison": 1, "null": 1}


def _load(path: Path = FIXTURES / "MultiHopRAG.json"):  # type: ignore[no-untyped-def]
    return load_queries(path, expected_count=2, expected_type_counts=TINY_TYPES)


def test_load_queries_typed() -> None:
    first, second = _load()
    assert first.id == query_id(0, "Did Alpha win and Beta launch?")
    assert first.id.startswith("q0000-") and len(first.id) == 14
    assert (first.answer, first.question_type) == ("Yes", "comparison")
    assert [e.url for e in first.evidence] == ["https://a.example/alpha", "https://b.example/beta"]
    assert first.evidence[1].published_at.isoformat() == "2023-11-02T03:00:00+00:00"
    assert (second.question_type, second.evidence) == ("null", [])


def test_evidence_maps_to_article_ids() -> None:
    articles = load_articles(FIXTURES / "corpus.json")
    query = _load()[0]
    assert evidence_article_ids(query, articles) == [
        article_id("https://a.example/alpha"),
        article_id("https://b.example/beta"),
    ]


def test_evidence_missing_from_corpus_fails() -> None:
    articles = load_articles(FIXTURES / "corpus.json")[:1]
    with pytest.raises(KeyError, match="not in corpus"):
        evidence_article_ids(_load()[0], articles)


def test_count_mismatch_fails() -> None:
    with pytest.raises(ValueError, match="expected 2556 queries, got 2"):
        load_queries(FIXTURES / "MultiHopRAG.json")


def test_type_count_mismatch_fails() -> None:
    with pytest.raises(ValueError, match="type counts"):
        load_queries(FIXTURES / "MultiHopRAG.json", expected_count=2, expected_type_counts={"null": 2})


def test_unknown_question_type_fails(tmp_path: Path) -> None:
    records = json.loads((FIXTURES / "MultiHopRAG.json").read_text())
    records[0]["question_type"] = "bogus_query"
    path = tmp_path / "q.json"
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError, match="unknown question_type"):
        load_queries(path, expected_count=None, expected_type_counts=None)
