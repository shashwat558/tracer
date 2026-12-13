"""MultiHop-RAG queries, gold answers and evidence. Scoring only: never import this from tracer/.

Query ids: the official file has no id field, so ``q{index:04d}-{sha256(query)[:8]}``, where
index is the position in MultiHopRAG.json at the pinned commit. Stable as long as the pinned
file (verified by sha256) does not change. F3 splits depend on these ids.

Evidence links to corpus articles by URL (unique in the corpus); the title is cross-checked.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, field_validator

from benchmark.harness.paths import DATA_DIR, QUERIES_FILE
from tracer.ingest.articles import Article, article_id, to_utc

QuestionType = Literal["inference", "comparison", "temporal", "null"]

EXPECTED_QUERIES = 2556
EXPECTED_TYPE_COUNTS: dict[str, int] = {"inference": 816, "comparison": 856, "temporal": 583, "null": 301}

_RAW_TYPES: dict[str, QuestionType] = {
    "inference_query": "inference",
    "comparison_query": "comparison",
    "temporal_query": "temporal",
    "null_query": "null",
}


class Evidence(BaseModel):
    model_config = ConfigDict(frozen=True)

    title: str
    url: str
    source: str
    category: str
    published_at: AwareDatetime
    author: str | None = None
    fact: str

    @field_validator("published_at")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        return to_utc(value)


class Query(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    query: str
    answer: str
    question_type: QuestionType
    evidence: list[Evidence]


def query_id(index: int, text: str) -> str:
    return f"q{index:04d}-{hashlib.sha256(text.encode('utf-8')).hexdigest()[:8]}"


def query_from_record(index: int, record: dict[str, object]) -> Query:
    raw_type = str(record["question_type"])
    if raw_type not in _RAW_TYPES:
        raise ValueError(f"query {index}: unknown question_type {raw_type!r}")
    text = str(record["query"])
    evidence = record["evidence_list"]
    if not isinstance(evidence, list):
        raise ValueError(f"query {index}: evidence_list is not a list")
    return Query(
        id=query_id(index, text),
        query=text,
        answer=str(record["answer"]),
        question_type=_RAW_TYPES[raw_type],
        evidence=[Evidence.model_validate(e) for e in evidence],
    )


def load_queries(
    path: Path = DATA_DIR / QUERIES_FILE,
    expected_count: int | None = EXPECTED_QUERIES,
    expected_type_counts: dict[str, int] | None = EXPECTED_TYPE_COUNTS,
) -> list[Query]:
    """Load queries; fails loudly on an unexpected total or per-type count."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a JSON list of queries")
    queries = [query_from_record(i, r) for i, r in enumerate(raw)]
    if expected_count is not None and len(queries) != expected_count:
        raise ValueError(f"{path}: expected {expected_count} queries, got {len(queries)}")
    if expected_type_counts is not None:
        counts = type_counts(queries)
        if counts != expected_type_counts:
            raise ValueError(f"{path}: expected type counts {expected_type_counts}, got {counts}")
    return queries


def type_counts(queries: list[Query]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for q in queries:
        counts[q.question_type] = counts.get(q.question_type, 0) + 1
    return counts


def evidence_article_ids(query: Query, articles: list[Article]) -> list[str]:
    """Map a query's evidence to corpus article ids (by URL, title cross-checked). Scoring only."""
    by_id = {a.id: a for a in articles}
    ids: list[str] = []
    for ev in query.evidence:
        aid = article_id(ev.url)
        article = by_id.get(aid)
        if article is None:
            raise KeyError(f"{query.id}: evidence url not in corpus: {ev.url}")
        if article.title != ev.title:
            raise ValueError(f"{query.id}: evidence title mismatch for {ev.url}")
        if aid not in ids:
            ids.append(aid)
    return ids
