"""Article model and loader. Shared by the product (live news) and the benchmark corpus.

Article ids are derived from the URL, since the source data has no id field:
``"a_" + sha256(url)[:16]``. The URL is unique per article in MultiHop-RAG and is the natural
key for live news, so the same article always gets the same id.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import AwareDatetime, BaseModel, ConfigDict, field_validator


def article_id(url: str) -> str:
    """Stable article id from the canonical URL."""
    return "a_" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def to_utc(value: datetime) -> datetime:
    """Timezone-aware datetime in UTC. Naive timestamps are rejected rather than guessed."""
    if value.tzinfo is None:
        raise ValueError(f"published_at has no timezone: {value.isoformat()}")
    return value.astimezone(UTC)


class Article(BaseModel):
    """A news article. ``published_at`` is UTC and serialises as ISO 8601."""

    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    source: str
    published_at: AwareDatetime
    category: str
    url: str
    body: str
    author: str | None = None

    @field_validator("published_at")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        return to_utc(value)


def article_from_record(record: dict[str, object]) -> Article:
    """Build an Article from one raw record (MultiHop-RAG corpus.json shape)."""
    url = str(record["url"])
    return Article.model_validate({**record, "id": article_id(url), "url": url})


def load_articles(path: Path, expected_count: int | None = None) -> list[Article]:
    """Load a JSON list of article records. Fails on duplicate ids or an unexpected count."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a JSON list of articles")
    articles = [article_from_record(r) for r in raw]
    ids = [a.id for a in articles]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate article urls")
    if expected_count is not None and len(articles) != expected_count:
        raise ValueError(f"{path}: expected {expected_count} articles, got {len(articles)}")
    return articles
