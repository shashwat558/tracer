"""SelfGraph LLM extraction for one article, cached per article in ``data/extract_cache/<article_id>.json``.

Only SelfGraph's entity and relation passes run. The preference and decision passes do not apply to news
and are switched off with ``llm_tasks`` (``{"enabled": False}``), so they make no LLM call. Every call goes
through :class:`tracer.llm.SelfGraphLLM`, so it is also cached, logged and spend-capped by ``tracer/llm.py``.

The per-article cache holds the raw :class:`selfgraph.Extraction` (entities and relations by id, with
evidence naming the SelfGraph chunk each came from) plus the chunk spans it was extracted from. It is
keyed on (article text hash, model, prompt version): a change to any of them re-extracts, anything else
is free. Turning the cached extraction into graph facts is :mod:`tracer.graph.facts`, which is pure and
cheap, so it can change without paying for extraction again.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict
from selfgraph import Extraction, ExtractionError, ExtractionInstructions, LLMExtractor, ParsedDocument
from selfgraph.extraction import chunk_text
from selfgraph.ids import normalize_source_text

from tracer.ingest.articles import Article
from tracer.llm import QuotaExhausted, SelfGraphLLM, data_dir, resolve_model

T = TypeVar("T", bound=BaseModel)

# Bump when the instructions below change meaning. The cache key also hashes the rendered prompts, so a
# SelfGraph upgrade that changes its built-in templates re-extracts too.
PROMPT_VERSION = "news-v1"

ENTITY_TYPES = ("Person", "Org", "Product", "Event", "Location", "Other")

# Generic news extraction guidance. Never phrase these around benchmark questions.
INSTRUCTIONS = ExtractionInstructions(
    entities=(
        "The text is a news article. Use exactly one of these entity types: "
        "Person (a named individual), Org (a company, government body, agency, team, party, publisher or "
        "other organisation), Product (a named product, service, app, device, model or brand offering), "
        "Event (a named or clearly dated happening such as a launch, deal, trial, election, match or "
        "conference), Location (a country, city, region, venue or address), Other (anything else worth "
        "keeping, such as a law, a programme, a creative work or a concept). Use the fullest name the "
        "article gives as `name`, and put shorter forms, tickers and abbreviations in `aliases`. Skip "
        "generic nouns, pronouns, bare numbers and dates."
    ),
    relations=(
        "The text is a news article. Extract the facts it reports between named entities: who did what "
        "to whom, roles and affiliations, ownership, deals, launches, statements, rulings, results and "
        "locations. Use short SCREAMING_SNAKE_CASE verb types (e.g. ACQUIRED, CEO_OF, SUED, LAUNCHED, "
        "ANNOUNCED, CRITICISED, LOCATED_IN). Set `event_time` (ISO 8601: YYYY, YYYY-MM or YYYY-MM-DD) only "
        "when the text states when the fact happened or held; otherwise leave it null. For every relation, "
        'set `properties` to {"quote": "<the shortest span of the text that states it, copied exactly>"}.'
    ),
)

# Preferences and decisions are agent-memory concepts, not news facts: switched off, so no LLM call.
LLM_TASKS: dict[str, Any] = {"preferences": {"enabled": False}, "decisions": {"enabled": False}}


class ExtractionFailed(RuntimeError):
    """Some extraction calls for an article failed; nothing was cached, so the next run retries it."""


class ChunkSpan(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int
    start: int
    end: int


class ExtractRecord(BaseModel):
    """One article's cached extraction (the JSON file in data/extract_cache)."""

    article_id: str
    key: str
    text_hash: str
    model: str
    prompt_version: str
    chunks: list[ChunkSpan]
    extraction: dict[str, Any]
    warnings: list[str] = []
    created_at: str

    def facts(self) -> Extraction:
        return Extraction.model_validate(self.extraction)


# --- text, prompt version, cache key ----------------------------------------------------------------------


def article_text(article: Article) -> str:
    """The text SelfGraph stores for the article (CRLF/CR to LF, no BOM), so chunk ids and offsets match."""
    return normalize_source_text(article.body)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_extractor(llm: Any, source_id: str | None = None) -> LLMExtractor:
    return LLMExtractor(llm, instructions=INSTRUCTIONS, llm_tasks=LLM_TASKS, source_id=source_id)  # type: ignore[arg-type]


class _NoLLM:
    async def generate(self, *, system: str, user: str, output: type[T]) -> T:  # pragma: no cover
        raise AssertionError("prompt_version() never calls the model")


def prompt_version() -> str:
    """PROMPT_VERSION plus a digest of the rendered entity/relation prompts (instructions included)."""
    settings = make_extractor(_NoLLM()).settings()
    prompts = {kind: s["prompts"] for kind, s in settings.items() if s is not None}
    digest = hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()[:12]
    return f"{PROMPT_VERSION}+{digest}"


def extract_cache_key(text_sha: str, model: str, prompt_ver: str) -> str:
    blob = json.dumps({"text": text_sha, "model": model, "prompt": prompt_ver}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def cache_dir() -> Path:
    return data_dir() / "extract_cache"


def cache_path(article_id: str) -> Path:
    return cache_dir() / f"{article_id}.json"


def load_cached(article: Article, *, model: str, prompt_ver: str) -> ExtractRecord | None:
    """The cached record if it matches this article's text, the model and the prompt version, else None."""
    try:
        record = ExtractRecord.model_validate_json(cache_path(article.id).read_text())
    except (FileNotFoundError, ValueError):
        return None
    key = extract_cache_key(text_hash(article_text(article)), model, prompt_ver)
    return record if record.key == key else None


def _write_atomic(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(body)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_cached(record: ExtractRecord) -> None:
    _write_atomic(cache_path(record.article_id), record.model_dump_json(indent=1))


# --- extraction ------------------------------------------------------------------------------------------


class _QuotaGuard:
    """LLM client wrapper that remembers a QuotaExhausted.

    SelfGraph turns any client exception into a per-chunk `extraction_partial_failure` warning, so a quota
    error would otherwise be swallowed. We re-raise it after the extraction returns.
    """

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.quota: QuotaExhausted | None = None

    async def generate(self, *, system: str, user: str, output: type[T]) -> T:
        if self.quota is not None:  # don't send the rest of this article's calls
            raise self.quota
        try:
            result: T = await self.inner.generate(system=system, user=user, output=output)
            return result
        except QuotaExhausted as exc:
            self.quota = exc
            raise


async def extract_article(
    article: Article,
    *,
    model: str | None = None,
    llm: Any | None = None,
    prompt_ver: str | None = None,
    run_id: str | None = None,
) -> tuple[ExtractRecord, bool]:
    """Return (record, from_cache). Runs SelfGraph's entity + relation passes only on a cache miss.

    Raises QuotaExhausted (nothing cached for this article) and ExtractionFailed (some or all calls
    failed, including SelfGraph's ExtractionError; nothing cached, so the next run retries).
    """
    name = resolve_model(model, "extract")
    prompt_ver = prompt_ver or prompt_version()
    if (hit := load_cached(article, model=name, prompt_ver=prompt_ver)) is not None:
        return hit, True

    text = article_text(article)
    guard = _QuotaGuard(llm if llm is not None else SelfGraphLLM(model=name, run_id=run_id))
    extractor = make_extractor(guard, source_id=article.id)
    try:
        facts = await extractor.extract(ParsedDocument(text=text, media_type="text/plain", metadata={}))
    except Exception as exc:
        if guard.quota is not None:
            raise guard.quota from None
        if isinstance(exc, ExtractionError):  # e.g. every call failed: this article only, never the build
            raise ExtractionFailed(f"{article.id}: {exc}") from exc
        raise
    if guard.quota is not None:
        raise guard.quota
    raw = extractor.pop_warnings()
    warnings = [w.message for w in raw]
    # A failed LLM call is an `extraction_partial_failure` warning whose message starts
    # "<pass> extraction failed on chunk N" (selfgraph/extraction/extractor.py, LLMExtractor.extract, inner
    # `run`). The same code also marks dropped items (e.g. a name over six words), which are not failures,
    # so match the code and the message.
    failed = [
        w.message
        for w in raw
        if w.code == "extraction_partial_failure" and "extraction failed on chunk" in w.message
    ]
    if failed:
        raise ExtractionFailed(f"{article.id}: {len(failed)} extraction call(s) failed; first: {failed[0]}")

    sha = text_hash(text)
    record = ExtractRecord(
        article_id=article.id,
        key=extract_cache_key(sha, name, prompt_ver),
        text_hash=sha,
        model=name,
        prompt_version=prompt_ver,
        chunks=[ChunkSpan(index=c.index, start=c.start_offset, end=c.end_offset) for c in chunk_text(text)],
        extraction=facts.model_dump(mode="json", exclude_none=True),
        warnings=warnings,
        created_at=datetime.now(UTC).isoformat(),
    )
    save_cached(record)
    return record, False
