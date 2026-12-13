"""E1: extraction cache, article -> insert mapping and the build loop, with a mocked LLM and a fake store."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel
from selfgraph import EntitiesOut, RelationsOut

from tracer.graph import extract as ex
from tracer.graph.build import EXIT_QUOTA, Ledger, build, completed_articles, existing_sources, exit_code
from tracer.graph.facts import canonical_type, insert_args
from tracer.ingest.articles import Article
from tracer.llm import QuotaExhausted

T = TypeVar("T", bound=BaseModel)
MODEL = "gemini/gemini-3.5-flash-lite"

BODY = (
    "Jane Doe, chief executive of Acme Corp, said the firm acquired Beta Labs in May 2021.\r\n\r\n"
    "The company is based in Berlin. Its new Widget X ships next year."
)


def _article(i: int = 0, body: str = BODY) -> Article:
    return Article(
        id=f"a_test{i:012d}",
        title=f"Acme buys Beta {i}",
        source="Example Wire",
        published_at=datetime(2023, 11, 27, 8, 0, tzinfo=UTC),
        category="business",
        url=f"https://example.com/{i}",
        body=body,
    )


ENTITIES = {
    "entities": [
        {"type": "Person", "name": "Jane Doe"},
        {"type": "Company", "name": "Acme Corp", "aliases": ["Acme"]},
        {"type": "City", "name": "Berlin"},
        {"type": "Gadget", "name": "Widget X"},
    ]
}
RELATIONS = {
    "relations": [
        {
            "from_entity": "Jane Doe",
            "type": "CEO_OF",
            "to_entity": "Acme Corp",
            "properties": {"quote": "Jane Doe,  chief executive of Acme Corp"},  # spacing differs from text
        },
        {
            "from_entity": "Acme Corp",
            "type": "ACQUIRED",
            "to_entity": "Beta Labs",  # not in the entity pass: SelfGraph types it Thing
            "event_time": "2021-05",
            "properties": {"quote": "acquired Beta Labs in May 2021"},
        },
        {
            "from_entity": "Acme Corp",
            "type": "LOCATED_IN",
            "to_entity": "Berlin",
            "properties": {"quote": "this sentence is not in the article"},
        },
    ]
}


class FakeLLM:
    """SelfGraph LLMClient: scripted replies by output model; records which passes ran."""

    def __init__(self, error: BaseException | None = None) -> None:
        self.calls: list[str] = []
        self.error = error

    async def generate(self, *, system: str, user: str, output: type[T]) -> T:
        self.calls.append(output.__name__)
        if self.error is not None:
            raise self.error
        replies = {EntitiesOut: ENTITIES, RelationsOut: RELATIONS}
        return output.model_validate(replies[output])  # type: ignore[index]


@pytest.fixture(autouse=True)
def data(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    monkeypatch.setenv("TRACER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("EXTRACT_MODEL", MODEL)
    yield tmp_path / "data"


# --- cache key ------------------------------------------------------------------------------------------


def test_cache_key_covers_text_model_and_prompt_version() -> None:
    base = ex.extract_cache_key("h1", MODEL, "v1")
    assert base == ex.extract_cache_key("h1", MODEL, "v1")
    assert len({base, ex.extract_cache_key("h2", MODEL, "v1"), ex.extract_cache_key("h1", "other", "v1"),
                ex.extract_cache_key("h1", MODEL, "v2")}) == 4  # fmt: skip


def test_prompt_version_is_stable_and_tracks_instructions(monkeypatch: pytest.MonkeyPatch) -> None:
    v = ex.prompt_version()
    assert v.startswith(ex.PROMPT_VERSION + "+") and v == ex.prompt_version()
    changed = ex.INSTRUCTIONS.model_copy(update={"entities": "something else"})
    monkeypatch.setattr(ex, "INSTRUCTIONS", changed)
    assert ex.prompt_version() != v


@pytest.mark.asyncio
async def test_extract_runs_entity_and_relation_passes_only_then_hits_cache(data: Path) -> None:
    art, fake = _article(), FakeLLM()
    record, cached = await ex.extract_article(art, llm=fake)
    assert not cached
    assert sorted(set(fake.calls)) == ["EntitiesOut", "RelationsOut"]  # no preference/decision calls
    assert (data / "extract_cache" / f"{art.id}.json").exists()
    assert record.model == MODEL and record.chunks

    again, cached = await ex.extract_article(art, llm=fake)
    assert cached and again == record
    assert len(fake.calls) == 2  # the hit paid nothing


@pytest.mark.asyncio
async def test_cache_misses_on_changed_text_model_or_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    art, fake = _article(), FakeLLM()
    await ex.extract_article(art, llm=fake)
    pv = ex.prompt_version()
    assert ex.load_cached(art, model=MODEL, prompt_ver=pv) is not None
    assert ex.load_cached(art, model="openrouter/x", prompt_ver=pv) is None
    assert ex.load_cached(art, model=MODEL, prompt_ver=pv + "x") is None
    edited = art.model_copy(update={"body": BODY + " More."})
    assert ex.load_cached(edited, model=MODEL, prompt_ver=pv) is None
    _, cached = await ex.extract_article(edited, llm=fake)
    assert not cached and len(fake.calls) == 4


@pytest.mark.asyncio
async def test_failed_calls_are_not_cached(data: Path) -> None:
    art = _article()
    with pytest.raises(Exception, match="extraction failed"):  # every call failed: SelfGraph raises
        await ex.extract_article(art, llm=FakeLLM(RuntimeError("boom")))
    assert not (data / "extract_cache" / f"{art.id}.json").exists()


@pytest.mark.asyncio
async def test_quota_exhausted_propagates_and_caches_nothing(data: Path) -> None:
    art = _article()
    with pytest.raises(QuotaExhausted):
        await ex.extract_article(art, llm=FakeLLM(QuotaExhausted("429 on a per-day quota")))
    assert not (data / "extract_cache" / f"{art.id}.json").exists()


@pytest.mark.asyncio
async def test_partial_failure_raises_extraction_failed() -> None:
    class HalfBroken(FakeLLM):
        async def generate(self, *, system: str, user: str, output: type[T]) -> T:
            if output is RelationsOut:
                raise RuntimeError("bad json")
            return await super().generate(system=system, user=user, output=output)

    with pytest.raises(ex.ExtractionFailed):
        await ex.extract_article(_article(), llm=HalfBroken())
    assert ex.load_cached(_article(), model=MODEL, prompt_ver=ex.prompt_version()) is None


# --- article -> insert mapping ------------------------------------------------------------------------------


def test_canonical_type() -> None:
    assert [canonical_type(t) for t in ("company", "Organization", "city", "PERSON", "Thing", "gadget")] == [
        "Org", "Org", "Location", "Person", "Other", "Other",
    ]  # fmt: skip


@pytest.mark.asyncio
async def test_insert_args_mapping() -> None:
    art = _article()
    record, _ = await ex.extract_article(art, llm=FakeLLM())
    args = insert_args(art, record)

    assert args["source_id"] == art.id
    assert args["event_time"] == "2023-11-27T08:00:00+00:00"
    assert args["metadata"] == {
        "title": art.title, "source": "Example Wire", "url": art.url, "category": "business",
    }  # fmt: skip
    text = args["text"]
    assert "\r" not in text  # stored the way SelfGraph hashes it, so chunk ids match
    facts = args["facts"]
    ents = {e.get("id") or f"{e['type'].lower()}:{e['name']}": e for e in facts["entities"]}
    types = {e["name"]: e["type"] for e in facts["entities"]}
    assert types == {
        art.title: "Article", "Example Wire": "Org", "Jane Doe": "Person", "Acme Corp": "Org",
        "Berlin": "Location", "Widget X": "Other", "Beta Labs": "Other",
    }  # fmt: skip
    assert ents[f"article:{art.id}"]["properties"]["url"] == art.url

    rels = {(r["from_entity"], r["type"], r["to_entity"]): r for r in facts["relations"]}
    ceo = rels[("person:jane-doe", "CEO_OF", "org:acme")]
    assert "quote" not in ceo["properties"]
    ev = ceo["evidence"][0]
    assert (
        text[ev["start_offset"] : ev["end_offset"]] == ev["quote"] == "Jane Doe, chief executive of Acme Corp"
    )
    assert ev["source_id"] == art.id and ev["chunk_id"].startswith("sv:")

    acq = rels[("org:acme", "ACQUIRED", "other:beta-labs")]
    assert acq["event_time"].startswith("2021-05-01")  # the text's own date beats published_at
    assert "event_time" not in ceo  # falls back to insert's event_time (published_at)

    located = rels[("org:acme", "LOCATED_IN", "location:berlin")]
    assert all("quote" not in e for e in located["evidence"])  # an unverifiable quote is dropped
    assert located["evidence"][0]["chunk_id"].startswith("sv:")

    assert (f"article:{art.id}", "PUBLISHED_BY", "org:example-wire") in rels
    mentions = {k[2]: v for k, v in rels.items() if k[1] == "MENTIONS"}
    assert set(mentions) == {"other:widget-x"}  # only entities with no relation of their own
    mev = mentions["other:widget-x"]["evidence"][0]
    assert text[mev["start_offset"] : mev["end_offset"]] == "Widget X"
    assert args["redact"] is False and args["resolver"] == "default"


@pytest.mark.asyncio
async def test_resolve_hook_runs_between_cache_and_insert() -> None:
    art = _article()
    record, _ = await ex.extract_article(art, llm=FakeLLM())
    seen: list[int] = []

    def resolve(extraction: Any) -> Any:
        seen.append(len(extraction.entities))
        for e in extraction.entities:
            if e.name == "Jane Doe":
                e.aliases.append("J. Doe")
        return extraction

    facts = insert_args(art, record, resolve)["facts"]
    assert seen == [5]  # before the Article/publisher entities are added
    assert next(e for e in facts["entities"] if e["name"] == "Jane Doe")["aliases"] == ["J. Doe"]


@pytest.mark.asyncio
async def test_insert_args_rejects_another_articles_record() -> None:
    record, _ = await ex.extract_article(_article(0), llm=FakeLLM())
    with pytest.raises(ValueError, match="not"):
        insert_args(_article(1), record)


# --- build loop -------------------------------------------------------------------------------------------


class FakeGraph:
    """Stands in for SelfGraph: records insert.text calls and checks they never overlap."""

    def __init__(self) -> None:
        self.inserted: list[str] = []
        self.active = 0
        self.insert = self

    async def text(self, **kwargs: Any) -> Any:
        self.active += 1
        assert self.active == 1, "writes must be sequential"
        await asyncio.sleep(0)
        self.inserted.append(kwargs["source_id"])
        self.active -= 1
        return type("R", (), {"warnings": []})()


@pytest.mark.asyncio
async def test_build_extracts_concurrently_and_writes_sequentially() -> None:
    arts = [_article(i) for i in range(6)]
    fake = FakeLLM()

    async def extract(a: Article) -> tuple[ex.ExtractRecord, bool]:
        return await ex.extract_article(a, llm=fake)

    graph = FakeGraph()
    report = await build(arts, graph, extract=extract, concurrency=3, done={arts[0].id})
    assert sorted(graph.inserted) == sorted(a.id for a in arts[1:])
    assert (report.skipped_existing, report.extracted, report.inserted, report.remaining) == (1, 5, 5, 0)

    graph2 = FakeGraph()
    report2 = await build(arts, graph2, extract=extract, concurrency=3)
    assert report2.from_cache == 5 and report2.extracted == 1  # a rebuild re-pays nothing it cached


@pytest.mark.asyncio
async def test_build_stops_on_quota_and_keeps_what_it_has() -> None:
    arts = [_article(i) for i in range(5)]
    fake = FakeLLM()

    async def extract(a: Article) -> tuple[ex.ExtractRecord, bool]:
        if a.id == arts[2].id:
            raise QuotaExhausted("429 asks for a 3600s wait")
        return await ex.extract_article(a, llm=fake)

    graph = FakeGraph()
    report = await build(arts, graph, extract=extract, concurrency=1)
    assert report.quota and "3600" in report.quota
    assert graph.inserted == [arts[0].id, arts[1].id]  # extracted before the quota hit: still written
    assert report.remaining == 3
    for a in arts[:2]:
        assert ex.load_cached(a, model=MODEL, prompt_ver=ex.prompt_version()) is not None


@pytest.mark.asyncio
async def test_existing_sources_strips_selfgraph_prefix() -> None:
    class Rows:
        rows = [{"sid": "source:a_1"}, {"sid": "source:a_2"}, {"sid": None}]

    class G:
        async def run_cypher(self, query: str, params: dict[str, Any]) -> Rows:
            assert params == {"ns": "ns1"} and "s.ns = $ns" in query
            return Rows()

    assert await existing_sources(G(), "ns1") == {"a_1", "a_2"}


@pytest.mark.asyncio
async def test_build_writes_in_input_order_whatever_finishes_first() -> None:
    arts = [_article(i) for i in range(4)]
    fake = FakeLLM()
    delays = {arts[0].id: 0.03, arts[1].id: 0.0, arts[2].id: 0.02, arts[3].id: 0.0}

    async def extract(a: Article) -> tuple[ex.ExtractRecord, bool]:
        await asyncio.sleep(delays[a.id])
        return await ex.extract_article(a, llm=fake)

    graph = FakeGraph()
    await build(arts, graph, extract=extract, concurrency=4)
    assert graph.inserted == [a.id for a in arts]


@pytest.mark.asyncio
async def test_half_written_article_is_inserted_again(tmp_path: Path) -> None:
    """A Source without a completion marker (insert failed midway) is not treated as done."""
    arts = [_article(i) for i in range(3)]
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.mark(arts[0].id)
    ledger.mark(arts[2].id)  # stale: arts[2] has no Source (its namespace was dropped)

    class Rows:
        rows = [{"sid": f"source:{arts[0].id}"}, {"sid": f"source:{arts[1].id}"}]  # arts[1]: half-written

    graph = FakeGraph()

    async def run_cypher(query: str, params: dict[str, Any]) -> Rows:
        return Rows()

    graph.run_cypher = run_cypher  # type: ignore[attr-defined]
    done, half = await completed_articles(graph, "ns", ledger)
    assert (done, half) == ({arts[0].id}, {arts[1].id})
    assert ledger.done() == {arts[0].id}  # the stale marker was pruned

    fake = FakeLLM()

    async def extract(a: Article) -> tuple[ex.ExtractRecord, bool]:
        return await ex.extract_article(a, llm=fake)

    report = await build(arts, graph, extract=extract, done=done, on_inserted=ledger.mark)
    assert graph.inserted == [arts[1].id, arts[2].id]
    assert report.skipped_existing == 1 and report.remaining == 0
    assert {arts[1].id, arts[2].id} <= ledger.done()


@pytest.mark.asyncio
async def test_marker_is_written_only_after_insert_returns(tmp_path: Path) -> None:
    arts = [_article(0)]
    ledger = Ledger(tmp_path / "ledger.jsonl")

    class Failing(FakeGraph):
        async def text(self, **kwargs: Any) -> Any:
            raise RuntimeError("connection lost mid-insert")

    async def extract(a: Article) -> tuple[ex.ExtractRecord, bool]:
        return await ex.extract_article(a, llm=FakeLLM())

    with pytest.raises(RuntimeError):
        await build(arts, Failing(), extract=extract, on_inserted=ledger.mark)
    assert ledger.done() == set()


@pytest.mark.asyncio
async def test_one_article_failing_every_call_does_not_abort_the_build() -> None:
    arts = [_article(i) for i in range(3)]
    good, bad = FakeLLM(), FakeLLM(RuntimeError("boom"))

    async def extract(a: Article) -> tuple[ex.ExtractRecord, bool]:
        return await ex.extract_article(a, llm=bad if a.id == arts[1].id else good)

    graph = FakeGraph()
    report = await build(arts, graph, extract=extract, concurrency=3)
    assert report.failed == [arts[1].id]
    assert graph.inserted == [arts[0].id, arts[2].id]
    assert exit_code(report) == 1
    report.quota = "429"
    assert exit_code(report) == EXIT_QUOTA


def test_chunk_choice_prefers_a_chunk_holding_the_whole_quote() -> None:
    from tracer.graph.facts import _Chunks

    text = " ".join(f"Sentence number {i} mentions Acme Corp and Jane Doe." for i in range(400))
    chunks = _Chunks("a_x", text, [])
    assert len(chunks.spans) >= 2
    (_, end0), (start1, _) = chunks.spans[0], chunks.spans[1]
    assert start1 < end0 - 10  # chunks overlap
    lo, hi = end0 - 5, end0 + 5  # starts in both chunks, ends only in the second
    assert chunks.chunk_at(lo) == chunks.ids[0]
    assert chunks.chunk_at(lo, hi) == chunks.ids[1]


@pytest.mark.asyncio
async def test_stale_marker_after_namespace_drop_never_vouches_for_a_new_source(tmp_path: Path) -> None:
    """Marker for X survives a drop; prune runs; X then gets a half-written Source: X must be re-inserted."""
    x = _article(7)
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.mark(x.id)  # from a build of a namespace that has since been dropped
    sources: list[dict[str, Any]] = []

    class Rows:
        @property
        def rows(self) -> list[dict[str, Any]]:
            return sources

    graph = FakeGraph()

    async def run_cypher(query: str, params: dict[str, Any]) -> Rows:
        return Rows()

    graph.run_cypher = run_cypher  # type: ignore[attr-defined]

    # The rebuild starts: the namespace has no Sources, so the ledger is pruned before any insert.
    assert await completed_articles(graph, "ns", ledger) == (set(), set())
    assert ledger.done() == set()
    assert not list(tmp_path.glob(".tmp-*"))  # atomic rewrite left no temp file

    # It crashes mid-insert of X: X's Source is written, its facts and marker are not.
    sources.append({"sid": f"source:{x.id}"})
    done, half = await completed_articles(graph, "ns", ledger)
    assert (done, half) == (set(), {x.id})

    report = await build([x], graph, extract=lambda a: ex.extract_article(a, llm=FakeLLM()), done=done,
                         on_inserted=ledger.mark)  # fmt: skip
    assert graph.inserted == [x.id] and report.skipped_existing == 0
    assert await completed_articles(graph, "ns", ledger) == ({x.id}, set())
