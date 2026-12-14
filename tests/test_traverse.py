"""E6 seeding + traversal on an in-memory fake graph (no HydraDB). The real-graph tests are in
test_traverse_integration.py."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator, Sequence
from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest

from tracer.retrieve.graph_reader import (
    ChunkRow,
    EdgeVersion,
    EntityRow,
    EvidenceRow,
    HydraGraphReader,
    PublishedRow,
    RawPath,
    cypher_string_list,
    sort_published,
)
from tracer.retrieve.planner import Plan, TimeConstraint
from tracer.retrieve.seed import GraphIndex, clear_index_cache, load_index, seed
from tracer.retrieve.traverse import (
    MAX_EVIDENCE,
    MAX_PATHS,
    Retrieval,
    date_windows,
    dedupe_paths,
    parse_date,
    passage_from,
    retrieve_graph,
)


@pytest.fixture(autouse=True)
def _fresh_index_cache() -> Iterator[None]:
    clear_index_cache()
    yield
    clear_index_cache()


# --- fake graph ---------------------------------------------------------------------------------------------


class FakeReader:
    """The GraphReader interface over lists. ``paths`` walks every stored version, like MSpaths."""

    namespace = "fake"

    def __init__(
        self,
        entities: list[EntityRow],
        edges: list[EdgeVersion],
        evidence: list[EvidenceRow] = (),  # type: ignore[assignment]
        chunks: list[ChunkRow] = (),  # type: ignore[assignment]
        published: list[PublishedRow] = (),  # type: ignore[assignment]
    ) -> None:
        self._entities, self._edges = entities, edges
        self._evidence, self._chunks, self._published = list(evidence), list(chunks), list(published)
        self.calls: list[str] = []

    @property
    def cache_owner(self) -> object:
        return self

    async def entities(self) -> list[EntityRow]:
        return self._entities

    async def published_by(self) -> list[PublishedRow]:
        return self._published

    async def edges_of(self, sids: Sequence[str]) -> list[EdgeVersion]:
        self.calls.append("edges_of")
        return [e for e in self._edges if e.src in sids or e.dst in sids]

    async def versions(self, edges: Sequence[tuple[str, str]]) -> list[EdgeVersion]:
        want = set(edges)
        return [e for e in self._edges if (e.src, e.rid) in want]

    async def publisher_articles(
        self, publishers: Sequence[str], *, newest_first: bool = False, limit: int = 150
    ) -> list[PublishedRow]:
        self.calls.append(f"publisher_articles:{'desc' if newest_first else 'asc'}:{limit}")
        rows = [p for p in self._published if p.publisher in publishers]
        return sort_published(rows, newest_first=newest_first)[:limit]

    async def evidence(self, rids: Sequence[str]) -> list[EvidenceRow]:
        return [e for e in self._evidence if e.rid in rids]

    async def chunks(self, cids: Sequence[str]) -> list[ChunkRow]:
        return [c for c in self._chunks if c.cid in cids]

    async def paths(
        self, sids: Sequence[str], *, max_len: int, path_count: int, result_limit: int
    ) -> list[RawPath]:
        self.calls.append("paths")
        out: list[RawPath] = []
        seeds = list(dict.fromkeys(sids))
        for i, a in enumerate(seeds):
            for b in seeds[i + 1 :]:
                found = self._walk(a, b, [a], [], max_len)
                found.sort(key=lambda p: len(p.edges))
                out += found[:path_count]
        return out[:result_limit]

    def _walk(
        self, node: str, end: str, nodes: list[str], edges: list[EdgeVersion], max_len: int
    ) -> list[RawPath]:
        if node == end and edges:
            return [RawPath(tuple(nodes), tuple(edges))]
        if len(edges) == max_len:
            return []
        out = []
        for e in self._edges:
            nxt = e.dst if e.src == node else e.src if e.dst == node else None
            if nxt is not None and nxt not in nodes:
                out += self._walk(nxt, end, [*nodes, nxt], [*edges, e], max_len)
        return out


def ent(sid: str, name: str, etype: str = "Org", aliases: tuple[str, ...] = (), **props: Any) -> EntityRow:
    return EntityRow(sid, name, etype, aliases, props)


def rel(
    rid: str, src: str, etype: str, dst: str, *, current: bool = True, rev: int = 1, **kw: Any
) -> EdgeVersion:
    return EdgeVersion(
        rid=rid, etype=etype, src=src, dst=dst, is_current=current, revision=rev, source_count=1, **kw
    )


def ev(
    rid: str, article: str, quote: str | None, chunk: str | None = None, start: int | None = None
) -> EvidenceRow:
    end = start + len(quote) if start is not None and quote else None
    return EvidenceRow(rid, article, chunk, quote, start, end)


def article(aid: str, publisher_sid: str, publisher: str, day: str) -> tuple[EntityRow, PublishedRow]:
    row = ent(
        f"article:{aid}",
        f"Title {aid}",
        "Article",
        article_id=aid,
        source=publisher,
        published_at=f"{day}T09:00:00+00:00",
    )
    return row, PublishedRow(f"article:{aid}", publisher_sid, f"{day}T09:00:00+00:00")


def plan(*names: tuple[str, str] | tuple[str, str, list[str]], qtype: str = "inference", **kw: Any) -> Plan:
    ents = [{"name": n[0], "type": n[1], "aliases": list(n[2]) if len(n) > 2 else []} for n in names]  # type: ignore[misc]
    return Plan.model_validate({"entities": ents, "question_type": qtype, **kw})


def run(p: Plan, reader: FakeReader, **kw: Any) -> Retrieval:
    return asyncio.run(retrieve_graph(p, store=reader, **kw))


def index_of(reader: FakeReader) -> GraphIndex:
    return asyncio.run(GraphIndex.load(reader))


# A small news graph: Jane ran Acme (retired), John runs Acme (current, two versions), John sits on Gamma's
# board; two outlets; Springfield only mentioned.
A1, P1 = article("a1", "org:northwind-herald", "Northwind Herald", "2023-01-15")
A2, P2 = article("a2", "org:southport-gazette", "Southport Gazette | Local News Leader", "2024-03-10")
TEXT2 = "Acme Corp replaced Jane Doe with John Roe in March. John Roe sits on the board of Gamma Fund. More."
ENTS = [
    ent("person:jane-doe", "Jane Doe", "Person"),
    ent("person:john-roe", "John Roe", "Person", ("Johnny Roe",)),
    ent("org:acme", "Acme Corp", "Org", ("Acme",)),
    ent("org:gamma-fund", "Gamma Fund"),
    ent("other:mlb", "MLB", "Other"),
    ent("location:united-states", "United States", "Location"),
    ent("location:springfield", "Springfield", "Location"),
    ent("org:northwind-herald", "Northwind Herald"),
    ent("org:southport-gazette", "Southport Gazette | Local News Leader"),
    A1,
    A2,
]
EDGES = [
    rel(
        "r:jane-ceo",
        "person:jane-doe",
        "CEO_OF",
        "org:acme",
        current=False,
        invalidated_at="2024-03-10T09:00:00",
    ),
    rel("r:john-ceo", "person:john-roe", "CEO_OF", "org:acme", current=False, rev=1),
    rel("r:john-ceo", "person:john-roe", "CEO_OF", "org:acme", current=True, rev=2),
    rel("r:john-board", "person:john-roe", "BOARD_MEMBER_OF", "org:gamma-fund"),
    rel("r:a1-spring", "article:a1", "MENTIONS", "location:springfield"),
    rel("r:a1-pub", "article:a1", "PUBLISHED_BY", "org:northwind-herald"),
    rel("r:a2-pub", "article:a2", "PUBLISHED_BY", "org:southport-gazette"),
]
EVIDENCE = [
    ev("r:jane-ceo", "a1", "Acme Corp named Jane Doe as chief executive"),
    ev("r:john-ceo", "a2", "replaced Jane Doe with John Roe", "c2", 10),
    ev("r:john-board", "a2", "John Roe sits on the board of Gamma Fund", "c2", 51),
    ev("r:a1-spring", "a1", "Springfield"),
    ev("r:a1-pub", "a1", None),
]
CHUNKS = [ChunkRow("c2", TEXT2, 0)]


def reader() -> FakeReader:
    return FakeReader(ENTS, EDGES, EVIDENCE, CHUNKS, [P1, P2])


# --- seeding ------------------------------------------------------------------------------------------------


def test_seed_by_normalised_name_alias_and_other_type() -> None:
    idx = index_of(reader())
    got = {
        s.sid: s
        for s in seed(plan(("jane doe", "Person"), ("johnny roe", "Person"), ("Acme Inc.", "Org")), idx)
    }
    assert got["person:jane-doe"].via == "name" and got["person:jane-doe"].score == 1.0
    assert got["person:john-roe"].via == "alias"  # the graph's alias "Johnny Roe"
    assert got["org:acme"].via == "name"  # E2's key drops the company suffix
    # the planner's own alias, the U.S. variant table, and a type the planner guessed differently
    got = {
        s.sid: s for s in seed(plan(("Acme Co", "Org", ["Acme"]), ("U.S.", "Location"), ("MLB", "Org")), idx)
    }
    assert got["org:acme"].score >= 0.9 and got["location:united-states"].via == "name"
    assert got["other:mlb"].via == "other_type" and got["other:mlb"].score < 0.9
    assert all(s.type != "Article" for s in seed(plan(("Title a1", "Other")), idx))  # titles never seed


def test_sources_seed_publishers_by_key_or_leading_words() -> None:
    idx = index_of(reader())
    seeds = seed(
        plan(("Acme", "Org"), sources=["Southport Gazette", "the Northwind Herald", "Unknown Times"]), idx
    )
    roles = {s.sid: (s.role, s.via) for s in seeds}
    assert roles["org:southport-gazette"] == ("publisher", "publisher_prefix")
    assert roles["org:northwind-herald"] == ("publisher", "publisher")
    assert roles["org:acme"][0] == "entity" and len(seeds) == 3
    # The planner drops an entity equal to a source: the source alone still seeds the publisher.
    only = seed(
        Plan.model_validate(
            {
                "entities": [{"name": "Northwind Herald", "type": "Org"}],
                "sources": ["Northwind Herald"],
                "question_type": "other",
            }
        ),
        idx,
    )
    assert [(s.sid, s.role) for s in only] == [("org:northwind-herald", "publisher")]


def test_no_seed_is_a_fallback_not_an_error() -> None:
    r = run(plan(("Zorblax Moonworks", "Org")), reader())
    assert r.fallback_reason == "no_seed" and not r.paths and not r.evidence and not r.ok


# --- traversal ----------------------------------------------------------------------------------------------


def test_one_hop_never_walks_paths_and_multi_hop_does() -> None:
    p = plan(("Jane Doe", "Person"), ("Gamma Fund", "Org"))
    rd = reader()
    one = run(p, rd, hops=1)
    assert "paths" not in rd.calls and one.mode == "1" and one.strategy == "one_hop"
    assert all(len(x.hops) == 1 for x in one.paths)
    rd = reader()
    multi = run(p, rd, hops="multi")
    assert "paths" in rd.calls and multi.strategy == "paths"
    top = multi.paths[0]
    nodes = ["person:jane-doe", "org:acme", "person:john-roe", "org:gamma-fund"]
    assert top.nodes in (nodes, nodes[::-1]) and len(top.hops) == 3


def test_superseded_is_a_retired_relation_and_duplicates_collapse() -> None:
    r = run(plan(("Jane Doe", "Person"), ("Gamma Fund", "Org")), reader())
    path = r.paths[0]
    hops = {h.relation_id: h for h in path.hops}
    jane, john, board = hops["r:jane-ceo"], hops["r:john-ceo"], hops["r:john-board"]
    assert jane.superseded and not john.superseded and not board.superseded and path.superseded
    assert (jane.from_entity, jane.to_entity) == ("person:jane-doe", "org:acme")  # the relation's direction
    # john-ceo has two stored versions: MSpaths walks both, the result keeps one path
    assert len({tuple(h.relation_id for h in p.hops) for p in r.paths}) == len(r.paths) == 1
    assert jane.confidence < john.confidence
    assert (board.article_id, board.publisher, board.date) == (
        "a2",
        "Southport Gazette | Local News Leader",
        "2024-03-10",
    )


def test_publisher_hub_paths_are_dropped_and_reversed_walks_deduped() -> None:
    a = rel("r:1", "article:a1", "MENTIONS", "location:springfield")
    p1 = rel("r:2", "article:a1", "PUBLISHED_BY", "org:northwind-herald")
    p2 = rel("r:3", "article:a2", "PUBLISHED_BY", "org:northwind-herald")
    hub = RawPath(("location:springfield", "article:a1", "org:northwind-herald", "article:a2"), (a, p1, p2))
    fine = RawPath(("location:springfield", "article:a1", "org:northwind-herald"), (a, p1))
    back = RawPath(("org:northwind-herald", "article:a1", "location:springfield"), (p1, a))
    retired_copy = RawPath(
        fine.nodes, (a, rel("r:2", "article:a1", "PUBLISHED_BY", "org:northwind-herald", current=False))
    )
    cands = dedupe_paths([hub, fine, back, retired_copy])
    assert [c.rids for c in cands] == [("r:1", "r:2")]


def test_path_cap() -> None:
    ents = [ent("org:alpha", "Alpha"), ent("org:omega", "Omega")]
    edges, evs = [], []
    for i in range(MAX_PATHS + 10):
        mid = f"org:p{i}"
        ents.append(ent(mid, f"Partner {i}"))
        edges += [
            rel(f"r:a{i}", "org:alpha", "PARTNERED_WITH", mid),
            rel(f"r:o{i}", mid, "SUPPLIES", "org:omega"),
        ]
        evs += [
            ev(f"r:a{i}", "a1", f"Alpha partnered with Partner {i}"),
            ev(f"r:o{i}", "a1", f"Partner {i} supplies"),
        ]
    rd = FakeReader([*ents, A1], edges, evs, [], [P1])
    p = plan(("Alpha", "Org"), ("Omega", "Org"))
    r = asyncio.run(retrieve_graph(p, store=rd, hops="multi"))
    assert len(r.paths) == MAX_PATHS and len(r.evidence) == MAX_EVIDENCE
    assert len({e.passage for e in r.evidence}) == MAX_EVIDENCE
    small = run(p, rd, max_paths=5, max_evidence=2)
    assert len(small.paths) == 5 and len(small.evidence) == 2


def test_comparison_ranks_named_publisher_articles_and_dates_are_soft() -> None:
    edges = [*EDGES, rel("r:acme-hq", "org:acme", "BASED_IN", "location:springfield")]
    evs = [*EVIDENCE, ev("r:acme-hq", "a1", "Acme is based in Springfield")]
    rd = FakeReader(ENTS, edges, evs, CHUNKS, [P1, P2])
    tc = [{"phrase": "in 1999", "start": "1999", "relation": "during"}]  # a date no article matches
    p = plan(("Acme", "Org"), qtype="comparison", sources=["Southport Gazette"], time_constraints=tc)
    r = run(p, rd, hops=1)
    assert r.strategy == "articles" and r.fallback_reason is None
    assert r.paths[0].hops[0].publisher.startswith("Southport Gazette")  # type: ignore[union-attr]
    assert [e.date for e in r.evidence] == sorted(e.date or "" for e in r.evidence)  # date order
    assert {e.article_id for e in r.evidence} == {"a1", "a2"}
    # garbage dates parse to nothing and change nothing
    bad = plan(
        ("Acme", "Org"), qtype="temporal", time_constraints=[{"phrase": "lately", "start": "last week"}]
    )
    assert run(bad, rd, hops=1).paths


def test_temporal_latest_orders_evidence_newest_first() -> None:
    edges = [*EDGES, rel("r:acme-hq", "org:acme", "BASED_IN", "location:springfield")]
    evs = [*EVIDENCE, ev("r:acme-hq", "a1", "Acme is based in Springfield")]
    rd = FakeReader(ENTS, edges, evs, CHUNKS, [P1, P2])
    tc = [{"phrase": "most recent", "order": "latest"}]
    r = run(plan(("Acme", "Org"), qtype="temporal", time_constraints=tc), rd)
    assert [e.date for e in r.evidence] == sorted((e.date or "" for e in r.evidence), reverse=True)


def test_publisher_only_question_reads_the_outlets_articles() -> None:
    rd = reader()
    r = run(
        Plan.model_validate({"entities": [], "sources": ["Northwind Herald"], "question_type": "temporal"}),
        rd,
    )
    assert "publisher_articles:asc:30" in rd.calls and r.paths
    assert {h.article_id for p in r.paths for h in p.hops} == {"a1"}


def test_no_path_and_no_evidence() -> None:
    lonely = FakeReader([ent("org:solo", "Solo")], [], [], [], [])
    assert run(plan(("Solo", "Org")), lonely).fallback_reason == "no_path"
    quoteless = FakeReader(
        [ent("org:x", "Xco"), ent("org:y", "Yco")],
        [rel("r:xy", "org:x", "OWNS", "org:y")],
        [ev("r:xy", "a9", None)],
    )
    r = run(plan(("Xco", "Org"), ("Yco", "Org")), quoteless)
    assert r.paths and r.fallback_reason == "no_evidence"


def test_store_can_be_a_selfgraph_like_object() -> None:
    """A plain object with run_cypher/namespace is wrapped in HydraGraphReader."""

    class Graph:
        namespace = "ns1"

        async def run_cypher(self, query: str, params: dict[str, Any] | None = None) -> Any:
            return SimpleNamespace(rows=[])

    assert run(plan(("Acme", "Org")), Graph()).fallback_reason == "no_seed"  # type: ignore[arg-type]


# --- helpers ------------------------------------------------------------------------------------------------


def test_passage_is_verbatim_and_sentence_bounded() -> None:
    text = "First sentence here. Acme Corp named Jane Doe as chief executive in May. Third one follows."
    chunk = ChunkRow("c", text, 100)
    quote = "named Jane Doe"
    e = ev("r", "a", quote, "c", 100 + text.index(quote))
    assert passage_from(chunk, e) == "Acme Corp named Jane Doe as chief executive in May."
    # offsets that do not line up: found by search; no chunk: the quote alone; no quote: nothing
    assert (
        passage_from(chunk, ev("r", "a", quote, "c", 5))
        == "Acme Corp named Jane Doe as chief executive in May."
    )
    assert passage_from(None, e) == quote
    assert passage_from(chunk, ev("r", "a", None)) is None
    long = "word " * 200 + "the quote here" + " word" * 200
    p = passage_from(ChunkRow("c", long, 0), ev("r", "a", "the quote here"))
    assert p is not None and "the quote here" in p and p in long and len(p) < 700


def test_parse_date_is_defensive() -> None:
    assert parse_date("2023") == date(2023, 1, 1) and parse_date("2023", end=True) == date(2023, 12, 31)
    assert parse_date("2024-02", end=True) == date(2024, 2, 29) and parse_date("2023-10-05T12:00") == date(
        2023, 10, 5
    )
    assert parse_date("2023-02-30") is None and parse_date("last week") is None and parse_date(None) is None
    w = date_windows(
        [
            TimeConstraint(phrase="after Oct 2023", start="2023-10", relation="after"),
            TimeConstraint(phrase="?", start="soon"),
            TimeConstraint(phrase="between", start="2024-05", end="2024-01"),  # reversed: dropped
        ]
    )
    assert w == [(date(2023, 10, 1), date.max)]


def test_cypher_string_list_escapes_ids_and_rejects_text() -> None:
    assert cypher_string_list(["org:o'brien", "org:a\\b"]) == "['org:o\\'brien', 'org:a\\\\b']"
    for bad in ["who is the CEO?", "org:x\n') RETURN 1 //", "", "Org:Acme"]:
        with pytest.raises(ValueError):
            cypher_string_list([bad])


class _RecordingGraph:
    namespace = "ns1"

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows, self.queries = rows, []  # type: ignore[var-annotated]

    async def run_cypher(self, query: str, params: dict[str, Any] | None = None) -> Any:
        self.queries.append((query, params))
        return SimpleNamespace(rows=self.rows)


def _path_row(ns: str) -> dict[str, Any]:
    doc = json.dumps({"properties_json": json.dumps({"valid_to": "2020-01-01"})})
    return {
        "path": {
            "nodes": [{"sid": "org:a", "ns": ns}, {"sid": "org:b", "ns": ns}],
            "relationships": [
                {
                    "sid": "r:1",
                    "etype": "OWNS",
                    "fa": "org:a",
                    "tb": "org:b",
                    "is_current": True,
                    "ns": ns,
                    "doc": doc,
                }
            ],
        }
    }


def test_hydra_reader_keeps_its_namespace_and_inlines_only_ids() -> None:
    g = _RecordingGraph([_path_row("ns1"), _path_row("other-ns")])
    paths = asyncio.run(
        HydraGraphReader(g).paths(["org:a", "org:b"], max_len=3, path_count=5, result_limit=9)
    )
    assert len(paths) == 1 and paths[0].nodes == ("org:a", "org:b")
    edge = paths[0].edges[0]
    assert edge.valid_to == "2020-01-01" and not edge.live  # an end of validity retires it
    query, params = g.queries[0]
    assert "['org:a', 'org:b']" in query and params == {
        "ns": "ns1",
        "max_len": 3,
        "path_count": 5,
        "limit": 9,
    }


def test_hydra_reader_lookups_use_scalar_parameters() -> None:
    g = _RecordingGraph([])
    asyncio.run(HydraGraphReader(g).evidence([f"relation:{i}" for i in range(45)]))
    assert len(g.queries) == 2  # batches of 40
    query, params = g.queries[0]
    assert "UNION ALL" in query and "$i39" in query and "relation:" not in query
    assert params["i0"] == "relation:0" and params["ns"] == "ns1"


def test_index_cache_is_per_graph_object_and_can_be_invalidated() -> None:
    import gc

    async def go() -> None:
        first = reader()
        idx = await load_index(first)
        assert await load_index(first) is idx  # cached
        # A new graph (even one that reuses a freed object's id) never sees another graph's index.
        del first
        gc.collect()
        for _ in range(20):
            other = FakeReader([ent("org:solo", "Solo")], [])
            assert set((await load_index(other)).entities) == {"org:solo"}
            del other
            gc.collect()
        live = reader()
        idx = await load_index(live)
        live._entities = [*live._entities, ent("org:new", "Newco")]  # a writer adds an entity
        assert "org:new" not in (await load_index(live)).entities
        clear_index_cache(live)
        assert "org:new" in (await load_index(live)).entities
        assert "org:new" in (await load_index(live, refresh=True)).entities

    asyncio.run(go())


def test_sources_are_always_tried_as_entities_too() -> None:
    ents = [*ENTS, ent("org:northwind-herald-co", "Northwind Herald Co")]  # same key as the outlet
    idx = index_of(FakeReader(ents, EDGES, EVIDENCE, CHUNKS, [P1, P2]))
    sids = {s.sid for s in seed(plan(sources=["Northwind Herald"]), idx)}
    assert {"org:northwind-herald", "org:northwind-herald-co"} <= sids


def test_a_relation_seen_live_is_never_superseded_by_a_retired_walk() -> None:
    """one_hop sees the live version; MSpaths (and the version re-check) only the retired copy."""

    class RetiredWalks(FakeReader):
        async def paths(self, sids: Sequence[str], **kw: Any) -> list[RawPath]:
            return [RawPath(("org:acme", "person:john-roe"), (EDGES[1],))]  # r:john-ceo revision 1, retired

        async def versions(self, edges: Sequence[tuple[str, str]]) -> list[EdgeVersion]:
            return []

    rd = RetiredWalks(ENTS, EDGES, EVIDENCE, CHUNKS, [P1, P2])
    r = run(plan(("Acme", "Org"), ("John Roe", "Person"), qtype="comparison"), rd, hops="multi")
    assert "articles" in r.strategy and "paths" in r.strategy
    john = [h for p in r.paths for h in p.hops if h.relation_id == "r:john-ceo"]
    assert john and not any(h.superseded for h in john)


def test_undated_evidence_comes_last_in_both_directions() -> None:
    edges = [*EDGES, rel("r:acme-x", "org:acme", "OWNS", "org:gamma-fund")]
    evs = [*EVIDENCE, ev("r:acme-x", "a_undated", "Acme owns Gamma Fund")]  # an article not in the index
    rd = FakeReader(ENTS, edges, evs, CHUNKS, [P1, P2])
    for order in ("earlier", "latest"):
        tc = [{"phrase": "x", "order": order}]
        r = run(plan(("Acme", "Org"), qtype="temporal", time_constraints=tc), rd, hops=1)
        dates = [e.date for e in r.evidence]
        assert None in dates and dates[-1] is None and dates.index(None) == len([d for d in dates if d])


def test_publisher_articles_newest_first_with_a_limit() -> None:
    rd = reader()
    p = Plan.model_validate(
        {
            "entities": [],
            "sources": ["Northwind Herald"],
            "question_type": "temporal",
            "time_constraints": [{"phrase": "latest", "order": "latest"}],
        }
    )
    run(p, rd)
    assert "publisher_articles:desc:30" in rd.calls
    rows = [
        PublishedRow("article:x", "p", None),
        PublishedRow("article:a", "p", "2023"),
        PublishedRow("article:b", "p", "2024"),
    ]
    assert [r.article for r in sort_published(rows, newest_first=True)] == [
        "article:b",
        "article:a",
        "article:x",
    ]
    assert [r.article for r in sort_published(rows)] == ["article:a", "article:b", "article:x"]


def test_hydra_publisher_articles_orders_and_limits_in_cypher() -> None:
    g = _RecordingGraph([])
    asyncio.run(HydraGraphReader(g).publisher_articles(["org:p"], newest_first=True, limit=7))
    query, params = g.queries[0]
    assert "ORDER BY published_at DESC LIMIT 7" in query and params == {"ns": "ns1", "id": "org:p"}


def _outlet_also_an_org() -> FakeReader:
    """Northwind Herald is a publisher (article a1) and, separately, an Org node named in a2's text."""
    ents = [*ENTS, ent("org:northwind-herald-co", "Northwind Herald Co")]  # same key as the outlet
    edges = [*EDGES, rel("r:nw-sued", "org:northwind-herald-co", "SUED", "org:acme")]
    evs = [*EVIDENCE, ev("r:nw-sued", "a2", "Northwind Herald Co sued Acme")]
    return FakeReader(ents, edges, evs, CHUNKS, [P1, P2])


def test_sources_only_question_reads_the_outlet_first_even_when_it_is_also_an_org() -> None:
    rd = _outlet_also_an_org()
    for qtype in ("comparison", "temporal"):
        p = Plan.model_validate({"entities": [], "sources": ["Northwind Herald"], "question_type": qtype})
        r = run(p, rd, hops=1)
        origins = {s.sid: (s.role, s.origin) for s in r.seeds}
        assert origins["org:northwind-herald-co"] == ("entity", "source")
        assert r.strategy == "articles" and any(c.startswith("publisher_articles") for c in rd.calls)
        tiers = [p.tier for p in r.paths]
        assert tiers == sorted(tiers) and tiers[0] == 0 and 1 in tiers  # the Org node's facts come after
        assert r.paths[0].hops[0].publisher == "Northwind Herald"
        assert r.evidence[0].publisher == "Northwind Herald" and r.evidence[0].article_id == "a1"


def test_an_outlet_that_is_not_a_publisher_is_the_subject() -> None:
    p = Plan.model_validate({"entities": [], "sources": ["Gamma Fund"], "question_type": "temporal"})
    r = run(p, reader(), hops=1)
    assert [(s.sid, s.role, s.origin) for s in r.seeds] == [("org:gamma-fund", "entity", "source")]
    assert r.paths and all(p.tier == 0 for p in r.paths)
    assert {h.relation for p in r.paths for h in p.hops} == {"BOARD_MEMBER_OF"}


def test_plan_entities_lead_and_an_entity_named_as_a_source_too_stays_an_entity() -> None:
    rd = _outlet_also_an_org()
    p = plan(
        ("Acme", "Org"), ("John Roe", "Person"), qtype="comparison", sources=["Northwind Herald", "Acme Corp"]
    )
    seeds = {s.sid: s.origin for s in seed(p, index_of(rd))}
    assert seeds["org:acme"] == "entity" and seeds["org:northwind-herald-co"] == "source"
    r = run(p, rd, hops=1)
    tiers = [x.tier for x in r.paths]
    assert tiers == sorted(tiers) and tiers[0] == 0
    # The outlet-as-Org fact is also one of Acme's own relations, so it stays in the main tier (deduped).
    sued = [x for x in r.paths if x.hops[0].relation == "SUED"]
    assert len(sued) == 1 and sued[0].tier == 0


def test_clear_index_cache_by_namespace_reaches_every_connection() -> None:
    async def go() -> None:
        a, b = reader(), reader()
        ia, ib = await load_index(a), await load_index(b)
        clear_index_cache(namespace="other-ns")
        assert await load_index(a) is ia and await load_index(b) is ib
        clear_index_cache(namespace="fake")
        assert await load_index(a) is not ia and await load_index(b) is not ib

    asyncio.run(go())
