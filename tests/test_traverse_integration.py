"""E6 against a real HydraDB: a small fixture graph in a throwaway namespace, dropped afterwards.

The fixture is written the way the E1/E2 build writes articles (``tracer.graph.facts.insert_args``: Article
entities, ``PUBLISHED_BY``, ``MENTIONS``, evidence with exact quotes and chunk offsets), with no LLM:

- A1 (Northwind Herald, 2023-01-15): Jane Doe CEO_OF Acme; Jane Doe RAN Beta Labs; Springfield (mention).
- A2 (Southport Gazette, 2024-03-10): John Roe CEO_OF Acme, which **supersedes** Jane's (``max_count`` 1
  with ``contradiction="supersede"``); John Roe BOARD_MEMBER_OF Gamma Fund; Jane Doe RAN Beta Labs again
  with another valid time, so that relation gets a second **version** (a duplicate, not superseded).
- A3 (Northwind Herald, 2024-05-01): Hub Alpha -PARTNERED_WITH-> Partner NN -SUPPLIES-> Hub Omega for 60
  partners: 60 distinct two-hop paths, more than the path cap.

    uv run pytest -q -m integration -k traverse
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
import pytest_asyncio
from dotenv import load_dotenv

from tracer.graph.extract import ExtractRecord
from tracer.graph.facts import insert_args
from tracer.ingest.articles import Article
from tracer.retrieve.graph_reader import HydraGraphReader
from tracer.retrieve.planner import Plan
from tracer.retrieve.seed import clear_index_cache
from tracer.retrieve.traverse import MAX_EVIDENCE, MAX_PATHS, retrieve_graph

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="module")]

N_PARTNERS = 60
SCHEMA = {"relations": [{"type": "CEO_OF", "to": {"max_count": 1}}]}


def _article(aid: str, source: str, day: datetime, title: str, body: str) -> Article:
    return Article(
        id=aid,
        title=title,
        source=source,
        published_at=day,
        category="business",
        url=f"https://example.com/{aid}",
        body=body,
    )


def _rel(src: str, rtype: str, dst: str, quote: str, event_time: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "from_entity": src,
        "type": rtype,
        "to_entity": dst,
        "properties": {"quote": quote},
    }
    if event_time:
        out["event_time"] = event_time
    return out


def _record(
    article: Article, entities: list[dict[str, Any]], relations: list[dict[str, Any]]
) -> ExtractRecord:
    return ExtractRecord(
        article_id=article.id,
        key="fixture",
        text_hash="fixture",
        model="none",
        prompt_version="fixture",
        chunks=[],
        extraction={"entities": entities, "relations": relations},
        created_at="2026-01-01T00:00:00Z",
    )


def _fixture(suffix: str) -> list[tuple[Article, ExtractRecord]]:
    jane, john, acme = "person:jane-doe", "person:john-roe", "org:acme"
    beta, gamma = "org:beta-labs", "org:gamma-fund"
    a1 = _article(
        f"a_fx1_{suffix}",
        "Northwind Herald",
        datetime(2023, 1, 15, 9, tzinfo=UTC),
        "Acme names Jane Doe CEO",
        "Acme Corp named Jane Doe as chief executive in January 2023. Jane Doe previously ran Beta Labs, a "
        "small research firm. The company is based in Springfield.",
    )
    r1 = _record(
        a1,
        [
            {"type": "Person", "name": "Jane Doe"},
            {"type": "Org", "name": "Acme Corp", "aliases": ["Acme"]},
            {"type": "Org", "name": "Beta Labs"},
            {"type": "Location", "name": "Springfield"},
        ],
        [
            _rel(jane, "CEO_OF", acme, "Acme Corp named Jane Doe as chief executive"),
            _rel(jane, "RAN", beta, "Jane Doe previously ran Beta Labs"),
        ],
    )
    a2 = _article(
        f"a_fx2_{suffix}",
        "Southport Gazette",
        datetime(2024, 3, 10, 9, tzinfo=UTC),
        "Acme replaces its CEO",
        "Acme Corp replaced Jane Doe with John Roe as chief executive in March 2024. John Roe sits on the "
        "board of Gamma Fund. Jane Doe ran Beta Labs until 2019.",
    )
    r2 = _record(
        a2,
        [
            {"type": "Person", "name": "John Roe"},
            {"type": "Person", "name": "Jane Doe"},
            {"type": "Org", "name": "Acme Corp"},
            {"type": "Org", "name": "Gamma Fund"},
            {"type": "Org", "name": "Beta Labs"},
        ],
        [
            _rel(john, "CEO_OF", acme, "replaced Jane Doe with John Roe as chief executive"),
            _rel(john, "BOARD_MEMBER_OF", gamma, "John Roe sits on the board of Gamma Fund"),
            _rel(jane, "RAN", beta, "Jane Doe ran Beta Labs until 2019", event_time="2019-06-01T00:00:00Z"),
        ],
    )
    lines, ents, rels = [], [{"type": "Org", "name": "Hub Alpha"}, {"type": "Org", "name": "Hub Omega"}], []
    for i in range(N_PARTNERS):
        name = f"Partner {i:02d} Works"
        lines += [f"Hub Alpha partnered with {name}.", f"{name} supplies Hub Omega."]
        ents.append({"type": "Org", "name": name})
        pid = f"org:partner-{i:02d}-works"
        rels += [
            _rel("org:hub-alpha", "PARTNERED_WITH", pid, f"Hub Alpha partnered with {name}"),
            _rel(pid, "SUPPLIES", "org:hub-omega", f"{name} supplies Hub Omega"),
        ]
    a3 = _article(
        f"a_fx3_{suffix}",
        "Northwind Herald",
        datetime(2024, 5, 1, 9, tzinfo=UTC),
        "Hub Alpha's partners",
        "\n\n".join(lines),
    )
    return [(a1, r1), (a2, r2), (a3, _record(a3, ents, rels))]


@pytest_asyncio.fixture(loop_scope="module", scope="module")
async def graph() -> AsyncIterator[Any]:
    load_dotenv()
    if not os.environ.get("HYDRADB_TOKEN"):
        pytest.skip("HYDRADB_TOKEN not set (make db-up)")
    from selfgraph import HydraDBStore, SelfGraph

    suffix = uuid.uuid4().hex[:8]
    ns = f"tracer-e6-fixture-{suffix}"
    store = HydraDBStore(
        os.environ.get("HYDRADB_BOLT_URI", "bolt://127.0.0.1:7687"),
        auth=("neo4j", os.environ["HYDRADB_TOKEN"]),
    )
    g = SelfGraph(store, namespace=ns, schema=SCHEMA, contradiction="supersede")
    await g.__aenter__()
    try:
        for article, record in _fixture(suffix):
            await g.insert.text(**insert_args(article, record, resolver="exact"))
        clear_index_cache()
        yield g
    finally:
        try:
            await g.drop_namespace()
        finally:
            await g.__aexit__(None, None, None)
            clear_index_cache()


def _plan(*names: tuple[str, str], qtype: str = "inference", sources: tuple[str, ...] = ()) -> Plan:
    return Plan.model_validate(
        {
            "entities": [{"name": n, "type": t} for n, t in names],
            "sources": list(sources),
            "question_type": qtype,
        }
    )


def _hops(r: Any) -> list[Any]:
    return [h for p in r.paths for h in p.hops]


async def test_one_hop_marks_the_retired_ceo_and_keeps_the_current_duplicate(graph: Any) -> None:
    r = await retrieve_graph(_plan(("Jane Doe", "Person"), ("Acme", "Org")), store=graph, hops=1)
    assert r.fallback_reason is None and {s.sid for s in r.seeds} == {"person:jane-doe", "org:acme"}
    assert all(len(p.hops) == 1 for p in r.paths)
    ceo = {(h.from_entity, h.to_entity): h for h in _hops(r) if h.relation == "CEO_OF"}
    assert ceo[("person:jane-doe", "org:acme")].superseded  # replaced by John Roe
    assert not ceo[("person:john-roe", "org:acme")].superseded
    ran = [h for h in _hops(r) if h.relation == "RAN"]
    assert ran and not any(h.superseded for h in ran)  # two versions, one current: a duplicate, not retired
    # Precondition for the dedupe: the RAN relation really has more than one stored version.
    reader = HydraGraphReader(graph)
    versions = await reader.versions([("person:jane-doe", ran[0].relation_id)])
    assert len(versions) >= 2 and sum(v.is_current for v in versions) == 1


async def test_multi_hop_finds_a_three_hop_path_one_hop_cannot(graph: Any) -> None:
    plan = _plan(("Jane Doe", "Person"), ("Gamma Fund", "Org"))
    multi = await retrieve_graph(plan, store=graph, hops="multi")
    one = await retrieve_graph(plan, store=graph, hops=1)
    long = [
        p for p in multi.paths if p.nodes[0] in {"person:jane-doe", "org:gamma-fund"} and len(p.hops) == 3
    ]
    assert multi.strategy == "paths" and long
    path = long[0]
    assert set(path.nodes) == {"person:jane-doe", "org:acme", "person:john-roe", "org:gamma-fund"}
    by_rel = {(h.from_entity, h.relation): h for h in path.hops}
    assert by_rel[("person:jane-doe", "CEO_OF")].superseded and path.superseded
    assert not by_rel[("person:john-roe", "CEO_OF")].superseded
    assert all(h.article_id and h.publisher and h.date for h in path.hops)
    assert one.strategy == "one_hop" and all(len(p.hops) == 1 for p in one.paths)
    assert not any({"person:jane-doe", "org:gamma-fund"} <= set(p.nodes) for p in one.paths)


async def test_mspaths_version_duplicates_are_deduped(graph: Any) -> None:
    reader = HydraGraphReader(graph)
    raw = await reader.paths(["person:jane-doe", "org:beta-labs"], max_len=1, path_count=10, result_limit=100)
    assert len(raw) >= 2  # one walk per stored version of the RAN relation
    r = await retrieve_graph(_plan(("Jane Doe", "Person"), ("Beta Labs", "Org")), store=graph, max_hops=1)
    direct = [p for p in r.paths if [h.relation for h in p.hops] == ["RAN"]]
    assert len(direct) == 1 and not direct[0].superseded


async def test_path_cap_and_evidence_cap(graph: Any) -> None:
    plan = _plan(("Hub Alpha", "Org"), ("Hub Omega", "Org"))
    reader = HydraGraphReader(graph)
    raw = await reader.paths(["org:hub-alpha", "org:hub-omega"], max_len=3, path_count=100, result_limit=1000)
    assert len({tuple(e.rid for e in p.edges) for p in raw}) >= N_PARTNERS > MAX_PATHS
    r = await retrieve_graph(plan, store=graph)
    assert len(r.paths) == MAX_PATHS and len(r.evidence) == MAX_EVIDENCE
    small = await retrieve_graph(plan, store=graph, max_paths=7, max_evidence=3)
    assert len(small.paths) == 7 and len(small.evidence) == 3
    assert len({(e.article_id, e.passage) for e in small.evidence}) == 3
    for ev in small.evidence:
        assert ev.quote in ev.passage and ev.publisher == "Northwind Herald" and ev.date == "2024-05-01"


async def test_comparison_prefers_the_named_publisher_and_orders_evidence_by_date(graph: Any) -> None:
    plan = _plan(("Acme Corp", "Org"), qtype="comparison", sources=("Southport Gazette",))
    r = await retrieve_graph(plan, store=graph, hops=1)
    assert any(s.role == "publisher" and s.sid == "org:southport-gazette" for s in r.seeds)
    assert r.strategy == "articles" and r.paths[0].hops[0].publisher == "Southport Gazette"
    dates = [e.date or "" for e in r.evidence]
    assert dates == sorted(dates) and {e.publisher for e in r.evidence} >= {"Southport Gazette"}
    assert all(e.article_id and e.passage for e in r.evidence)


async def test_a_publisher_named_only_as_a_source_still_seeds(graph: Any) -> None:
    r = await retrieve_graph(_plan(qtype="temporal", sources=("Northwind Herald",)), store=graph)
    assert [s.sid for s in r.seeds] == ["org:northwind-herald"] and r.paths
    assert {h.article_id for h in _hops(r)} <= {a.id for a, _ in _fixture(graph.namespace[-8:])}


async def test_unknown_entities_fall_back(graph: Any) -> None:
    r = await retrieve_graph(_plan(("Zorblax Moonworks", "Org")), store=graph)
    assert r.fallback_reason == "no_seed" and not r.paths and not r.evidence
    # A seed with no relation at all: Springfield is linked only by its article's MENTIONS edge.
    s = await retrieve_graph(_plan(("Springfield", "Location")), store=graph, hops=1)
    assert s.fallback_reason is None and [h.relation for h in _hops(s)] == ["MENTIONS"]
    assert s.evidence and s.evidence[0].quote == "Springfield"
