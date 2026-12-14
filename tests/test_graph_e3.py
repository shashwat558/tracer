"""E3: graph stats over a fake store, the from-cache target split, the cache-only judge, snapshots."""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tracer import llm
from tracer.graph import extract as ex
from tracer.graph import resolve as rs
from tracer.graph import snapshot as snap
from tracer.graph import stats as st
from tracer.graph.build import (
    EXIT_REFUSED,
    Ledger,
    build_resolved,
    cache_only,
    exit_code,
    llm_call_log,
    print_missing,
    split_cached,
)
from tracer.graph.extract import ExtractionFailed

MODEL = "gemini/gemini-3.5-flash-lite"


@pytest.fixture(autouse=True)
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TRACER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TRACER_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("EXTRACT_MODEL", MODEL)
    monkeypatch.delenv("RESOLVE_MODEL", raising=False)

    async def no_llm(**kwargs: Any) -> Any:
        raise AssertionError("E3 tests must never reach the LLM")

    monkeypatch.setattr(llm.litellm, "acompletion", no_llm)


# --- a fake store that answers the stats queries -------------------------------------------------------


def rel(rid: str, src: str, etype: str, dst: str, cur: Any = True, inv: Any = None) -> dict[str, Any]:
    return {"rid": rid, "etype": etype, "cur": cur, "inv": inv, "et": "2023-11-01", "src": src, "dst": dst}


NULL = {"type": "Null"}  # how HydraDB returns a null cell: no `value` key

ROWS: dict[str, list[dict[str, Any]]] = {
    "Source": [{"sid": "source:a1"}, {"sid": "source:a2"}],
    "Entity": [
        {"sid": "article:a1", "type": "Article", "name": "A1"},
        {"sid": "article:a2", "type": "Article", "name": "A2"},
        {"sid": "org:acme", "type": "Org", "name": "Acme"},
        {"sid": "person:jane", "type": "Person", "name": "Jane"},
        {"sid": "person:john", "type": "Person", "name": "John"},
        {"sid": "location:berlin", "type": "Location", "name": "Berlin"},
    ],
    "RELATES": [
        rel("r1", "person:jane", "CEO_OF", "org:acme", cur=False, inv={"type": "String", "value": "2024"}),
        rel("r2", "person:john", "CEO_OF", "org:acme"),
        rel("r3", "org:acme", "LOCATED_IN", "location:berlin", cur=False, inv=NULL),  # older version of r3
        rel("r3", "org:acme", "LOCATED_IN", "location:berlin", cur={"type": "Boolean", "value": True}),
        rel("r4", "article:a1", "PUBLISHED_BY", "org:acme"),
        rel("r5", "article:a2", "PUBLISHED_BY", "org:acme"),
        rel("r6", "article:a1", "MENTIONS", "person:jane"),
    ],
    "EntityMerge": [{"sid": "entitymerge:1", "reason": "manual"}],
    "Chunk": [{"sid": "sv:1:chunk:0"}, {"sid": "sv:2:chunk:0"}, {"sid": "sv:2:chunk:1"}],
    "Evidence": [{"sid": f"evidence:{i}"} for i in range(7)],
}


class FakeStatsGraph:
    """Answers `MATCH (x:Label) ... ORDER BY ... SKIP n LIMIT m` from ROWS; records every query."""

    def __init__(self, rows: dict[str, list[dict[str, Any]]] = ROWS) -> None:
        self.rows = rows
        self.queries: list[tuple[str, dict[str, Any]]] = []

    async def run_cypher(self, query: str, params: dict[str, Any]) -> Any:
        self.queries.append((query, params))
        assert "count(" not in query, "HydraDB 0.5.0 rejects count()"
        assert "$ns" in query and params == {"ns": "ns1"}, "raw Cypher is not namespace-scoped"
        label = "RELATES" if ":RELATES]" in query else re.search(r"MATCH \(\w+:(\w+)\)", query).group(1)  # type: ignore[union-attr]
        m = re.search(r"SKIP (\d+) LIMIT (\d+)$", query)
        assert m is not None and "ORDER BY" in query
        skip, limit = int(m.group(1)), int(m.group(2))
        return SimpleNamespace(rows=self.rows.get(label, [])[skip : skip + limit])


@pytest.mark.asyncio
async def test_stats_counts_current_vs_retired_by_etype_and_degree_over_current_only() -> None:
    stats = await st.graph_stats(FakeStatsGraph(), "ns1")
    assert stats["articles"] == 2 and stats["article_entities"] == 2 and stats["chunks"] == 3
    assert stats["entities"] == 6
    assert stats["entities_by_type"] == {"Article": 2, "Person": 2, "Location": 1, "Org": 1}
    r = stats["relations"]
    assert r["edge_rows"] == 7 and r["current"] == 5 and r["retired_versions"] == 2 and r["invalidated"] == 1
    assert r["retired_without_current"] == 1  # r1: retired by a contradiction, no current version
    assert r["by_type"]["CEO_OF"] == {"current": 1, "retired": 1}
    assert r["by_type"]["LOCATED_IN"] == {"current": 1, "retired": 1}
    assert stats["mentions"] == 1 and stats["published_by"] == 2 and stats["entity_merges"] == 1
    # degree over current relations only: Jane keeps her MENTIONS edge but not the retired CEO_OF
    top = {e["id"]: e["degree"] for e in stats["top_entities"]}
    assert top["org:acme"] == 4 and top["person:jane"] == 1 and top["location:berlin"] == 1
    assert stats["top_entities"][0] == {"id": "org:acme", "name": "Acme", "type": "Org", "degree": 4}
    assert stats["avg_degree"] == round(2 * 5 / 6, 3) and stats["isolated_entities"] == 0


@pytest.mark.asyncio
async def test_paged_reads_every_page_with_a_stable_order() -> None:
    rows = {"Source": [{"sid": f"source:a{i}"} for i in range(5)]}
    graph = FakeStatsGraph(rows)
    got = await st.paged(graph, st.Q_SOURCES, {"ns": "ns1"}, page=2)
    assert [r["sid"] for r in got] == [f"source:a{i}" for i in range(5)]
    assert [q.rsplit("ORDER BY", 1)[1] for q, _ in graph.queries] == [
        " sid SKIP 0 LIMIT 2",
        " sid SKIP 2 LIMIT 2",
        " sid SKIP 4 LIMIT 2",
    ]


def test_cell_reads_typed_and_null_cells() -> None:
    assert st.cell({"type": "String", "value": "x"}) == "x"
    assert st.cell({"type": "Null"}) is None
    assert st.cell(3) == 3 and st.cell({"a": 1}) == {"a": 1}


def test_stats_on_an_empty_namespace() -> None:
    empty = {k: [] for k in ("sources", "entities", "relations", "merges", "chunks", "evidence")}
    stats = st.compute_stats(empty)
    assert stats["entities"] == 0 and stats["avg_degree"] == 0.0 and stats["top_entities"] == []


@pytest.mark.asyncio
async def test_stats_markdown_and_report_files(tmp_path: Path) -> None:
    stats = {
        **await st.graph_stats(FakeStatsGraph(), "ns1"),
        "articles_skipped": 3,
        "skipped_articles": ["a7", "a8", "a9"],
        "resolution": {"merges_by_rule": {"alias": 2, "llm": 1}},
        "build": {"build_s": 12.5, "llm": {"fresh": 0, "cached": 0}},
    }
    md, js = st.write_report(stats, tmp_path / "out" / "graph_stats", header="From the 2-article build.")
    text = md.read_text()
    assert "From the 2-article build." in text and "| Relations, current | 5 |" in text
    assert "| alias | 2 |" in text and "| CEO_OF | 1 | 1 |" in text and "`a8`" in text
    assert "| LLM calls this run (fresh / cached log lines) | 0 / 0 |" in text
    assert json.loads(js.read_text())["relations"]["current"] == 5


# --- target split: cached articles only, missing ones listed and skipped -------------------------------


async def _cache(article: Any) -> Any:
    from tests.test_graph_extract import FakeLLM

    record, _ = await ex.extract_article(article, llm=FakeLLM())
    return record


def _articles(n: int) -> list[Any]:
    from tests.test_graph_extract import _article

    return [_article(i) for i in range(n)]


@pytest.mark.asyncio
async def test_split_cached_skips_missing_and_stale_entries(capsys: pytest.CaptureFixture[str]) -> None:
    arts = _articles(4)
    await _cache(arts[0])
    await _cache(arts[2])
    stale = (await _cache(arts[3])).model_copy(update={"key": "from-another-prompt-version"})
    ex.save_cached(stale)
    split = split_cached(arts, model=MODEL, prompt_ver=ex.prompt_version())
    assert [a.id for a in split.cached] == [arts[0].id, arts[2].id]
    assert [a.id for a in split.missing] == [arts[1].id, arts[3].id] and set(split.records) == {
        arts[0].id,
        arts[2].id,
    }
    print_missing(split.missing, len(arts), allow_extract=False)
    err = capsys.readouterr().err
    assert "2 of 4 target article(s) have no cached extraction: skipping them" in err and arts[1].id in err


@pytest.mark.asyncio
async def test_cache_only_extract_never_calls_and_fails_on_a_missing_entry() -> None:
    arts = _articles(2)
    record = await _cache(arts[0])
    extract = cache_only({arts[0].id: record})
    assert await extract(arts[0]) == (record, True)
    with pytest.raises(ExtractionFailed, match="--allow-extract"):
        await extract(arts[1])


@pytest.mark.asyncio
async def test_build_from_cache_targets_the_cached_set_with_zero_llm_calls(tmp_path: Path) -> None:
    from tests.test_graph_resolve import _Graph

    arts = _articles(3)
    records = {a.id: await _cache(a) for a in arts[:2]}  # the third has no cache entry
    split = split_cached(arts, model=MODEL, prompt_ver=ex.prompt_version())
    graph, ledger = _Graph(), Ledger(tmp_path / "ledger" / "ns.jsonl")
    judge = rs.LLMJudge(run_id="e3", cache_only=True)
    report, summary = await build_resolved(
        split.cached, graph, extract=cache_only(records), ledger=ledger, existing=set(), judge=judge
    )
    assert report.inserted == 2 and exit_code(report) == 0 and summary is not None
    assert [c["source_id"] for c in graph.calls] == [a.id for a in arts[:2]]
    assert ledger.plan_stamp() == summary["plan"]
    assert llm_call_log("e3") == {
        "run_id": "e3",
        "lines": 0,
        "fresh": 0,
        "cached": 0,
        "zero_llm_calls": True,
        "fresh_by_purpose": {},
        "cost_usd": 0,
    }


# --- the judge reads only its verdict cache ------------------------------------------------------------


@pytest.mark.asyncio
async def test_cache_only_judge_refuses_uncached_pairs_and_writes_nothing(tmp_path: Path) -> None:
    from tests.test_graph_resolve import _getty_extract, _Graph

    arts = _articles(2)
    graph, ledger = _Graph(), Ledger(tmp_path / "ledger" / "ns.jsonl")
    judge = rs.LLMJudge(run_id="e3", cache_only=True)
    report, summary = await build_resolved(
        arts, graph, extract=_getty_extract, ledger=ledger, existing=set(), judge=judge
    )
    assert judge.uncached == 1 and report.judge_uncached == 1 and report.inserted == 0
    assert exit_code(report) == EXIT_REFUSED and report.quota is None
    assert graph.calls == [] and ledger.plan_stamp() is None and summary is not None


@pytest.mark.asyncio
async def test_cache_only_judge_uses_cached_verdicts() -> None:
    pairs = [rs.Pair("Org", "getty", "getty images", 0.9), rs.Pair("Org", "a", "b", 0.9)]
    names = {("Org", k): k.title() for p in pairs for k in (p.a, p.b)}
    judge = rs.LLMJudge(run_id="e3", cache_only=True)
    rs.LLMJudge._save({judge.pair_key(pairs[0], names, {}): True})
    got = await judge(pairs, names, {})
    assert got == {pairs[0]: True} and judge.cached_pairs == 1 and judge.uncached == 1


def test_llm_call_log_flags_any_fresh_call(tmp_path: Path) -> None:
    path = tmp_path / "runs" / "r9" / "calls.jsonl"
    path.parent.mkdir(parents=True)
    lines = [
        {"purpose": "extract", "cached": True, "cost_usd": 0.0},
        {"purpose": "resolve", "cached": False, "cost_usd": 0.001},
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    log = llm_call_log("r9")
    assert log["lines"] == 2 and log["fresh"] == 1 and log["cached"] == 1
    assert log["zero_llm_calls"] is False and log["fresh_by_purpose"] == {"resolve": 1}


# --- snapshots -----------------------------------------------------------------------------------------

SNAPSHOT = [
    {"kind": "snapshot", "version": 1, "namespace": "src"},
    {"kind": "node", "label": "Entity", "props": {"id": "org:acme"}},
    {"kind": "edge", "type": "RELATES", "props": {}},
    {"kind": "end", "nodes": 1, "edges": 1},
]


class FakeSnapGraph:
    def __init__(self, sources: set[str]) -> None:
        self.sources = set(sources)
        self.imported: list[dict[str, Any]] | None = None

    async def run_cypher(self, query: str, params: dict[str, Any]) -> Any:
        if "(s:Source)" in query:
            return SimpleNamespace(rows=[{"sid": f"source:{s}"} for s in sorted(self.sources)])
        return SimpleNamespace(rows=[{"sid": "org:acme"}] if self.sources else [])

    async def export_snapshot(self) -> list[dict[str, Any]]:
        return SNAPSHOT

    async def import_snapshot(self, rows: list[dict[str, Any]]) -> dict[str, int]:
        self.imported = rows
        self.sources = {"a1", "a2"}
        return {"nodes": 1, "edges": 1}


@pytest.mark.asyncio
async def test_snapshot_export_then_restore_carries_the_stamp(tmp_path: Path) -> None:
    src = Ledger(tmp_path / "ledger" / "src.jsonl")
    src.set_plan_stamp("plan-1", 2)
    src.mark("a1")  # a2 was half-written in the source: it must not be marked complete after restore
    out = snap.default_snapshot_path()
    assert re.fullmatch(r"graph-\d{4}-\d{2}-\d{2}\.jsonl", out.name)
    meta = await snap.export(FakeSnapGraph({"a1", "a2"}), "src", out, src)
    assert (
        snap.read_jsonl(out) == SNAPSHOT and meta["plan"] == "plan-1" and meta["completed_articles"] == ["a1"]
    )
    assert json.loads(snap.meta_path(out).read_text())["nodes"] == 1

    dst = Ledger(tmp_path / "ledger" / "dst.jsonl")
    dst.mark("stale")  # left over from a dropped namespace
    graph = FakeSnapGraph(set())
    result = await snap.restore(graph, "dst", out, dst)
    assert graph.imported == SNAPSHOT and result["stamp"] == {"plan": "plan-1", "completed_articles": 1}
    assert dst.plan_stamp() == "plan-1" and dst.done() == {"a1"}


@pytest.mark.asyncio
async def test_restore_refuses_a_non_empty_namespace(tmp_path: Path) -> None:
    out = tmp_path / "s.jsonl"
    snap.write_jsonl(SNAPSHOT, out)
    graph, ledger = FakeSnapGraph({"a1"}), Ledger(tmp_path / "ledger" / "dst.jsonl")
    ledger.set_plan_stamp("keep-me", 1)
    with pytest.raises(snap.Refused, match="not empty"):
        await snap.restore(graph, "dst", out, ledger)
    assert graph.imported is None and ledger.plan_stamp() == "keep-me"


@pytest.mark.asyncio
async def test_restore_without_a_sidecar_leaves_the_namespace_unstamped(tmp_path: Path) -> None:
    out = tmp_path / "s.jsonl"
    snap.write_jsonl(SNAPSHOT, out)
    ledger = Ledger(tmp_path / "ledger" / "dst.jsonl")
    result = await snap.restore(FakeSnapGraph(set()), "dst", out, ledger)
    assert result["stamp"] is None and ledger.plan_stamp() is None and ledger.done() == set()


# --- integration: a real snapshot round trip on HydraDB ------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_snapshot_round_trip_on_hydradb(tmp_path: Path) -> None:
    from selfgraph import HydraDBStore, SelfGraph

    from tracer import settings  # noqa: F401  (loads .env)

    bolt = os.environ.get("HYDRADB_BOLT_URI", "bolt://127.0.0.1:7687")
    store = HydraDBStore(bolt, auth=("neo4j", os.environ["HYDRADB_TOKEN"]))
    src_ns, dst_ns = f"tracer-e3-it-{uuid.uuid4().hex[:6]}", f"tracer-e3-it-{uuid.uuid4().hex[:6]}"
    out = tmp_path / "graph.jsonl"
    facts = {
        "entities": [{"type": "Person", "name": "Jane Doe"}, {"type": "Org", "name": "Acme"}],
        "relations": [
            {
                "from_entity": "person:jane-doe",
                "type": "CEO_OF",
                "to_entity": "org:acme",
                "evidence": [{"quote": "Jane"}],
            }
        ],
    }
    async with SelfGraph(store, namespace=src_ns) as src, SelfGraph(store, namespace=dst_ns) as dst:
        try:
            await src.insert.text("Jane Doe runs Acme.", source_id="a1", facts=facts, resolver="exact")
            src_ledger, dst_ledger = Ledger(tmp_path / "src.jsonl"), Ledger(tmp_path / "dst.jsonl")
            src_ledger.set_plan_stamp("p", 1)
            src_ledger.mark("a1")
            await snap.export(src, src_ns, out, src_ledger)
            await snap.restore(dst, dst_ns, out, dst_ledger)
            a, b = await st.graph_stats(src, src_ns), await st.graph_stats(dst, dst_ns)
            assert {**a, "namespace": ""} == {**b, "namespace": ""} and a["relations"]["current"] == 1
            assert dst_ledger.done() == {"a1"} and dst_ledger.plan_stamp() == "p"
            with pytest.raises(snap.Refused):
                await snap.restore(dst, dst_ns, out, dst_ledger)
        finally:
            await src.drop_namespace()
            await dst.drop_namespace()
