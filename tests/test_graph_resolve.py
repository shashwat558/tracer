"""E2 entity resolution: normaliser table, rules, judge batching and caching, graph merges. No network."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from selfgraph import Extraction
from selfgraph import ids as sg_ids
from selfgraph.models import EntityInput, RelationInput

from tracer import llm
from tracer.graph import resolve as rs
from tracer.graph.resolve import Mention, Node, Pair, normalize_name, plan_resolution

MODEL = "gemini/gemini-3.5-flash-lite"

# --- normalisation table ------------------------------------------------------------------------------------

SAME = [
    (
        "Org",
        ["Apple Inc.", "Apple", "APPLE", "apple inc", "Apple, Inc.", "Apple Corp", "Apple's", "Apple Ltd"],
    ),
    (
        "Location",
        ["U.S.", "US", "U.S", "United States", "the United States", "USA", "United States of America"],
    ),
    ("Org", ["The New York Times", "New York Times", "new  york   times"]),
    ("Org", ["McKinsey & Company", "McKinsey", "McKinsey & Co."]),
    ("Org", ["Amazon.com", "Amazon", "Amazon.com, Inc."]),
    ("Org", ["@NFL", "NFL"]),
    ("Person", ["Sam Bankman-Fried", "Sam Bankman Fried", "SAM BANKMAN-FRIED", "Sam Bankman–Fried"]),
    ("Person", ["O'Brien", "O’Brien", "OBrien"]),
    ("Location", ["Washington, D.C.", "Washington DC", "Washington, DC"]),
    ("Location", ["European Union", "EU", "E.U."]),
    ("Event", ["The Kennedy Center Honors", "Kennedy Center Honors"]),
    ("Product", ["iPhone™", "iPhone", "IPHONE"]),
]

DIFFERENT = [
    ("Org", "OpenAI", "Open Text"),
    ("Org", "Apple", "Apple Music"),
    ("Org", "Baltimore Ravens", "Baltimore Orioles"),
    ("Event", "2017 World Series", "World Series"),
    ("Product", "Pixel 8", "Pixel 8 Pro"),
    ("Person", "US", "United States"),  # the variant table is not for people
    ("Product", "Apple Inc", "Apple"),  # company suffixes are folded for Org only
]


@pytest.mark.parametrize(("etype", "names"), SAME)
def test_same_key(etype: str, names: list[str]) -> None:
    assert len({normalize_name(n, etype) for n in names}) == 1, [normalize_name(n, etype) for n in names]


@pytest.mark.parametrize(("etype", "a", "b"), DIFFERENT)
def test_different_key(etype: str, a: str, b: str) -> None:
    assert normalize_name(a, etype) != normalize_name(b, etype)


def test_expected_keys() -> None:
    assert normalize_name("Apple Inc.", "Org") == "apple"
    assert normalize_name("U.S.", "Location") == "united states"
    assert normalize_name("Google's", "Org") == "google"
    assert normalize_name("The", "Org") == "the"  # a bare "The" is not stripped to nothing
    assert normalize_name("Group", "Org") == "group"  # nor a bare suffix
    assert normalize_name("Acme", "company") == normalize_name("Acme Corp", "Organization")  # type synonyms


@pytest.mark.parametrize(
    "name", [n for _, ns in SAME for n in ns] + ["A's", "St. Louis", "C++", "Bard’s Tale", "  ", "...", "--"]
)
@pytest.mark.parametrize("etype", ["Org", "Person", "Location", "Other"])
def test_normalize_is_idempotent(name: str, etype: str) -> None:
    once = normalize_name(name, etype)
    assert normalize_name(once, etype) == once


def test_our_key_agrees_with_selfgraph_suffix_folding() -> None:
    """SelfGraph folds Acme Inc / Acme Corp / ACME into one id: our key must fold them the same way."""
    names = ["Acme Inc", "Acme Corp", "ACME", "Acme Holdings", "The Acme Group"]
    assert len({sg_ids.entity_id("Org", n) for n in names}) == 1
    assert len({normalize_name(n, "Org") for n in names}) == 1
    assert set(rs.COMPANY_SUFFIXES) <= set(sg_ids._ENTITY_SUFFIXES)


# --- the plan -----------------------------------------------------------------------------------------------


def m(etype: str, name: str, *aliases: str, art: str = "a1") -> Mention:
    return Mention(etype, name, tuple(aliases), art)


def run(mentions: Sequence[Mention], **kw: Any) -> rs.ResolutionPlan:
    import asyncio

    return asyncio.run(plan_resolution(mentions, **kw))


def roots(plan: rs.ResolutionPlan) -> dict[str, set[str]]:
    """canonical name -> names in its group."""
    return {g.canonical: set(g.names) for g in plan.groups()}


def same(plan: rs.ResolutionPlan, etype: str, a: str, b: str) -> bool:
    na, nb = (etype, normalize_name(a, etype)), (etype, normalize_name(b, etype))
    return plan.root(na) == plan.root(nb)


def test_normalise_rename_and_abbreviation_table() -> None:
    plan = run(
        [m("Location", "U.S.", art="a1"), m("Location", "United States", art="a2"), m("Location", "US")]
    )
    assert plan.surface[("Location", "united states")] == "United States"  # the full form wins
    counts = plan.counts()
    assert counts["entities_selfgraph_ids"] == 3 and counts["entities_after_resolution"] == 1
    assert counts["merges_by_rule"] == {"normalise": 1, "abbreviation": 1, "alias": 0, "llm": 0}


def test_openai_is_not_open_text() -> None:
    mentions = [m("Org", "OpenAI"), m("Org", "Open Text", art="a2")]
    assert not same(run(mentions), "Org", "OpenAI", "Open Text")

    async def says_no(pairs: Sequence[Pair], names: Any, context: Any) -> dict[Pair, bool]:
        return dict.fromkeys(pairs, False)

    assert not same(run(mentions, judge=says_no), "Org", "OpenAI", "Open Text")


def test_alias_merge_and_survivor() -> None:
    plan = run([
        m("Org", "Federal Reserve", "Fed", art="a1"),
        m("Org", "Fed", art="a2"),
        m("Person", "Jared Goff", "Goff", art="a3"),
        m("Person", "Goff", art="a3"),
    ])  # fmt: skip
    assert same(plan, "Org", "Fed", "Federal Reserve")
    assert plan.surface[plan.root(("Org", "fed"))] == "Federal Reserve"  # multi-word name survives
    assert plan.surface[plan.root(("Person", "goff"))] == "Jared Goff"
    assert ("org:federal-reserve", "org:fed") in plan.merge_pairs()
    assert [mg.rule for mg in plan.merges] == ["alias", "alias"]


def test_bare_person_name_needs_the_same_article() -> None:
    plan = run([m("Person", "Jared Goff", "Goff", art="a1"), m("Person", "Goff", art="a2")])
    assert not same(plan, "Person", "Goff", "Jared Goff")


def test_ambiguous_alias_is_not_merged_and_is_dropped_before_insert() -> None:
    mentions = [
        m("Org", "Baltimore Ravens", "Baltimore", "Ravens", art="a1"),
        m("Org", "Baltimore Orioles", "Baltimore", "Orioles", art="a2"),
        m("Org", "Baltimore", art="a3"),
    ]
    plan = run(mentions)
    assert not same(plan, "Org", "Baltimore Ravens", "Baltimore Orioles")
    assert not same(plan, "Org", "Baltimore", "Baltimore Ravens")
    assert ("Org", "baltimore") in plan.ambiguous_aliases
    out = plan.rewrite(Extraction(entities=[EntityInput(type="Org", name="Baltimore Ravens",
                                                        aliases=["Baltimore", "Ravens"])]))  # fmt: skip
    assert out.entities[0].aliases == ["Ravens"]


def test_numbered_events_never_merge_on_a_shared_alias() -> None:
    plan = run([m("Event", "2017 World Series", "World Series"), m("Event", "World Series", art="a2")])
    assert not same(plan, "Event", "2017 World Series", "World Series")


def test_acronym_merge() -> None:
    plan = run([
        m("Org", "Commodity Futures Trading Commission", art="a1"),
        m("Org", "CFTC", art="a2"),
        m("Other", "Week in Review"), m("Other", "WR", art="a2"),  # not for the Other bag
        m("Person", "Sam Bankman-Fried"), m("Person", "SBF", art="a2"),  # nor for people
    ])  # fmt: skip
    assert same(plan, "Org", "CFTC", "Commodity Futures Trading Commission")
    assert [mg.rule for mg in plan.merges] == ["abbreviation"]
    assert not same(plan, "Other", "WR", "Week in Review")
    assert not same(plan, "Person", "SBF", "Sam Bankman-Fried")


def test_acronym_with_two_expansions_is_skipped() -> None:
    plan = run([m("Org", "Federal Trade Commission"), m("Org", "Fair Trade Council"), m("Org", "FTC")])
    assert plan.merges == []


def test_no_merges_across_types() -> None:
    seen: list[Pair] = []

    async def says_yes(pairs: Sequence[Pair], names: Any, context: Any) -> dict[Pair, bool]:
        seen.extend(pairs)
        return dict.fromkeys(pairs, True)

    plan = run(
        [
            m("Org", "Apple", "AAPL"),
            m("Product", "Apple", "AAPL", art="a2"),
            m("Org", "Getty Images"),
            m("Location", "Getty", art="a2"),
            m("Location", "U.S."),
            m("Org", "US", art="a3"),
            m("Org", "Getty", art="a4"),
        ],
        judge=says_yes,
    )
    assert seen and all(p.type in {"Org", "Location", "Product"} for p in seen)
    for g in plan.groups():  # every name in a group normalises within the group's own type
        assert all((g.type, normalize_name(n, g.type)) in plan.surface for n in g.names)
    assert {plan.root(n)[0] for n in plan.surface if n[0] == "Org"} == {"Org"}
    assert plan.root(("Org", "apple")) != plan.root(("Product", "apple"))
    assert plan.root(("Location", "getty")) != plan.root(("Org", "getty images"))
    assert plan.root(("Location", "united states")) != plan.root(("Org", "united states"))
    assert len(plan.groups()) == 6


def test_judge_gets_capped_close_pairs_and_merges_yes_verdicts() -> None:
    asked: list[list[Pair]] = []

    async def judge(pairs: Sequence[Pair], names: dict[Node, str], context: Any) -> dict[Pair, bool]:
        asked.append(list(pairs))
        assert all(names[(p.type, p.a)] and names[(p.type, p.b)] for p in pairs)
        return {p: p.b == "getty images" or p.a == "getty images" for p in pairs}

    plan = run(
        [m("Org", "Getty"), m("Org", "Getty Images", art="a2"), m("Org", "Mariners"), m("Org", "Marlins"),
         m("Org", "Totally Unrelated")],
        judge=judge,
        max_judged=1,
    )  # fmt: skip
    assert len(asked) == 1 and len(asked[0]) == 1  # capped
    assert plan.judge.candidates >= 2 and plan.judge.skipped_over_cap == plan.judge.candidates - 1
    assert same(plan, "Org", "Getty", "Getty Images")
    assert [mg.rule for mg in plan.merges] == ["llm"]


def test_plan_is_deterministic_and_rewrite_idempotent() -> None:
    mentions = [
        m("Org", "Apple Inc.", "Apple"), m("Org", "APPLE", art="a2"), m("Org", "Federal Reserve", "Fed"),
        m("Org", "Fed", art="a2"), m("Location", "U.S."), m("Location", "United States", art="a2"),
    ]  # fmt: skip
    a, b = run(mentions), run(list(reversed(mentions)))
    assert (a.surface, a.parent, a.merge_pairs()) == (b.surface, b.parent, b.merge_pairs())

    ex = Extraction(
        entities=[
            EntityInput(type="Org", name="APPLE"),
            EntityInput(type="Org", name="Apple Inc."),
            EntityInput(type="Location", name="U.S."),
            EntityInput(id="article:x", type="Article", name="APPLE"),
        ],
        relations=[
            RelationInput(from_entity="org:apple", type="LOCATED_IN", to_entity="location:u-s"),
        ],
    )
    once = a.rewrite(ex)
    assert once.model_dump() == a.rewrite(once).model_dump()
    names = {e.name for e in once.entities}
    assert names == {"Apple Inc.", "United States", "APPLE"}  # explicit-id entity untouched
    assert [(r.from_entity, r.to_entity) for r in once.relations] == [("org:apple", "location:united-states")]
    us = next(e for e in once.entities if e.type == "Location")
    assert "U.S." in us.aliases


# --- LLMJudge through tracer/llm.py -------------------------------------------------------------------------


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, Any]]:
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(f"models:\n  {MODEL}: {{input: 0.0, output: 0.0}}\n")
    monkeypatch.setenv("TRACER_PRICING_PATH", str(pricing))
    monkeypatch.setenv("TRACER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TRACER_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("EXTRACT_MODEL", MODEL)
    monkeypatch.delenv("RESOLVE_MODEL", raising=False)
    monkeypatch.delenv("LLM_MAX_RPM", raising=False)
    calls: list[dict[str, Any]] = []

    async def acompletion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        n = kwargs["messages"][-1]["content"].count("type=")
        body = json.dumps({"verdicts": [{"id": i, "same": i % 2 == 0} for i in range(n)]})
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=body))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10),
        )

    monkeypatch.setattr(llm.litellm, "acompletion", acompletion)
    monkeypatch.setattr(llm.litellm, "token_counter", lambda **_: 100)
    llm.reset_spend()
    return calls


def _pairs(n: int) -> tuple[list[Pair], dict[Node, str]]:
    pairs = [Pair("Org", f"a{i}", f"b{i}", 0.9) for i in range(n)]
    names = {(p.type, k): k.upper() for p in pairs for k in (p.a, p.b)}
    return pairs, names


@pytest.mark.asyncio
async def test_llm_judge_batches_logs_and_caches(fake_llm: list[dict[str, Any]], tmp_path: Path) -> None:
    pairs, names = _pairs(7)
    judge = rs.LLMJudge(run_id="r1", batch_size=3)
    verdicts = await judge(pairs, names, {})
    assert len(fake_llm) == 3  # 7 pairs, 3 per call
    assert [verdicts[p] for p in pairs] == [True, False, True, True, False, True, True]
    log = [json.loads(x) for x in (tmp_path / "runs" / "r1" / "calls.jsonl").read_text().splitlines()]
    assert {x["purpose"] for x in log} == {"resolve"}

    again = await rs.LLMJudge(run_id="r2", batch_size=3)(pairs, names, {})
    assert again == verdicts and len(fake_llm) == 3  # every batch was a cache hit
    stats = rs.judge_call_stats("r2")
    assert stats == {"calls": 0, "cache_hits": 3, "cost_usd": 0.0}


@pytest.mark.asyncio
async def test_llm_judge_stops_on_quota(monkeypatch: pytest.MonkeyPatch, fake_llm: list[Any]) -> None:
    calls = 0

    async def quota(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise llm.QuotaExhausted("429 on a per-day quota")
        return rs.Verdicts(verdicts=[rs.Verdict(id=0, same=True)])

    monkeypatch.setattr(rs, "acomplete_json", quota)
    pairs, names = _pairs(5)
    judge = rs.LLMJudge(run_id="r1", batch_size=2)
    verdicts = await judge(pairs, names, {})
    assert calls == 2 and judge.quota and verdicts == {pairs[0]: True}


def test_judge_prompt_is_stable_and_one_line_per_name() -> None:
    pairs, names = _pairs(2)
    names[("Org", "a0")] = 'Evil\nname "quoted"'
    text = rs.judge_prompt(pairs, names, {("Org", "a0"): "line one\nline two"})
    assert text == rs.judge_prompt(pairs, names, {("Org", "a0"): "line one\nline two"})
    assert len(text.splitlines()) == 1 + 3 * len(pairs)


# --- applying merges to the graph ---------------------------------------------------------------------------


class FakeEntities:
    def __init__(self, ids: set[str]) -> None:
        self.ids = set(ids)
        self.merged: list[tuple[str, str]] = []

    async def get(self, eid: str) -> Any:
        return SimpleNamespace(id=eid) if eid in self.ids else None

    async def merge(self, survivor: str, absorbed: str) -> Any:
        assert survivor in self.ids and absorbed in self.ids
        self.ids.discard(absorbed)
        self.merged.append((survivor, absorbed))
        return SimpleNamespace(merges=[SimpleNamespace(id=f"entitymerge:{len(self.merged)}")])


@pytest.mark.asyncio
async def test_apply_merges_is_idempotent() -> None:
    plan = await plan_resolution(
        [m("Org", "Federal Reserve", "Fed"), m("Org", "Fed", art="a2"), m("Org", "Lone Org")]
    )
    graph = SimpleNamespace(entities=FakeEntities({"org:federal-reserve", "org:fed", "org:lone-org"}))
    first = await rs.apply_merges(graph, plan)
    assert [(a.survivor, a.absorbed, a.merge_id, a.status) for a in first] == [
        ("org:federal-reserve", "org:fed", "entitymerge:1", "merged")
    ]
    second = await rs.apply_merges(graph, plan)
    assert [a.status for a in second] == ["already_merged"] and len(graph.entities.merged) == 1


@pytest.mark.asyncio
async def test_apply_merges_skips_missing_survivor_and_survives_errors() -> None:
    plan = await plan_resolution(
        [
            m("Org", "Federal Reserve", "Fed"),
            m("Org", "Fed", art="a2"),
            m("Org", "Major League Baseball", "MLB"),
            m("Org", "MLB", art="a2"),
        ]
    )

    class Broken(FakeEntities):
        async def merge(self, survivor: str, absorbed: str) -> Any:
            raise RuntimeError("certified relation")

    graph = SimpleNamespace(entities=Broken({"org:fed", "org:major-league-baseball", "org:mlb"}))
    statuses = {a.absorbed: a.status for a in await rs.apply_merges(graph, plan)}
    assert statuses == {"org:fed": "missing_survivor", "org:mlb": "error"}


# --- audit --------------------------------------------------------------------------------------------------


def test_audit_is_seeded_and_lists_merged_entities_only() -> None:
    mentions = [m("Org", f"Team {c}", f"T{c}", art=f"a{c}") for c in "abcdef"]
    mentions += [m("Org", f"T{c}", art=f"b{c}") for c in "abcdef"] + [m("Org", "Lonely")]
    plan = run(mentions)
    texts = {f"a{c}": f"Yesterday Team {c} won. More text." for c in "abcdef"}
    one = rs.audit_markdown(plan, texts, n=3, seed=1, header="HEADER")
    assert one == rs.audit_markdown(plan, texts, n=3, seed=1, header="HEADER")
    rows = [line for line in one.splitlines() if line.startswith("| ") and line[2].isdigit()]
    assert len(rows) == 3 and "HEADER" in one and "Lonely" not in one
    assert "Yesterday Team" in one and "alias" in one


# --- build integration --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_build_with_plan_inserts_exact(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tests.test_graph_extract import FakeLLM, _article
    from tracer.graph import extract as ex
    from tracer.graph.build import build, prefetch, replay

    monkeypatch.setenv("TRACER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("EXTRACT_MODEL", MODEL)
    arts = [_article(i) for i in range(3)]

    async def extract(a: Any) -> tuple[ex.ExtractRecord, bool]:
        if a.id == arts[2].id:
            raise llm.QuotaExhausted("429 on a per-day quota")
        return await ex.extract_article(a, llm=FakeLLM())

    fetched = await prefetch(arts, extract, concurrency=1)
    records = [r[0] for r in fetched.values() if not isinstance(r, BaseException)]
    assert len(records) == 2 and isinstance(fetched[arts[2].id], llm.QuotaExhausted)
    plan = await plan_resolution(rs.mentions_from(records))

    calls: list[dict[str, Any]] = []

    class Graph:
        insert = SimpleNamespace()

    async def text(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return SimpleNamespace(warnings=[])

    graph = Graph()
    graph.insert.text = text  # type: ignore[attr-defined]
    report = await build(arts, graph, extract=replay(fetched), resolve=plan, resolver="exact")
    assert report.inserted == 2 and report.quota
    assert {c["resolver"] for c in calls} == {"exact"}
    names = {e["name"] for e in calls[0]["facts"]["entities"]}
    assert "Acme Corp" in names  # "Acme Corp" (alias "Acme"): its key's canonical surface


def test_merges_never_chain_two_distinct_people() -> None:
    async def says_yes(pairs: Sequence[Pair], names: Any, context: Any) -> dict[Pair, bool]:
        return dict.fromkeys(pairs, True)

    plan = run(
        [m("Person", "Chad Pennington"), m("Person", "Cole Pennington"), m("Person", "Pennington")],
        judge=says_yes,
    )
    assert not same(plan, "Person", "Chad Pennington", "Cole Pennington")
    assert plan.judge.refused == 1 and len(plan.merges) == 1
