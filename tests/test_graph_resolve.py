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
    ("Person", "US", "United States"),  # the variant table is only for places and organisations
    ("Product", "US", "United States"),
    ("Other", "UN", "United Nations"),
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

    second = rs.LLMJudge(run_id="r2", batch_size=3)
    assert await second(pairs, names, {}) == verdicts and len(fake_llm) == 3
    assert second.cached_pairs == 7  # per-pair verdict cache: nothing sent at all

    rs.verdict_cache_path().unlink()  # without it, tracer/llm.py's response cache still answers every batch
    assert await rs.LLMJudge(run_id="r3", batch_size=3)(pairs, names, {}) == verdicts
    assert len(fake_llm) == 3
    assert rs.judge_call_stats("r3") == {"calls": 0, "cache_hits": 3, "cost_usd": 0.0}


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
    mentions = [m("Org", f"Team {c}", f"Squad{c}", art=f"a{c}") for c in "abcdef"]
    mentions += [m("Org", f"Squad{c}", art=f"b{c}") for c in "abcdef"] + [m("Org", "Lonely")]
    plan = run(mentions)
    texts = {f"a{c}": f"Yesterday Team {c} won. More text." for c in "abcdef"}
    one = rs.audit_markdown(plan, texts, n=3, seed=1, header="HEADER")
    assert one == rs.audit_markdown(plan, texts, n=3, seed=1, header="HEADER")
    rows = [line for line in one.splitlines() if line.startswith("| ") and line[2].isdigit()]
    assert len(rows) == 3 and "HEADER" in one and "Lonely" not in one
    assert "Yesterday Team" in one and "alias" in one


# --- build integration --------------------------------------------------------------------------------------


class _Graph:
    """insert.text and entities.get/merge recorders, enough for build_resolved."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.insert = SimpleNamespace(text=self._text)
        self.entities = FakeEntities(set())

    async def _text(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        for e in kwargs["facts"]["entities"]:
            self.entities.ids.add(e.get("id") or sg_ids.entity_id(e["type"], e["name"]))
        return SimpleNamespace(warnings=[])


def _build_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[Any]:
    from tests.test_graph_extract import _article

    monkeypatch.setenv("TRACER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TRACER_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("EXTRACT_MODEL", MODEL)
    return [_article(i) for i in range(3)]


async def _extract(a: Any) -> Any:
    from tests.test_graph_extract import FakeLLM
    from tracer.graph import extract as ex

    return await ex.extract_article(a, llm=FakeLLM())


@pytest.mark.asyncio
async def test_build_inserts_nothing_under_a_partial_plan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tracer.graph.build import EXIT_QUOTA, Ledger, build_resolved, exit_code

    arts = _build_env(monkeypatch, tmp_path)

    async def extract(a: Any) -> Any:
        if a.id == arts[1].id:
            raise llm.QuotaExhausted("429 on a per-day quota")
        return await _extract(a)

    graph, ledger = _Graph(), Ledger(tmp_path / "ledger" / "ns.jsonl")
    report, resolution = await build_resolved(arts, graph, extract=extract, ledger=ledger, existing=set())
    assert report.inserted == 0 and report.quota and resolution is None
    assert report.remaining == 3 and exit_code(report) == EXIT_QUOTA
    assert graph.calls == [] and graph.entities.merged == [] and ledger.plan_stamp() is None


@pytest.mark.asyncio
async def test_build_resolved_inserts_exact_and_stamps_the_plan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tracer.graph.build import Ledger, PlanMismatch, build_resolved

    arts = _build_env(monkeypatch, tmp_path)
    graph, ledger = _Graph(), Ledger(tmp_path / "ledger" / "ns.jsonl")
    report, resolution = await build_resolved(
        arts, graph, extract=_extract, ledger=ledger, existing=set(), done=set()
    )
    assert report.inserted == 3 and resolution is not None
    assert {c["resolver"] for c in graph.calls} == {"exact"}
    assert "Acme Corp" in {e["name"] for e in graph.calls[0]["facts"]["entities"]}
    assert ledger.plan_stamp() == resolution["plan"]

    # the same target set and plan: allowed (nothing new to insert)
    ids = {a.id for a in arts}
    report2, _ = await build_resolved(arts, graph, extract=_extract, ledger=ledger, existing=ids, done=ids)
    assert report2.inserted == 0 and report2.skipped_existing == 3

    # growing or shrinking the target set into this namespace is refused before any write
    n_calls = len(graph.calls)
    with pytest.raises(PlanMismatch, match="outside"):
        await build_resolved(arts[:2], graph, extract=_extract, ledger=ledger, existing=ids, done=ids)
    with pytest.raises(PlanMismatch, match="different resolution plan"):
        ledger.set_plan_stamp("something-else", 3)
        await build_resolved(arts, graph, extract=_extract, ledger=ledger, existing=ids, done=ids)
    assert len(graph.calls) == n_calls


def test_merges_never_chain_two_distinct_people() -> None:
    async def says_yes(pairs: Sequence[Pair], names: Any, context: Any) -> dict[Pair, bool]:
        return dict.fromkeys(pairs, True)

    plan = run(
        [m("Person", "Chad Pennington"), m("Person", "Cole Pennington"), m("Person", "Pennington")],
        judge=says_yes,
    )
    assert not same(plan, "Person", "Chad Pennington", "Cole Pennington")
    assert plan.judge.refused == 1 and len(plan.merges) == 1


def test_usable_alias() -> None:
    assert rs.usable_alias("braves", "atlanta braves")  # one-word nickname
    assert rs.usable_alias("goff", "jared goff")
    assert rs.usable_alias("sbf", "sam bankman fried")
    assert not rs.usable_alias("go 3", "surface go 3")  # number fragment
    assert not rs.usable_alias("la", "los angeles dodgers")  # two-letter fragment
    assert not rs.usable_alias("laptop go 3 pro", "surface laptop go 3 pro")  # tail that drops the head word
    assert rs.usable_alias("surface laptop", "surface laptop go 3 pro")  # keeps the head word


def test_short_alias_fragment_does_not_merge_products() -> None:
    plan = run([
        m("Product", "Microsoft Surface Laptop Go 3", "Go 3", art="a1"),
        m("Product", "Surface Go 3", "Go 3", art="a2"),
    ])  # fmt: skip
    assert not same(plan, "Product", "Surface Go 3", "Microsoft Surface Laptop Go 3")


def test_two_incompatible_one_word_names_never_join() -> None:
    async def says_yes(pairs: Sequence[Pair], names: Any, context: Any) -> dict[Pair, bool]:
        return dict.fromkeys(pairs, True)

    plan = run([m("Org", "Mustangs", "SMU"), m("Org", "SMU", art="a2")], judge=says_yes)
    assert not same(plan, "Org", "Mustangs", "SMU") and plan.judge.refused >= 1


def test_plan_fingerprint_tracks_the_article_set() -> None:
    base = [m("Location", "U.S.", art="a1"), m("Location", "United States", art="a2")]
    assert run(base).fingerprint() == run(list(reversed(base))).fingerprint()
    assert run(base[:1]).fingerprint() != run(base).fingerprint()  # surface changes as articles are added


@pytest.mark.asyncio
async def test_llm_judge_caches_verdicts_per_pair(fake_llm: list[dict[str, Any]]) -> None:
    pairs, names = _pairs(4)
    await rs.LLMJudge(run_id="r1", batch_size=10)(pairs, names, {})
    assert len(fake_llm) == 1
    more, more_names = _pairs(6)  # two new pairs; the batch changes, the old four are cached per pair
    judge = rs.LLMJudge(run_id="r2", batch_size=10)
    out = await judge(more, more_names, {})
    assert len(fake_llm) == 2 and judge.cached_pairs == 4
    assert fake_llm[1]["messages"][-1]["content"].count("type=") == 2
    assert set(out) == set(more)


# --- build: the full plan or nothing, and stamps that say how a namespace was built --------------------


async def _getty_extract(a: Any) -> Any:
    """A cached-style record whose entities give the judge one candidate pair (Getty / Getty Images)."""
    record, cached = await _extract(a)
    ents = [{"type": "Org", "name": "Getty"}, {"type": "Org", "name": "Getty Images"}]
    return record.model_copy(update={"extraction": {"entities": ents, "relations": []}}), cached


class _StubJudge:
    def __init__(self, *, quota: str | None) -> None:
        self.quota_on_call = quota
        self.quota: str | None = None
        self.calls = 0

    async def __call__(self, pairs: Sequence[Pair], names: Any, context: Any) -> dict[Pair, bool]:
        self.calls += 1
        self.quota = self.quota_on_call
        return {}  # stopped before answering anything (quota), or its only batch was skipped


@pytest.mark.parametrize(("quota", "code"), [("429 on a per-day quota", 75), (None, 1)])
@pytest.mark.asyncio
async def test_build_writes_nothing_when_the_judge_does_not_finish(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, quota: str | None, code: int
) -> None:
    from tracer.graph.build import Ledger, build_resolved, exit_code

    arts = _build_env(monkeypatch, tmp_path)
    graph, ledger, judge = _Graph(), Ledger(tmp_path / "ledger" / "ns.jsonl"), _StubJudge(quota=quota)
    report, summary = await build_resolved(
        arts, graph, extract=_getty_extract, ledger=ledger, existing=set(), judge=judge
    )
    assert judge.calls == 1 and summary is not None and summary["judge"]["unanswered"] == 1
    assert report.inserted == 0 and report.remaining == 3 and exit_code(report) == code
    assert (report.quota is not None) == (quota is not None) and report.judge_unanswered == 1
    assert graph.calls == [] and graph.entities.merged == [] and ledger.plan_stamp() is None


@pytest.mark.asyncio
async def test_stale_stamp_is_deleted_when_the_namespace_is_empty(tmp_path: Path) -> None:
    from tracer.graph.build import Ledger, completed_articles

    ledger = Ledger(tmp_path / "ns.jsonl")
    ledger.set_plan_stamp("old-plan", 20)

    class Empty:
        rows: list[dict[str, str]] = []

    async def run_cypher(query: str, params: dict[str, Any]) -> Empty:
        return Empty()

    assert await completed_articles(SimpleNamespace(run_cypher=run_cypher), "ns", ledger) == (set(), set())
    assert ledger.plan_stamp() is None


@pytest.mark.asyncio
async def test_resolved_and_unresolved_builds_never_share_a_namespace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tracer.graph.build import NO_RESOLVE, Ledger, PlanMismatch, build_resolved, build_unresolved

    arts = _build_env(monkeypatch, tmp_path)
    ids = {a.id for a in arts}
    fetched: list[str] = []

    async def counting_extract(a: Any) -> Any:
        fetched.append(a.id)
        return await _extract(a)

    # --no-resolve into an empty namespace stamps it before inserting
    ledger = Ledger(tmp_path / "ledger" / "e1.jsonl")
    report = await build_unresolved(arts, _Graph(), extract=counting_extract, ledger=ledger, existing=set())
    assert report.inserted == 3 and ledger.plan_stamp() == NO_RESOLVE

    # a resolved build on it is refused before any extraction or judge call
    fetched.clear()
    judge = _StubJudge(quota=None)
    with pytest.raises(PlanMismatch, match="without resolution"):
        await build_resolved(
            arts, _Graph(), extract=counting_extract, ledger=ledger, existing=ids, judge=judge
        )
    assert fetched == [] and judge.calls == 0

    # ... and so is one on a non-empty namespace with no stamp at all, or with articles outside its set
    unstamped = Ledger(tmp_path / "ledger" / "old.jsonl")
    with pytest.raises(PlanMismatch, match="before plans were stamped"):
        await build_resolved(arts, _Graph(), extract=counting_extract, ledger=unstamped, existing=ids)
    with pytest.raises(PlanMismatch, match="outside"):
        await build_resolved(arts[:1], _Graph(), extract=counting_extract, ledger=ledger, existing=ids)
    assert fetched == []

    # vice versa: --no-resolve on a namespace built with resolution
    resolved = Ledger(tmp_path / "ledger" / "e2.jsonl")
    _, summary = await build_resolved(arts, _Graph(), extract=_extract, ledger=resolved, existing=set())
    assert summary is not None and resolved.plan_stamp() == summary["plan"]
    graph = _Graph()
    with pytest.raises(PlanMismatch, match="with entity resolution"):
        await build_unresolved(arts, graph, extract=_extract, ledger=resolved, existing=ids)
    assert graph.calls == [] and resolved.plan_stamp() == summary["plan"]
