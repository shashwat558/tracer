"""tracer.pipeline.ask with fakes: no HydraDB, no model, no network.

The graph side is faked by patching E6's `retrieve_graph` and `load_index`; the BM25 fallback is a real
:class:`LexicalIndex` over three made-up articles.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tracer import llm, pipeline
from tracer.answer.prompt import ANSWER_SYSTEM, INSUFFICIENT, AnswerOutput
from tracer.ingest.articles import Article
from tracer.ingest.chunk import chunk_article
from tracer.retrieve import seed as seed_mod
from tracer.retrieve import traverse
from tracer.retrieve.planner import Entity, Plan
from tracer.retrieve.seed import ArticleInfo
from tracer.retrieve.traverse import Evidence, GraphPath, Hop, Retrieval


def _article(aid: str, title: str, body: str, day: int) -> Article:
    return Article(
        id=aid, title=title, source="Example News", published_at=datetime(2024, 1, day, tzinfo=UTC),
        category="business", url=f"https://example.com/{aid}", body=body,
    )  # fmt: skip


ARTICLES = [
    _article("x1", "Acme names new chief", "Acme Corp named John Roe chief executive on Monday.", 10),
    _article("x2", "Rain in Springfield", "Heavy rain flooded Springfield streets overnight.", 11),
    _article("x3", "Beta Labs funding", "Beta Labs raised new funding from Gamma Fund.", 12),
]


def _result(inp: int, out: int) -> llm.LLMResult:
    return llm.LLMResult("{}", "fake/model", inp, out, 0.001, None, 0.01, False, "k")


class FakeLLM:
    """Plays both PLAN_MODEL (returns `plan`) and ANSWER_MODEL (returns `answer`); records calls."""

    def __init__(self, plan: Plan | Exception | None = None, answer: dict[str, Any] | None = None) -> None:
        self.plan = (
            plan if plan is not None else Plan(entities=[Entity(name="Acme")], question_type="inference")
        )
        self.answer = answer or {
            "answer": "John Roe",
            "citations": [{"article_id": "x1", "passage": "named"}],
        }
        self.calls: list[dict[str, Any]] = []

    def __call__(self, prompt: str, output: type[Any], **kw: Any) -> tuple[Any, list[llm.LLMResult]]:
        self.calls.append({"prompt": prompt, "output": output, **kw})
        if output is Plan:
            if isinstance(self.plan, Exception):
                raise self.plan
            return self.plan, [_result(50, 10)]
        return output.model_validate(self.answer), [_result(400, 30)]

    def answer_calls(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["output"] is AnswerOutput]


class FakeVector:
    def __init__(self) -> None:
        self.articles = {a.id: a for a in ARTICLES}
        self.chunks = [c for a in ARTICLES for c in chunk_article(a)]

    def retrieve(self, question: str, k: int | None = None) -> list[Any]:
        return [self.chunks[0], self.chunks[2]]


GRAPH_OK = Retrieval(
    mode="multi",
    question_type="inference",
    strategy="paths",
    paths=[
        GraphPath(
            nodes=["p:roe", "o:acme"],
            score=1.0,
            hops=[
                Hop(
                    from_entity="p:roe",
                    from_name="John Roe",
                    relation="CEO_OF",
                    to_entity="o:acme",
                    to_name="Acme",
                    relation_id="r1",
                    article_id="x1",
                    publisher="Example News",
                    date="2024-01-10",
                ),
                Hop(
                    from_entity="p:doe",
                    from_name="Jane Doe",
                    relation="CEO_OF",
                    to_entity="o:acme",
                    to_name="Acme",
                    relation_id="r0",
                    article_id="x1",
                    publisher="Example News",
                    date="2024-01-10",
                    superseded=True,
                ),
            ],
        )  # fmt: skip
    ],
    evidence=[
        Evidence(
            article_id="x1",
            publisher="Example News",
            date="2024-01-10",
            relation_id="r1",
            passage="Acme Corp named John Roe chief executive on Monday.",
            quote="named John Roe",
        )  # fmt: skip
    ],
)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[dict[str, Any]]:
    monkeypatch.setenv("TRACER_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("TRACER_RUN_ID", "t-run")
    state: dict[str, Any] = {"retrieval": GRAPH_OK, "hops": []}

    async def fake_retrieve(plan: Plan, *, store: Any, hops: Any = "multi", index: Any = None) -> Retrieval:
        state["hops"].append(hops)
        if isinstance(state["retrieval"], Exception):
            raise state["retrieval"]
        return state["retrieval"]  # type: ignore[no-any-return]

    async def fake_index(reader: Any, **kw: Any) -> Any:
        info = ArticleInfo("x1", "a:x1", "Acme names new chief", "Example News", None, "2024-01-10T00:00:00")
        return SimpleNamespace(articles={"x1": info})

    monkeypatch.setattr(traverse, "retrieve_graph", fake_retrieve)
    monkeypatch.setattr(seed_mod, "load_index", fake_index)
    yield state
    pipeline.set_default_pipeline(None)


def _pipeline(fake: FakeLLM) -> pipeline.Pipeline:
    graph = SimpleNamespace(edges_of=None, paths=None, namespace="fake")  # a GraphReader-shaped stub
    return pipeline.Pipeline(
        graph=graph,
        lexical=pipeline.LexicalIndex.from_articles(ARTICLES),
        vector=FakeVector(),
        llm_fn=fake,
    )


def _log_lines(tmp_path: Path) -> list[dict[str, Any]]:
    path = pipeline.pipeline_log_path("t-run")
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_graph_mode_answers_from_graph_evidence(env: dict[str, Any], tmp_path: Path) -> None:
    fake = FakeLLM()
    a = _pipeline(fake).ask("Who is Acme's chief executive?", "graph_multihop", question_id="q1")
    assert not a.fallback and a.fallback_reason is None and a.strategy == "paths"
    assert env["hops"] == ["multi"]
    assert a.answer == "John Roe" and [c.article_id for c in a.citations] == ["x1"]
    assert [h.from_ for h in a.path] == ["John Roe", "Jane Doe"]  # derived from the cited article's hops
    assert [s.claim for s in a.superseded] == ["Jane Doe CEO_OF Acme"]
    assert a.evidence[0].title == "Acme names new chief" and a.evidence[0].ref == "r1"
    assert set(a.timings_ms) == {"plan", "retrieve", "answer", "total"}
    assert a.tokens == {"input": 450, "output": 40} and a.llm_calls == 2
    assert [c["purpose"] for c in fake.calls] == ["plan", "answer"]
    assert all(c["run_id"] == "t-run" for c in fake.calls)
    line = _log_lines(tmp_path)[-1]
    assert line["question_id"] == "q1" and line["mode"] == "graph_multihop" and line["fallback"] is False
    assert line["question_hash"] == pipeline.question_hash("Who is Acme's chief executive?")
    dumped = a.model_dump()
    assert dumped["path"][0]["from"] == "John Roe"


def test_graph_1hop_uses_one_hop(env: dict[str, Any]) -> None:
    _pipeline(FakeLLM()).ask("Who is Acme's chief executive?", "graph_1hop")
    assert env["hops"] == [1]


@pytest.mark.parametrize(
    ("traverse_reason", "expected"),
    [("no_seed", "no_seed"), ("no_path", "no_path"), ("no_evidence", "empty_evidence")],
)
def test_graph_fallback_goes_to_bm25_and_is_logged(
    env: dict[str, Any], tmp_path: Path, caplog: pytest.LogCaptureFixture, traverse_reason: str, expected: str
) -> None:
    env["retrieval"] = Retrieval(mode="multi", question_type="inference", fallback_reason=traverse_reason)
    fake = FakeLLM()
    with caplog.at_level(logging.INFO, logger="tracer.pipeline"):
        a = _pipeline(fake).ask("Did heavy rain flood Springfield?", "graph_multihop")
    assert a.fallback and a.fallback_reason == expected and a.strategy == "bm25_fallback"
    assert a.evidence[0].article_id == "x2" and a.evidence[0].ref == "x2#0"  # BM25 passages, not graph
    assert a.path == []
    assert f"reason={expected}" in caplog.text
    line = _log_lines(tmp_path)[-1]
    assert line["fallback"] is True and line["fallback_reason"] == expected


def test_planner_default_fallback_skips_the_graph(env: dict[str, Any]) -> None:
    fake = FakeLLM(plan=llm.StructuredOutputError("bad plan", [_result(50, 10), _result(50, 10)]))
    a = _pipeline(fake).ask("Did heavy rain flood Springfield?", "graph_multihop")
    assert a.fallback_reason == "planner_default" and env["hops"] == []
    assert a.evidence and a.evidence[0].article_id == "x2"
    assert a.llm_calls == 3 and a.tokens["input"] == 500  # two failed plan attempts + the answer


def test_graph_error_falls_back(env: dict[str, Any]) -> None:
    env["retrieval"] = ConnectionError("HydraDB down")
    a = _pipeline(FakeLLM()).ask("Did heavy rain flood Springfield?", "graph_1hop")
    assert a.fallback_reason == "graph_error" and a.evidence[0].article_id == "x2"


def test_fallback_with_nothing_found_is_a_null_answer_without_answer_call(env: dict[str, Any]) -> None:
    env["retrieval"] = Retrieval(mode="multi", question_type="null", fallback_reason="no_seed")
    fake = FakeLLM()
    a = _pipeline(fake).ask("Zyzzyva quux?", "graph_multihop")
    assert a.answer == INSUFFICIENT and a.evidence == [] and a.citations == []
    assert fake.answer_calls() == []  # the null rule answers without a model call


def test_vector_mode_shares_the_skeleton_and_skips_the_planner(env: dict[str, Any]) -> None:
    fake = FakeLLM()
    p = _pipeline(fake)
    v = p.ask("Who is Acme's chief executive?", "vector_rag")
    g = p.ask("Who is Acme's chief executive?", "graph_multihop")
    assert [c["purpose"] for c in fake.calls] == ["answer", "plan", "answer"]
    assert not v.fallback and v.strategy == "vector" and v.path == [] and v.timings_ms["plan"] == 0.0
    assert [e.ref for e in v.evidence] == ["x1#0", "x3#0"]
    vec_call, graph_call = fake.answer_calls()
    assert vec_call["system"] == graph_call["system"] == ANSWER_SYSTEM
    assert vec_call["output"] is graph_call["output"] is AnswerOutput
    assert "Graph paths:\n(none)" in vec_call["prompt"] and "P1: John Roe" in graph_call["prompt"]
    assert v.model_fields_set >= {"answer", "mode"} and g.mode == "graph_multihop"


def test_fallback_stats_counts_per_mode_and_reason(env: dict[str, Any]) -> None:
    p = _pipeline(FakeLLM())
    p.ask("Who is Acme's chief executive?", "graph_multihop")
    env["retrieval"] = Retrieval(mode="multi", question_type="inference", fallback_reason="no_seed")
    p.ask("Did heavy rain flood Springfield?", "graph_multihop")
    p.ask("Did heavy rain flood Springfield?", "graph_multihop")
    p.ask("Did heavy rain flood Springfield?", "vector_rag")
    stats = pipeline.fallback_stats("t-run")
    assert stats["graph_multihop"] == {
        "questions": 3,
        "fallbacks": 2,
        "rate": 0.6667,
        "reasons": {"no_seed": 2},
    }
    assert stats["vector_rag"] == {"questions": 1, "fallbacks": 0, "rate": 0.0, "reasons": {}}


def test_module_ask_reuses_one_default_pipeline(env: dict[str, Any]) -> None:
    fake = FakeLLM()
    p = _pipeline(fake)
    pipeline.set_default_pipeline(p)
    assert pipeline.default_pipeline() is p
    pipeline.ask("Who is Acme's chief executive?", "graph_multihop")
    pipeline.ask("Who is Acme's chief executive?", "graph_1hop")
    assert pipeline.default_pipeline() is p and len(fake.answer_calls()) == 2
    pipeline.reset()
    assert pipeline.default_pipeline() is not p


def test_lexical_index_reuses_the_vector_retrievers_bm25(env: dict[str, Any]) -> None:
    from tracer.retrieve.bm25 import BM25Index

    vec = FakeVector()
    vec.bm25 = BM25Index([c.chunk_id for c in vec.chunks], [c.text for c in vec.chunks])  # type: ignore[attr-defined]
    p = pipeline.Pipeline(graph=SimpleNamespace(edges_of=None, paths=None), vector=vec, llm_fn=FakeLLM())
    assert p.lexical().bm25 is vec.bm25  # type: ignore[attr-defined]


def test_async_ask_from_another_loop(env: dict[str, Any]) -> None:
    import asyncio

    a = asyncio.run(_pipeline(FakeLLM()).aask("Who is Acme's chief executive?", "graph_multihop"))
    assert a.answer == "John Roe"


def test_unknown_mode_is_rejected(env: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="unknown mode"):
        _pipeline(FakeLLM()).ask("q", "graph_2hop")
