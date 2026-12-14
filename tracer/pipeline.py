"""Tracer's one entry point: ``ask(question, mode)``. The benchmark and the site call exactly this.

    from tracer.pipeline import ask
    a = ask("Who runs Acme now?", mode="graph_multihop")   # or "graph_1hop", "vector_rag"
    a.answer, a.path, a.citations, a.fallback_reason, a.timings_ms, a.tokens

Modes:

- ``graph_multihop``: plan (PLAN_MODEL) -> seed + traverse the graph with multi-hop paths (E6) -> answer.
- ``graph_1hop``: the same with direct relations only (the ablation).
- ``vector_rag``: the hybrid BM25 + dense retriever (E4) -> answer. No planner call.

All three answer through :func:`tracer.answer.generate.answer_question`: the same ANSWER_MODEL, prompt
skeleton, output parsing, evidence budget and null rule. Only the evidence block differs (graph paths and
graph passages, or retrieved chunks with no paths).

**Fallback (graph modes only).** When the graph gives nothing to answer from, the question goes to
**BM25 over the corpus passages** (the same chunks and the same :class:`~tracer.retrieve.bm25.BM25Index`
over the same indexed text as E4's hybrid retriever; never the dense retriever), top
:data:`~tracer.answer.prompt.MAX_PASSAGES` chunks. So a graph mode stays a graph system plus a lexical
safety net. Reasons, in the order they are checked:

- ``planner_default``: the planner's reply was invalid twice, so it returned its empty default plan;
- ``graph_error``: the graph could not be read (e.g. HydraDB is down);
- ``no_seed``: no plan entity or source matched a graph node;
- ``no_path``: seeds matched but no relation or path was found;
- ``empty_evidence``: paths were found but none had a quotable passage.

Every ``ask`` appends one line to ``runs/<run_id>/pipeline.jsonl`` (mode, question id and hash, fallback
and reason, evidence counts, timings, tokens) and :func:`fallback_stats` counts them, so V2 can report the
fallback rate per mode.

Process-wide state is lazy and reused across calls: one background event loop (the graph driver is bound
to it), one SelfGraph connection (namespace ``SELFGRAPH_NAMESPACE``), the graph index (E6's cache), the
BM25 passage index and the vector retriever. :func:`reset` drops them (tests, or after a graph rebuild).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Coroutine, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal, TypeVar

from pydantic import Field

from tracer import llm
from tracer.answer.generate import AnswerResult, JsonUsageLLM, answer_question, is_null
from tracer.answer.prompt import MAX_PASSAGES, AnswerOutput, EvidenceBlock, EvidenceItem, ShownHop
from tracer.ingest.articles import Article
from tracer.ingest.chunk import Chunk

log = logging.getLogger(__name__)

Mode = Literal["graph_multihop", "graph_1hop", "vector_rag"]
MODES: tuple[str, ...] = ("graph_multihop", "graph_1hop", "vector_rag")
FALLBACK_REASONS: tuple[str, ...] = ("planner_default", "graph_error", "no_seed", "no_path", "empty_evidence")
_TRAVERSE_REASON = {"no_seed": "no_seed", "no_path": "no_path", "no_evidence": "empty_evidence"}

T = TypeVar("T")


class Answer(AnswerOutput):
    """An answer plus everything V2 reports: mode, fallback, evidence shown, timings, tokens and cost."""

    question: str
    question_id: str | None = None
    question_hash: str
    mode: str
    fallback: bool = False
    fallback_reason: str | None = None
    strategy: str | None = None  # the graph strategy (E6), or "bm25_fallback" / "vector"
    evidence: list[EvidenceItem] = Field(default_factory=list)  # the passages shown to the model
    timings_ms: dict[str, float] = Field(default_factory=dict)  # plan, retrieve, answer, total
    tokens: dict[str, int] = Field(default_factory=dict)  # input, output (plan + answer calls)
    cost_usd: float = 0.0
    llm_calls: int = 0
    cached_calls: int = 0
    dropped: dict[str, int] = Field(default_factory=dict)  # invented references removed, per field
    error: str | None = None
    run_id: str


def question_hash(question: str) -> str:
    return hashlib.sha256(" ".join(question.split()).encode()).hexdigest()[:16]


# --- evidence from each retriever ---------------------------------------------------------------------------


def chunk_evidence(chunks: Sequence[Chunk], articles: Mapping[str, Article]) -> list[EvidenceItem]:
    """Retrieved chunks as evidence passages (vector mode and the BM25 fallback)."""
    items = []
    for n, chunk in enumerate(chunks, start=1):
        art = articles.get(chunk.article_id)
        items.append(
            EvidenceItem(
                id=f"E{n}",
                article_id=chunk.article_id,
                text=chunk.text,
                ref=chunk.chunk_id,
                title=art.title if art else None,
                source=art.source if art else None,
                date=art.published_at.date().isoformat() if art else None,
            )
        )
    return items


def graph_block(retrieval: Any, titles: Mapping[str, str]) -> EvidenceBlock:
    """E6's :class:`~tracer.retrieve.traverse.Retrieval` as an evidence block: its passages and paths."""
    passages = [
        EvidenceItem(
            id=f"E{n}",
            article_id=e.article_id,
            text=e.passage,
            ref=e.relation_id,
            title=titles.get(e.article_id),
            source=e.publisher,
            date=e.date,
        )  # fmt: skip
        for n, e in enumerate(retrieval.evidence, start=1)
    ]
    paths = [
        [
            ShownHop.model_validate(
                {
                    "from": h.from_name,
                    "relation": h.relation,
                    "to": h.to_name,
                    "article_id": h.article_id,
                    "source": h.publisher,
                    "date": h.date,
                    "superseded": h.superseded,
                }
            )  # fmt: skip
            for h in p.hops
        ]
        for p in retrieval.paths
    ]
    return EvidenceBlock(passages=passages, paths=paths)


class LexicalIndex:
    """BM25 over the corpus passages: E4's chunks and BM25 index, without the dense half."""

    def __init__(self, chunks: Sequence[Chunk], articles: Mapping[str, Article], bm25: Any) -> None:
        self.chunks = list(chunks)
        self.articles = dict(articles)
        self.bm25 = bm25
        self._by_id = {c.chunk_id: c for c in self.chunks}

    @classmethod
    def from_retriever(cls, retriever: Any) -> LexicalIndex:
        """Reuse a built vector retriever's chunks and BM25 index (no second index in memory)."""
        return cls(retriever.chunks, retriever.articles, retriever.bm25)

    @classmethod
    def from_articles(cls, articles: Sequence[Article]) -> LexicalIndex:
        """Build the same index E4 builds (same chunker defaults, same indexed text), BM25 only."""
        from tracer.ingest.chunk import chunk_article
        from tracer.retrieve.bm25 import BM25Index
        from tracer.retrieve.vector import index_text

        by_id = {a.id: a for a in articles}
        chunks = [c for a in articles for c in chunk_article(a)]
        texts = [index_text(c, by_id.get(c.article_id)) for c in chunks]
        bm25 = BM25Index([c.chunk_id for c in chunks], texts)
        return cls(chunks, by_id, bm25)

    def search(self, question: str, k: int = MAX_PASSAGES) -> list[EvidenceItem]:
        return chunk_evidence([self._by_id[i] for i, _ in self.bm25.search(question, k)], self.articles)


# --- the background loop ------------------------------------------------------------------------------------


class _Loop:
    """One event loop in a daemon thread. The graph connection lives on it, so sync callers (the benchmark)
    and async callers on other loops (the site) share one connection."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, name="tracer-pipeline", daemon=True)
        self.thread.start()

    def run(self, coro: Coroutine[Any, Any, T]) -> T:
        if threading.current_thread() is self.thread:
            raise RuntimeError("tracer.pipeline.ask called from its own loop; await aask instead")
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result()

    async def arun(self, coro: Coroutine[Any, Any, T]) -> T:
        if threading.current_thread() is self.thread:
            return await coro
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, self.loop))


_loop: _Loop | None = None
_loop_lock = threading.Lock()


def _background() -> _Loop:
    global _loop
    with _loop_lock:
        if _loop is None:
            _loop = _Loop()
        return _loop


# --- the pipeline -------------------------------------------------------------------------------------------

PlanFn = Callable[..., Any]  # tracer.retrieve.planner.plan(question, *, llm=...) -> Plan


class Pipeline:
    """The engine behind :func:`ask`. Every dependency is lazy by default and injectable for tests.

    - ``graph``: a SelfGraph graph or a ``GraphReader``; default: a SelfGraph connection to
      ``namespace`` (``SELFGRAPH_NAMESPACE``), opened on first use.
    - ``lexical``: a :class:`LexicalIndex`; default: the vector retriever's, if it is already built,
      else built from the corpus.
    - ``vector``: a ``VectorRetriever``; default: ``tracer.retrieve.vector.default_retriever()``.
    - ``planner``: ``tracer.retrieve.planner.plan``; ``llm_fn``: ``tracer.llm.complete_json_usage``.
    """

    def __init__(
        self,
        *,
        graph: Any = None,
        lexical: LexicalIndex | None = None,
        vector: Any = None,
        planner: PlanFn | None = None,
        llm_fn: JsonUsageLLM | None = None,
        namespace: str | None = None,
    ) -> None:
        self._graph = graph
        self._owned_graph: Any = None  # a SelfGraph we opened (and must close)
        self._lexical = lexical
        self._vector = vector
        self.planner = planner
        self.llm_fn: JsonUsageLLM = llm_fn or llm.complete_json_usage
        self.namespace = namespace
        self._lock = threading.Lock()
        self._graph_lock: asyncio.Lock | None = None

    # lazy resources

    async def reader(self) -> Any:
        from tracer.retrieve.traverse import as_reader

        if self._graph is None:
            if self._graph_lock is None:
                self._graph_lock = asyncio.Lock()
            async with self._graph_lock:
                if self._graph is None:
                    from selfgraph import HydraDBStore, SelfGraph

                    ns = self.namespace or os.environ.get("SELFGRAPH_NAMESPACE") or "tracer"
                    bolt = os.environ.get("HYDRADB_BOLT_URI", "bolt://127.0.0.1:7687")
                    store = HydraDBStore(bolt, auth=("neo4j", os.environ["HYDRADB_TOKEN"]))
                    graph = SelfGraph(store, namespace=ns)
                    await graph.__aenter__()
                    self._owned_graph = self._graph = graph
        return as_reader(self._graph)

    def vector(self) -> Any:
        with self._lock:
            if self._vector is None:
                from tracer.retrieve.vector import default_retriever

                self._vector = default_retriever()
            return self._vector

    def lexical(self) -> LexicalIndex:
        with self._lock:
            if self._lexical is None:
                if self._vector is not None:
                    self._lexical = LexicalIndex.from_retriever(self._vector)
                else:
                    from tracer.ingest.articles import load_articles
                    from tracer.retrieve.vector import corpus_path

                    self._lexical = LexicalIndex.from_articles(load_articles(corpus_path()))
            return self._lexical

    async def close(self) -> None:
        graph, self._owned_graph = self._owned_graph, None
        if graph is not None:
            if self._graph is graph:
                self._graph = None
            await graph.__aexit__(None, None, None)

    # asking

    def ask(
        self, question: str, mode: Mode | str = "graph_multihop", *, question_id: str | None = None,
        run_id: str | None = None,
    ) -> Answer:  # fmt: skip
        return _background().run(self._ask(question, mode, question_id=question_id, run_id=run_id))

    async def aask(
        self, question: str, mode: Mode | str = "graph_multihop", *, question_id: str | None = None,
        run_id: str | None = None,
    ) -> Answer:  # fmt: skip
        return await _background().arun(self._ask(question, mode, question_id=question_id, run_id=run_id))

    async def _ask(self, question: str, mode: str, *, question_id: str | None, run_id: str | None) -> Answer:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        run_id = llm.current_run_id(run_id)
        t0 = time.perf_counter()
        usage: list[llm.LLMResult] = []
        timings: dict[str, float] = {"plan": 0.0, "retrieve": 0.0, "answer": 0.0}
        reason: str | None = None
        strategy: str | None
        if mode == "vector_rag":
            t = time.perf_counter()
            retriever = await asyncio.to_thread(self.vector)
            chunks = await asyncio.to_thread(retriever.retrieve, question)
            block = EvidenceBlock(passages=chunk_evidence(chunks, retriever.articles))
            timings["retrieve"] = _ms(t)
            strategy = "vector"
        else:
            t = time.perf_counter()
            plan, planner_failed = await self._plan(question, run_id, usage)
            timings["plan"] = _ms(t)
            t = time.perf_counter()
            block, reason, strategy = await self._graph_evidence(plan, planner_failed, mode)
            if reason is not None:
                lexical = await asyncio.to_thread(self.lexical)
                block = EvidenceBlock(passages=await asyncio.to_thread(lexical.search, question))
                strategy = "bm25_fallback"
            timings["retrieve"] = _ms(t)
        t = time.perf_counter()
        result: AnswerResult = await asyncio.to_thread(
            answer_question, question, block, llm_fn=self.llm_fn, run_id=run_id
        )
        timings["answer"] = _ms(t)
        timings["total"] = _ms(t0)
        usage_in = sum(r.input_tokens for r in usage) + result.input_tokens
        usage_out = sum(r.output_tokens for r in usage) + result.output_tokens
        answer = Answer(
            **result.output.model_dump(by_alias=True),
            question=question,
            question_id=question_id,
            question_hash=question_hash(question),
            mode=mode,
            fallback=reason is not None,
            fallback_reason=reason,
            strategy=strategy,
            evidence=result.block.passages,
            timings_ms=timings,
            tokens={"input": usage_in, "output": usage_out},
            cost_usd=sum(r.cost_usd for r in usage) + result.cost_usd,
            llm_calls=len(usage) + result.llm_calls,
            cached_calls=sum(r.cached for r in usage) + result.cached_calls,
            dropped={k: v for k, v in result.dropped.items() if v},
            error=result.error,
            run_id=run_id,
        )
        log_answer(answer)
        if reason is not None:
            log.info("pipeline fallback mode=%s reason=%s question=%s", mode, reason, answer.question_hash)
        return answer

    async def _plan(self, question: str, run_id: str, usage: list[llm.LLMResult]) -> tuple[Any, bool]:
        """Plan with PLAN_MODEL, recording the calls' usage and whether the planner fell back."""
        from tracer.retrieve.planner import plan as default_planner

        failed = False

        def capture(prompt: str, output: type[Any], **kw: Any) -> Any:
            nonlocal failed
            try:
                value, results = self.llm_fn(prompt, output, run_id=run_id, **kw)
            except llm.StructuredOutputError as exc:
                usage.extend(exc.results)
                failed = True
                raise
            usage.extend(results)
            return value

        planner = self.planner or default_planner
        return await asyncio.to_thread(planner, question, llm=capture), failed

    async def _graph_evidence(
        self, plan: Any, planner_failed: bool, mode: str
    ) -> tuple[EvidenceBlock, str | None, str | None]:
        """(block, fallback reason or None, strategy) from the graph."""
        if planner_failed:
            return EvidenceBlock(), "planner_default", None
        from tracer.retrieve.seed import load_index
        from tracer.retrieve.traverse import retrieve_graph

        try:
            reader = await self.reader()
            index = await load_index(reader)
            retrieval = await retrieve_graph(
                plan, store=reader, hops=1 if mode == "graph_1hop" else "multi", index=index
            )
        except Exception as exc:  # the site and the benchmark keep going on the lexical safety net
            log.warning("graph retrieval failed (%s: %s); falling back to BM25", type(exc).__name__, exc)
            return EvidenceBlock(), "graph_error", None
        if retrieval.fallback_reason is not None:
            return EvidenceBlock(), _TRAVERSE_REASON.get(retrieval.fallback_reason, "empty_evidence"), None
        titles = {aid: a.title for aid, a in index.articles.items()}
        return graph_block(retrieval, titles), None, retrieval.strategy


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


# --- run log ------------------------------------------------------------------------------------------------

_log_lock = threading.Lock()


def pipeline_log_path(run_id: str | None = None) -> Any:
    return llm.runs_dir() / llm.current_run_id(run_id) / "pipeline.jsonl"


def log_answer(answer: Answer) -> None:
    """Append one line per question to ``runs/<run_id>/pipeline.jsonl``."""
    line = {
        "ts": datetime.now(UTC).isoformat(),
        "run_id": answer.run_id,
        "question_id": answer.question_id,
        "question_hash": answer.question_hash,
        "mode": answer.mode,
        "fallback": answer.fallback,
        "fallback_reason": answer.fallback_reason,
        "strategy": answer.strategy,
        "null_answer": is_null(answer.answer),
        "evidence": len(answer.evidence),
        "path_hops": len(answer.path),
        "citations": len(answer.citations),
        "dropped": answer.dropped,
        "error": answer.error,
        "timings_ms": answer.timings_ms,
        "tokens": answer.tokens,
        "cost_usd": answer.cost_usd,
        "llm_calls": answer.llm_calls,
        "cached_calls": answer.cached_calls,
    }
    path = pipeline_log_path(answer.run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _log_lock, path.open("a") as f:
        f.write(json.dumps(line) + "\n")


def fallback_stats(run_id: str | None = None) -> dict[str, Any]:
    """Per-mode question and fallback counts (and rate, and counts per reason) from a run's log."""
    path = pipeline_log_path(run_id)
    questions: Counter[str] = Counter()
    fallbacks: Counter[str] = Counter()
    reasons: dict[str, Counter[str]] = defaultdict(Counter)
    if path.exists():
        for raw in path.read_text().splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            mode = row["mode"]
            questions[mode] += 1
            if row.get("fallback"):
                fallbacks[mode] += 1
                reasons[mode][row.get("fallback_reason") or "unknown"] += 1
    return {
        mode: {
            "questions": questions[mode],
            "fallbacks": fallbacks[mode],
            "rate": round(fallbacks[mode] / questions[mode], 4) if questions[mode] else 0.0,
            "reasons": dict(reasons[mode]),
        }
        for mode in questions
    }


# --- module API ---------------------------------------------------------------------------------------------

_default: Pipeline | None = None
_default_lock = threading.Lock()


def default_pipeline() -> Pipeline:
    global _default
    with _default_lock:
        if _default is None:
            _default = Pipeline()
        return _default


def set_default_pipeline(pipeline: Pipeline | None) -> None:
    """Replace the process-wide pipeline (tests inject one with fakes); ``None`` resets it lazily."""
    global _default
    with _default_lock:
        _default = pipeline


def reset() -> None:
    """Close the graph connection and forget every cached resource (pipeline, graph index)."""
    global _default
    from tracer.retrieve.seed import clear_index_cache

    with _default_lock:
        old, _default = _default, None
    if old is not None and old._owned_graph is not None:
        _background().run(old.close())
    clear_index_cache()


def ask(
    question: str, mode: Mode | str = "graph_multihop", *, question_id: str | None = None,
    run_id: str | None = None,
) -> Answer:  # fmt: skip
    """Answer `question` in `mode` (see the module docstring). Sync; safe to call many times."""
    return default_pipeline().ask(question, mode, question_id=question_id, run_id=run_id)


async def aask(
    question: str, mode: Mode | str = "graph_multihop", *, question_id: str | None = None,
    run_id: str | None = None,
) -> Answer:  # fmt: skip
    """Async :func:`ask` for callers that run their own event loop (the site)."""
    return await default_pipeline().aask(question, mode, question_id=question_id, run_id=run_id)
