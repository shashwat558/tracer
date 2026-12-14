"""Build the news graph: concurrent cached extraction, one sequential writer into HydraDB via SelfGraph.

    uv run python -m tracer.graph.build --limit 20 --namespace tracer-dev-e1

HydraDB holds one SelfGraph write lease per database, so all writes happen in this one process, from one
writer loop, one article (one ``insert.text`` call, written by SelfGraph as batched ``UNWIND`` upserts) at
a time, in corpus order (so the same articles always give the same graph). Extraction calls run
concurrently (``--concurrency`` articles at once, each with SelfGraph's own
per-chunk concurrency) and are cached per article, so a rebuild never pays for extraction twice.

Entity resolution (E2, :mod:`tracer.graph.resolve`) is on by default: every article's extraction is
fetched first (from the cache), one resolution plan is built over all of them (the LLM pair judge is
cached), inserts use the plan's renames with SelfGraph ``resolver="exact"``, and the plan's alias,
abbreviation and judge merges are applied afterwards with ``entities.merge`` (reversible ``EntityMerge``
records). ``--no-resolve`` gives the E1 behaviour (SelfGraph's ``default`` resolver only).

Inserts only ever use the full plan: built from **every** target article's extraction, with a verdict
for every judged pair. If an extraction or a verdict is missing (quota, a failed call, a skipped judge
batch), nothing is written (no stamp, insert or merge) and the build exits 75 (quota) or 1. Everything
extracted or judged so far is cached, so the next run resumes for free.

A plan is not stable as articles are added (canonical names, ambiguous aliases and survivors change), and
renames and merges made under an older plan are never repaired. So a non-empty namespace always carries a
stamp next to its ledger (``<namespace>.plan.json``) saying exactly how it was built: the plan fingerprint,
or ``no-resolve`` for ``--no-resolve`` builds. A build is refused (exit 2) before any write when the
namespace holds articles outside the target set, or its stamp differs from this build (another plan, the
other kind of build, or no stamp for a resolved build). Checks that need no plan run before any judge call.
An empty (e.g. dropped) namespace loses its stamp. To grow ``--limit`` / ``--offset`` or change
resolution, build into a fresh namespace (or drop the old one); ``--reinsert`` does not undo merges.

With ``--no-resolve``, when the LLM quota runs out (``tracer.llm.QuotaExhausted``) the build stops
starting new extractions, writes everything already extracted, prints how many articles remain and exits
with code 75 (no traceback). The next run resumes from the cache.

**From-cache rebuild (E3, ``make graph``).** By default a build makes **no LLM calls**:

- *Target set.* The target is the articles (``--limit`` / ``--offset``, else the whole corpus) that have a
  complete, current entry in ``data/extract_cache``. Articles with no entry (or a stale one) are listed
  with counts and skipped. This keeps E2's rule (a plan always covers every article in the target set),
  because the target set *is* the cached articles; the skipped ones are simply not part of this graph.
  Growing the cache later changes the target set and so the plan, so build the bigger graph into a fresh
  namespace (``--fresh``), as for any other change of article set.
- ``--allow-extract`` extracts the missing articles first (spends quota). On ``QuotaExhausted`` nothing is
  written and the build exits 75; re-run to resume from the cache. It also allows judge calls.
- *Judge.* The E2 pair judge reads only its per-pair verdict cache (``data/resolve_cache``). If any pair
  under the cap has no cached verdict, the build refuses (exit 2) before any write and says how many
  pairs are uncached; ``--allow-judge`` (or ``--allow-extract``) lets it ask the LLM.
- *Proof.* The run's ``runs/<run_id>/calls.jsonl`` is read back at the end: every line must be a cache hit
  (or there are none). The counts go into the stats.
- ``--fresh`` drops the namespace first, after printing what it holds. Dropping deletes data, so it never
  happens without the flag. Without it, a build into a non-empty namespace follows the stamp rules above.
  The drop happens only after the cache and judge checks pass, so a refused build never empties a graph.
- ``--stats-out PREFIX`` writes ``PREFIX.md`` / ``PREFIX.json`` (:mod:`tracer.graph.stats`) after a
  successful build; the stats are always printed.

Snapshots for deploy (``make graph-snapshot`` / ``make graph-restore``) are :mod:`tracer.graph.snapshot`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tracer.graph.extract import (
    ExtractionFailed,
    ExtractRecord,
    article_text,
    extract_article,
    load_cached,
    prompt_version,
)
from tracer.graph.facts import Resolver, identity, insert_args
from tracer.graph.resolve import (
    MAX_JUDGED,
    LLMJudge,
    apply_merges,
    mentions_from,
    plan_resolution,
    plan_summary,
)
from tracer.ingest.articles import Article, load_articles
from tracer.llm import QuotaExhausted, current_run_id, data_dir, resolve_model, runs_dir

EXIT_QUOTA = 75  # EX_TEMPFAIL: incomplete, re-run to resume
EXIT_REFUSED = 2  # refused before any write
EXIT_PLAN_MISMATCH = EXIT_REFUSED  # the namespace was built for other articles or under another plan
log = logging.getLogger("tracer.graph.build")

ExtractFn = Callable[[Article], Awaitable[tuple[ExtractRecord, bool]]]


@dataclass
class BuildReport:
    total: int = 0
    skipped_existing: int = 0
    extracted: int = 0  # fresh LLM extraction this run
    from_cache: int = 0
    inserted: int = 0
    failed: list[str] = field(default_factory=list)
    quota: str | None = None
    judge_unanswered: int = 0  # judge pairs with no verdict (skipped batches): nothing was written
    judge_uncached: int = 0  # cache-only judge: pairs with no cached verdict (refused, nothing written)
    warnings: int = 0
    extract_s: float = 0.0
    wall_s: float = 0.0

    @property
    def remaining(self) -> int:
        return self.total - self.skipped_existing - self.inserted


class Ledger:
    """Completion markers: one line per article, appended only after its ``insert.text`` returned.

    A Source node alone does not prove an article was written: on HydraDB, SelfGraph writes are
    auto-commit and go in waves, with the Source in the first one, so a failed insert can leave a Source
    with no facts. The build skips an article only when it has a Source **and** a marker here, so a
    half-written article is inserted again (re-running the same facts reconciles, `docs/inserting.md`).
    Lives in ``data/graph_ledger/<namespace>.jsonl``. The graph can lose sources the ledger still names
    (``drop_namespace``, a rebuild), so every build first prunes the ledger to the Sources that exist
    (:meth:`prune`, atomic rewrite) before any insert. Otherwise an old marker plus a new half-written Source
    would look complete.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    @classmethod
    def for_namespace(cls, namespace: str) -> Ledger:
        return cls(data_dir() / "graph_ledger" / f"{namespace}.jsonl")

    def done(self) -> set[str]:
        if not self.path.exists():
            return set()
        out: set[str] = set()
        for line in self.path.read_text().splitlines():
            try:
                out.add(str(json.loads(line)["article_id"]))
            except (ValueError, KeyError, TypeError):
                continue  # a torn last line from a crash is just not a marker
        return out

    def prune(self, keep: set[str]) -> int:
        """Drop markers whose article has no Source now; atomic rewrite. Returns how many were dropped."""
        if not self.path.exists():
            return 0
        current = self.done()
        kept = sorted(current & keep)
        body = "".join(json.dumps({"article_id": a}) + "\n" for a in kept)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".tmp-", suffix=".jsonl")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(body)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return len(current) - len(kept)

    @property
    def plan_path(self) -> Path:
        return self.path.with_name(self.path.stem + ".plan.json")

    def plan_stamp(self) -> str | None:
        """Fingerprint of the resolution plan this namespace was built under, if any."""
        try:
            return str(json.loads(self.plan_path.read_text())["plan"])
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            return None

    def clear_plan_stamp(self) -> None:
        self.plan_path.unlink(missing_ok=True)

    def set_plan_stamp(self, fingerprint: str, articles: int) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump({"plan": fingerprint, "articles": articles}, f)
            os.replace(tmp, self.plan_path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def mark(self, article_id: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps({"article_id": article_id}) + "\n")
            f.flush()
            os.fsync(f.fileno())


async def existing_sources(graph: Any, namespace: str) -> set[str]:
    """Source ids already in the namespace (NOTES_APIS.md: raw Cypher is not namespace-scoped)."""
    rows = await graph.run_cypher("MATCH (s:Source) WHERE s.ns = $ns RETURN s.sid AS sid", {"ns": namespace})
    sids = [str(r.get("sid") or "") for r in getattr(rows, "rows", rows)]
    return {sid.removeprefix("source:") for sid in sids if sid}  # sid is `source:<source_id>`


async def completed_articles(graph: Any, namespace: str, ledger: Ledger) -> tuple[set[str], set[str]]:
    """(done, half_written): done has a Source and a completion marker; half_written has only a Source.

    Prunes the ledger to the existing Sources first, so markers left from a dropped namespace can never
    vouch for a Source written later, and deletes the plan stamp when the namespace is empty.
    """
    sources = await existing_sources(graph, namespace)
    if not sources:  # an empty (e.g. dropped) namespace: a stamp left from before describes nothing
        ledger.clear_plan_stamp()
    if dropped := ledger.prune(sources):
        log.info("pruned %d stale completion marker(s) for sources not in %s", dropped, namespace)
    done = sources & ledger.done()
    return done, sources - done


async def build(
    articles: Sequence[Article],
    graph: Any,
    *,
    extract: ExtractFn,
    concurrency: int = 4,
    resolve: Resolver = identity,
    resolver: str = "default",
    done: set[str] | None = None,
    on_inserted: Callable[[str], None] | None = None,
) -> BuildReport:
    """Extract concurrently, insert sequentially. Never raises QuotaExhausted: it is reported instead.

    `done` holds article ids known to be fully written (Source present and completion marker); they are
    skipped. `on_inserted(article_id)` runs after each ``insert.text`` returns, to record the marker.
    """
    report = BuildReport(total=len(articles))
    todo = [a for a in articles if a.id not in (done or set())]
    report.skipped_existing = len(articles) - len(todo)
    gate = asyncio.Semaphore(max(1, concurrency))
    stop = asyncio.Event()
    start = time.perf_counter()

    async def produce(article: Article) -> ExtractRecord | None:
        async with gate:
            if stop.is_set():
                return None
            try:
                record, cached = await extract(article)
            except QuotaExhausted as exc:
                if not stop.is_set():
                    report.quota = str(exc)
                stop.set()
                return None
            except ExtractionFailed as exc:
                log.warning("%s", exc)
                report.failed.append(article.id)
                return None
            report.extract_s = max(report.extract_s, time.perf_counter() - start)
        if cached:
            report.from_cache += 1
        else:
            report.extracted += 1
        return record

    # Writes go in input order, whatever order extractions finish in, so the same articles always give
    # the same graph (entity resolution merges depend on what is already stored).
    pending = [asyncio.create_task(produce(a)) for a in todo]
    try:
        for article, task in zip(todo, pending, strict=True):
            if (record := await task) is None:
                continue
            result = await graph.insert.text(**insert_args(article, record, resolve, resolver))
            report.warnings += len(getattr(result, "warnings", []) or [])
            if on_inserted is not None:
                on_inserted(article.id)
            report.inserted += 1
            log.info("inserted %s (%d/%d)", article.id, report.inserted, len(todo))
    finally:
        for task in pending:
            task.cancel()
    report.wall_s = time.perf_counter() - start
    return report


async def prefetch(
    articles: Sequence[Article], extract: ExtractFn, concurrency: int = 4
) -> dict[str, tuple[ExtractRecord, bool] | BaseException]:
    """Run `extract` for every article first (resolution needs all extractions before any insert).

    Each result is (record, from_cache) or the exception it raised. After a QuotaExhausted no new extraction
    starts; the articles not started get that same exception, so :func:`build` reports the quota stop.
    """
    gate = asyncio.Semaphore(max(1, concurrency))
    quota: list[QuotaExhausted] = []
    out: dict[str, tuple[ExtractRecord, bool] | BaseException] = {}

    async def one(article: Article) -> None:
        async with gate:
            if quota:
                out[article.id] = quota[0]
                return
            try:
                out[article.id] = await extract(article)
            except QuotaExhausted as exc:
                quota.append(exc)
                out[article.id] = exc
            except ExtractionFailed as exc:
                out[article.id] = exc

    await asyncio.gather(*(one(a) for a in articles))
    return out


def replay(results: dict[str, tuple[ExtractRecord, bool] | BaseException]) -> ExtractFn:
    """An ExtractFn that returns (or raises) what :func:`prefetch` got."""

    async def extract(article: Article) -> tuple[ExtractRecord, bool]:
        got = results[article.id]
        if isinstance(got, BaseException):
            raise got
        return got

    return extract


NO_RESOLVE = "no-resolve"  # the plan stamp of a namespace built with SelfGraph's default resolver only


class PlanMismatch(RuntimeError):
    """The namespace holds articles outside this build, or was built under a different resolution plan."""


async def build_resolved(
    articles: Sequence[Article],
    graph: Any,
    *,
    extract: ExtractFn,
    ledger: Ledger,
    existing: set[str],
    concurrency: int = 4,
    judge: Any = None,
    max_judged: int = MAX_JUDGED,
    done: set[str] | None = None,
) -> tuple[BuildReport, dict[str, Any] | None]:
    """Prefetch every extraction, plan resolution over all of them, insert with the plan, apply its merges.

    Inserts nothing when any target article has no extraction (the report carries the quota stop or the
    failures). Raises PlanMismatch, before any write, when `existing` (the namespace's Sources) holds
    articles outside the target set, or the ledger's plan stamp differs from this plan.
    """
    ids = {a.id for a in articles}
    stamp = ledger.plan_stamp()
    if outside := existing - ids:  # refusals that need no plan come first: they cost no judge calls
        raise PlanMismatch(
            f"the namespace holds {len(outside)} article(s) outside this build's {len(ids)}: build into a "
            "fresh namespace (or drop this one); a resolution plan covers exactly one article set"
        )
    if existing and (stamp is None or stamp == NO_RESOLVE):
        raise PlanMismatch(
            f"the namespace was built {'without resolution' if stamp else 'before plans were stamped'}: "
            "build into a fresh namespace (or drop this one)"
        )
    fetched = await prefetch(articles, extract, concurrency)
    missing = {i: r for i, r in fetched.items() if isinstance(r, BaseException)}
    report = BuildReport(total=len(articles), skipped_existing=len(ids & (done or set())))
    if missing:
        for got in fetched.values():
            if not isinstance(got, BaseException):
                report.from_cache += got[1]
                report.extracted += not got[1]
        quota = next((e for e in missing.values() if isinstance(e, QuotaExhausted)), None)
        report.quota = str(quota) if quota is not None else None
        report.failed = sorted(i for i, e in missing.items() if isinstance(e, ExtractionFailed))
        log.warning("%d article(s) have no extraction yet: nothing inserted (a partial plan is unstable)",
                    len(missing))  # fmt: skip
        return report, None

    records = [r[0] for r in fetched.values() if not isinstance(r, BaseException)]
    plan = await plan_resolution(
        mentions_from(records),
        texts={a.id: article_text(a) for a in articles},
        judge=judge,
        max_judged=max_judged,
    )
    summary = {**plan_summary(plan, current_run_id()), "judge_quota": getattr(judge, "quota", None)}
    judge_quota = getattr(judge, "quota", None)
    if judge_quota or plan.judge.unanswered:  # the judge did not finish: this plan is not the full plan
        report.from_cache = sum(
            1 for got in fetched.values() if not isinstance(got, BaseException) and got[1]
        )
        report.extracted = len(fetched) - report.from_cache
        report.quota = f"judge: {judge_quota}" if judge_quota else None
        report.judge_unanswered = plan.judge.unanswered
        report.judge_uncached = getattr(judge, "uncached", 0)
        log.warning("judge left %d of %d pairs unanswered: nothing inserted (verdicts so far are cached)",
                    plan.judge.unanswered, plan.judge.judged)  # fmt: skip
        return report, summary
    fingerprint = plan.fingerprint()
    if existing and stamp != fingerprint:
        raise PlanMismatch(
            "the namespace was built under a different resolution plan: build into a fresh namespace (or "
            "drop this one); renames and merges are never repaired"
        )
    ledger.set_plan_stamp(fingerprint, len(ids))
    report = await build(
        articles, graph, extract=replay(fetched), resolve=plan, resolver="exact", done=done,
        on_inserted=ledger.mark,
    )  # fmt: skip
    applied = await apply_merges(graph, plan)
    return report, {
        **summary,
        "plan": fingerprint,
        "graph_merges": dict(Counter(m.status for m in applied)),
        "judge_verdict_cache_hits": getattr(judge, "cached_pairs", None),
    }


async def build_unresolved(
    articles: Sequence[Article],
    graph: Any,
    *,
    extract: ExtractFn,
    ledger: Ledger,
    existing: set[str],
    concurrency: int = 4,
    done: set[str] | None = None,
) -> BuildReport:
    """E1 build (SelfGraph ``default`` resolver, no plan). Stamps the namespace ``no-resolve`` before any
    insert, and refuses (PlanMismatch) a namespace that was built with resolution. A non-empty namespace
    with no stamp predates stamps; those were all E1 builds, so it is accepted and stamped."""
    stamp = ledger.plan_stamp()
    if existing and stamp not in (None, NO_RESOLVE):
        raise PlanMismatch(
            "the namespace was built with entity resolution: build into a fresh namespace (or drop this one)"
        )
    ledger.set_plan_stamp(NO_RESOLVE, len(articles))
    return await build(
        articles, graph, extract=extract, concurrency=concurrency, done=done, on_inserted=ledger.mark
    )


# --- CLI ------------------------------------------------------------------------------------------------


def call_stats(run_id: str) -> dict[str, Any]:
    """Extraction calls this run, from tracer/llm.py's call log."""
    path = runs_dir() / run_id / "calls.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    lines = [x for x in lines if x.get("purpose") == "extract"]
    fresh = [x for x in lines if not x["cached"]]
    return {
        "calls": len(fresh),
        "cache_hits": len(lines) - len(fresh),
        "input_tokens": sum(x["input_tokens"] for x in fresh),
        "output_tokens": sum(x["output_tokens"] for x in fresh),
        "cost_usd": round(sum(x["cost_usd"] for x in fresh), 6),
    }


def projection(report: BuildReport, stats: dict[str, Any], corpus_size: int) -> dict[str, Any] | None:
    n = report.extracted
    if n == 0:
        return None
    per = {k: stats[k] / n for k in ("calls", "input_tokens", "output_tokens")}
    return {
        "articles": corpus_size,
        "per_article": {
            **{k: round(v, 1) for k, v in per.items()},
            "extract_s": round(report.extract_s / n, 2),
        },
        "calls": round(per["calls"] * corpus_size),
        "input_tokens": round(per["input_tokens"] * corpus_size),
        "output_tokens": round(per["output_tokens"] * corpus_size),
        "extract_hours_at_this_concurrency": round(report.extract_s / n * corpus_size / 3600, 2),
    }


# --- from-cache rebuild (E3) ----------------------------------------------------------------------------


@dataclass
class CacheSplit:
    """The target articles split by whether ``data/extract_cache`` has a current entry for them."""

    cached: list[Article]
    records: dict[str, ExtractRecord]
    missing: list[Article]


def split_cached(articles: Sequence[Article], *, model: str, prompt_ver: str) -> CacheSplit:
    """Never extracts. A stale entry (other text, model or prompt version) counts as missing."""
    cached: list[Article] = []
    records: dict[str, ExtractRecord] = {}
    missing: list[Article] = []
    for article in articles:
        if (record := load_cached(article, model=model, prompt_ver=prompt_ver)) is None:
            missing.append(article)
        else:
            cached.append(article)
            records[article.id] = record
    return CacheSplit(cached, records, missing)


def cache_only(records: dict[str, ExtractRecord]) -> ExtractFn:
    """An ExtractFn that only returns cached records: it can never reach the LLM."""

    async def extract(article: Article) -> tuple[ExtractRecord, bool]:
        if (record := records.get(article.id)) is None:
            raise ExtractionFailed(f"{article.id}: no cached extraction (pass --allow-extract)")
        return record, True

    return extract


def llm_call_log(run_id: str) -> dict[str, Any]:
    """Every LLM line this run logged (all purposes). ``fresh == 0`` proves the run made no LLM call."""
    path = runs_dir() / run_id / "calls.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    fresh = [x for x in lines if not x.get("cached")]
    return {
        "run_id": run_id,
        "lines": len(lines),
        "fresh": len(fresh),
        "cached": len(lines) - len(fresh),
        "zero_llm_calls": not fresh,  # every line a cache hit, or no line at all
        "fresh_by_purpose": dict(Counter(str(x.get("purpose")) for x in fresh)),
        "cost_usd": round(sum(float(x.get("cost_usd") or 0) for x in fresh), 6),
    }


async def judge_preflight(
    records: Sequence[ExtractRecord], articles: Sequence[Article], judge: Any, max_judged: int
) -> int:
    """Plan resolution with a cache-only judge; return how many judged pairs have no cached verdict.

    Runs before any namespace write (and before ``--fresh`` drops anything), so a refusal costs nothing.
    """
    texts = {a.id: article_text(a) for a in articles}
    await plan_resolution(mentions_from(records), texts=texts, judge=judge, max_judged=max_judged)
    return int(getattr(judge, "uncached", 0))


def print_missing(missing: Sequence[Article], total: int, allow_extract: bool, show: int = 20) -> None:
    if not missing:
        return
    ids = [a.id for a in missing]
    listed = ", ".join(ids[:show]) + (f", ... ({len(ids) - show} more)" if len(ids) > show else "")
    action = (
        "extracting them first (--allow-extract: spends LLM quota)"
        if allow_extract
        else "skipping them; the graph is built from the cached articles only (--allow-extract to extract)"
    )
    print(
        f"{len(missing)} of {total} target article(s) have no cached extraction: {action}\n  {listed}",
        file=sys.stderr,
    )


async def _open_graph(namespace: str) -> Any:
    from selfgraph import HydraDBStore, SelfGraph

    bolt = os.environ.get("HYDRADB_BOLT_URI", "bolt://127.0.0.1:7687")
    store = HydraDBStore(bolt, auth=("neo4j", os.environ["HYDRADB_TOKEN"]))
    return SelfGraph(store, namespace=namespace, resolver="default")


async def _run(args: argparse.Namespace) -> int:
    from tracer.graph.snapshot import holds_data
    from tracer.graph.stats import graph_stats, now_iso, write_report

    t0 = time.perf_counter()
    corpus = load_articles(Path(args.corpus))
    targets = corpus[args.offset : args.offset + args.limit] if args.limit else corpus[args.offset :]
    model = resolve_model(args.model, "extract")
    prompt_ver = prompt_version()
    run_id = current_run_id()

    split = split_cached(targets, model=model, prompt_ver=prompt_ver)
    print_missing(split.missing, len(targets), args.allow_extract)
    articles = list(targets) if args.allow_extract else split.cached
    if not articles:
        print("REFUSED: no target article has a cached extraction (pass --allow-extract)", file=sys.stderr)
        return EXIT_REFUSED

    async def extract_or_call(article: Article) -> tuple[ExtractRecord, bool]:
        return await extract_article(article, model=model, prompt_ver=prompt_ver, run_id=run_id)

    extract: ExtractFn = extract_or_call if args.allow_extract else cache_only(split.records)

    allow_judge = args.allow_judge or args.allow_extract
    judge = None
    if not args.no_resolve and not args.no_llm_judge:
        judge = LLMJudge(run_id=run_id, cache_only=not allow_judge)
        if not allow_judge:  # so every target article is cached: plan now, refuse before any write
            uncached = await judge_preflight(list(split.records.values()), articles, judge, args.max_judged)
            if uncached:
                print(
                    f"REFUSED: {uncached} entity pair(s) have no cached judge verdict, so the plan would "
                    f"need about {-(-uncached // judge.batch_size)} LLM judge call(s). Nothing was "
                    "written. Pass --allow-judge to ask the LLM (or --no-llm-judge to skip the judge).",
                    file=sys.stderr,
                )
                return EXIT_REFUSED

    resolution: dict[str, Any] | None = None
    stats: dict[str, Any] | None = None
    stats_s = 0.0
    async with await _open_graph(args.namespace) as graph:
        if args.fresh:
            held = await holds_data(graph, args.namespace)
            if any(held.values()):
                print(
                    f"--fresh: dropping namespace {args.namespace!r} ({held['sources']} source(s), and its "
                    "entities, relations, evidence and merge records)",
                    file=sys.stderr,
                )
                dropped = await graph.drop_namespace()
                print(f"--fresh: dropped {dropped.get('nodes')} node(s)", file=sys.stderr)
        ledger = Ledger.for_namespace(args.namespace)
        done, half_written = await completed_articles(graph, args.namespace, ledger)  # prunes the ledger
        existing = done | half_written
        if args.reinsert:
            done = set()
        elif half := {a.id for a in articles} & half_written:
            log.warning("%d article(s) have a Source but no completion marker: inserting again", len(half))
        try:
            if args.no_resolve:
                report = await build_unresolved(
                    articles, graph, extract=extract, ledger=ledger, existing=existing,
                    concurrency=args.concurrency, done=done,
                )  # fmt: skip
            else:
                report, resolution = await build_resolved(
                    articles, graph, extract=extract, ledger=ledger, existing=existing,
                    concurrency=args.concurrency, judge=judge, max_judged=args.max_judged, done=done,
                )  # fmt: skip
        except PlanMismatch as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return EXIT_PLAN_MISMATCH
        build_s = time.perf_counter() - t0
        code = exit_code(report)
        if code == 0:
            t1 = time.perf_counter()
            stats = await graph_stats(graph, args.namespace)
            stats_s = time.perf_counter() - t1

    calls = call_stats(run_id)
    llm_log = llm_call_log(run_id)
    out = {
        "namespace": args.namespace,
        "model": model,
        "prompt_version": prompt_ver,
        "run_id": run_id,
        "articles": report.total,
        "articles_skipped_no_cache": 0 if args.allow_extract else len(split.missing),
        "skipped_existing": report.skipped_existing,
        "extracted": report.extracted,
        "from_cache": report.from_cache,
        "inserted": report.inserted,
        "failed": report.failed,
        "insert_warnings": report.warnings,
        "remaining": report.remaining,
        "extract_s": round(report.extract_s, 1),
        "wall_s": round(report.wall_s, 1),
        "build_s": round(build_s, 1),
        "llm": calls,
        "llm_call_log": llm_log,
        "resolution": resolution,
        "projection": projection(report, calls, len(corpus)),
    }
    print(json.dumps(out, indent=2))
    if stats is not None:
        skipped = [] if args.allow_extract else [a.id for a in split.missing]
        stats = {
            **stats,
            "generated_at": now_iso(),
            "articles_targeted": len(targets),
            "articles_skipped": len(skipped),
            "skipped_articles": skipped,
            "resolution": (
                {k: resolution.get(k) for k in ("plan", "merges_by_rule", "graph_merges", "judge")}
                if resolution
                else None
            ),
            "build": {
                "build_s": round(build_s, 1),
                "stats_s": round(stats_s, 1),
                "inserted": report.inserted,
                "skipped_existing": report.skipped_existing,
                "llm": llm_log,
            },
        }
        print(json.dumps({k: v for k, v in stats.items() if k != "skipped_articles"}, indent=2))
        print(
            f"LLM calls this run: {llm_log['fresh']} fresh, {llm_log['cached']} cached log line(s)"
            + (" (zero LLM calls)" if llm_log["fresh"] == 0 else ""),
            file=sys.stderr,
        )
        if args.stats_out:
            header = (
                f"Generated by `make graph` (`python -m tracer.graph.build`) into namespace "
                f"`{args.namespace}` from the {stats['articles']} corpus article(s) with a cached extraction "
                f"({len(skipped)} of the {len(targets)} targeted skipped: no cache entry yet). "
            )
            if skipped or len(targets) < len(corpus):
                header += "This is a sample, not the full corpus."
            for p in write_report(stats, Path(args.stats_out), header=header.strip()):
                print(f"wrote {p}", file=sys.stderr)
    if report.quota:
        print(
            f"QUOTA EXHAUSTED ({report.quota}): {report.remaining} of {report.total} articles remain. "
            "Everything extracted or judged so far is cached and nothing was written; re-run the same "
            "command to resume.",
            file=sys.stderr,
        )
    elif report.judge_uncached:
        print(
            f"REFUSED: {report.judge_uncached} pair(s) have no cached judge verdict; nothing was written. "
            "Pass --allow-judge to ask the LLM.",
            file=sys.stderr,
        )
    elif report.judge_unanswered:
        print(
            f"JUDGE INCOMPLETE: {report.judge_unanswered} pair(s) got no verdict; nothing was written. "
            "Re-run to retry them (answered pairs are cached).",
            file=sys.stderr,
        )
    return code


def exit_code(report: BuildReport) -> int:
    """0 = done; 1 = some extraction or judge calls failed (a re-run retries them); 2 = refused (a judge
    verdict is not cached and judge calls are not allowed); 75 = quota: re-run to resume."""
    if report.quota:
        return EXIT_QUOTA
    if report.judge_uncached:
        return EXIT_REFUSED
    return 1 if report.failed or report.judge_unanswered else 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    p.add_argument("--limit", type=int, default=0, help="articles to target (0 = all)")
    p.add_argument("--offset", type=int, default=0, help="skip this many articles first (corpus order)")
    p.add_argument("--namespace", default=os.environ.get("SELFGRAPH_NAMESPACE", "tracer"))
    p.add_argument("--corpus", default=str(data_dir() / "multihop_rag" / "corpus.json"))
    p.add_argument("--concurrency", type=int, default=4, help="articles extracted at once")
    p.add_argument("--model", default=None, help="defaults to EXTRACT_MODEL")
    p.add_argument("--reinsert", action="store_true", help="insert articles already in the namespace again")
    p.add_argument("--no-resolve", action="store_true", help="E1 behaviour: SelfGraph default resolver")
    p.add_argument("--no-llm-judge", action="store_true", help="resolve without the LLM pair judge")
    p.add_argument("--max-judged", type=int, default=int(os.environ.get("RESOLVE_MAX_JUDGED") or MAX_JUDGED))
    p.add_argument(
        "--allow-extract",
        action="store_true",
        help="extract target articles with no cache entry (spends LLM quota; also allows judge calls)",
    )
    p.add_argument("--allow-judge", action="store_true", help="ask the LLM judge for uncached pairs")
    p.add_argument("--fresh", action="store_true", help="drop the namespace first (deletes its data)")
    p.add_argument("--stats-out", default=None, help="write the stats to <prefix>.md and <prefix>.json")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
