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
with code 75 (no traceback). The next run resumes from the cache. Stats and a from-cache rebuild target
are E3 (TRA-10).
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
EXIT_PLAN_MISMATCH = 2  # the namespace was built for other articles or under another resolution plan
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


async def _run(args: argparse.Namespace) -> int:
    from selfgraph import HydraDBStore, SelfGraph

    corpus = load_articles(Path(args.corpus))
    articles = corpus[args.offset : args.offset + args.limit] if args.limit else corpus[args.offset :]
    model = resolve_model(args.model, "extract")
    prompt_ver = prompt_version()
    run_id = current_run_id()

    async def extract(article: Article) -> tuple[ExtractRecord, bool]:
        return await extract_article(article, model=model, prompt_ver=prompt_ver, run_id=run_id)

    bolt = os.environ.get("HYDRADB_BOLT_URI", "bolt://127.0.0.1:7687")
    store = HydraDBStore(bolt, auth=("neo4j", os.environ["HYDRADB_TOKEN"]))
    async with SelfGraph(store, namespace=args.namespace, resolver="default") as graph:
        ledger = Ledger.for_namespace(args.namespace)
        done, half_written = await completed_articles(graph, args.namespace, ledger)  # prunes the ledger
        existing = done | half_written
        if args.reinsert:
            done = set()
        elif half := {a.id for a in articles} & half_written:
            log.warning("%d article(s) have a Source but no completion marker: inserting again", len(half))
        resolution: dict[str, Any] | None = None
        try:
            if args.no_resolve:
                report = await build_unresolved(
                    articles, graph, extract=extract, ledger=ledger, existing=existing,
                    concurrency=args.concurrency, done=done,
                )  # fmt: skip
            else:
                judge = None if args.no_llm_judge else LLMJudge(run_id=run_id)
                report, resolution = await build_resolved(
                    articles, graph, extract=extract, ledger=ledger, existing=existing,
                    concurrency=args.concurrency, judge=judge, max_judged=args.max_judged, done=done,
                )  # fmt: skip
        except PlanMismatch as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return EXIT_PLAN_MISMATCH

    stats = call_stats(run_id)
    out = {
        "namespace": args.namespace,
        "model": model,
        "prompt_version": prompt_ver,
        "run_id": run_id,
        "articles": report.total,
        "skipped_existing": report.skipped_existing,
        "extracted": report.extracted,
        "from_cache": report.from_cache,
        "inserted": report.inserted,
        "failed": report.failed,
        "insert_warnings": report.warnings,
        "remaining": report.remaining,
        "extract_s": round(report.extract_s, 1),
        "wall_s": round(report.wall_s, 1),
        "llm": stats,
        "resolution": resolution,
        "projection": projection(report, stats, len(corpus)),
    }
    print(json.dumps(out, indent=2))
    if report.quota:
        print(
            f"QUOTA EXHAUSTED ({report.quota}): {report.remaining} of {report.total} articles remain. "
            "Everything extracted or judged so far is cached and nothing was written; re-run the same "
            "command to resume.",
            file=sys.stderr,
        )
    elif report.judge_unanswered:
        print(
            f"JUDGE INCOMPLETE: {report.judge_unanswered} pair(s) got no verdict; nothing was written. "
            "Re-run to retry them (answered pairs are cached).",
            file=sys.stderr,
        )
    return exit_code(report)


def exit_code(report: BuildReport) -> int:
    """0 = done; 1 = some extraction or judge calls failed (a re-run retries them); 75 = quota: re-run to
    resume."""
    if report.quota:
        return EXIT_QUOTA
    return 1 if report.failed or report.judge_unanswered else 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    p.add_argument("--limit", type=int, default=0, help="articles to build (0 = all)")
    p.add_argument("--offset", type=int, default=0, help="skip this many articles first (corpus order)")
    p.add_argument("--namespace", default=os.environ.get("SELFGRAPH_NAMESPACE", "tracer"))
    p.add_argument("--corpus", default=str(data_dir() / "multihop_rag" / "corpus.json"))
    p.add_argument("--concurrency", type=int, default=4, help="articles extracted at once")
    p.add_argument("--model", default=None, help="defaults to EXTRACT_MODEL")
    p.add_argument("--reinsert", action="store_true", help="insert articles already in the namespace again")
    p.add_argument("--no-resolve", action="store_true", help="E1 behaviour: SelfGraph default resolver")
    p.add_argument("--no-llm-judge", action="store_true", help="resolve without the LLM pair judge")
    p.add_argument("--max-judged", type=int, default=int(os.environ.get("RESOLVE_MAX_JUDGED") or MAX_JUDGED))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
