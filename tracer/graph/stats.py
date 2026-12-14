"""Graph stats for one namespace (E3), read with raw Cypher that stays inside HydraDB's subset.

    uv run python -m tracer.graph.stats --namespace tracer-dev-e2 [--out reports/graph_stats]

HydraDB quirks this works around (NOTES_APIS.md "Cypher subset"):

- ``count(...)`` is rejected on HydraDB 0.5.0 (also without ``DISTINCT``), so every query returns ids and
  everything is counted here, client-side.
- ``run_cypher`` is not namespace-scoped and caps a reply at 10k rows, so every query filters ``ns`` and is
  paged with ``ORDER BY`` (all returned columns, so pages are stable) + ``SKIP``/``LIMIT``.
- Every relation is one ``RELATES`` edge **per version**, typed by ``r.etype``. A fact seen again (another
  article, a merge) keeps its relation id and leaves the older version with ``is_current = false``; a
  contradiction also sets ``invalidated_at``. So relations are counted by etype as *current* (one per
  relation id with a current version) and *retired* (non-current versions), and degree uses current
  relations only. ``algo.degree`` is not used: it has no namespace filter and counts every version.
- A null cell may come back as ``{"type": ...}`` with no ``value`` key; :func:`cell` reads both shapes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PAGE = 5000  # rows per query page; run_cypher caps a reply at 10k
TOP_N = 20

Q_SOURCES = "MATCH (s:Source) WHERE s.ns = $ns RETURN s.sid AS sid"
Q_ENTITIES = "MATCH (n:Entity) WHERE n.ns = $ns RETURN n.sid AS sid, n.type AS type, n.name AS name"
Q_RELATIONS = (
    "MATCH (a:Entity)-[r:RELATES]->(b:Entity) WHERE r.ns = $ns RETURN r.sid AS rid, r.etype AS etype, "
    "r.is_current AS cur, r.invalidated_at AS inv, r.event_time AS et, a.sid AS src, b.sid AS dst"
)
Q_MERGES = "MATCH (m:EntityMerge) WHERE m.ns = $ns RETURN m.sid AS sid, m.reason AS reason"
Q_CHUNKS = "MATCH (c:Chunk) WHERE c.ns = $ns RETURN c.sid AS sid"
Q_EVIDENCE = "MATCH (e:Evidence) WHERE e.ns = $ns RETURN e.sid AS sid"


def cell(value: Any) -> Any:
    """A plain value from a cell that may be typed (``{"type", "value"}``; a null has no ``value`` key)."""
    if isinstance(value, dict) and "type" in value and set(value) <= {"type", "value"}:
        return value.get("value")
    return value


def _columns(query: str) -> list[str]:
    ret = query.rsplit(" RETURN ", 1)[1]
    return [part.rsplit(" AS ", 1)[1].strip() for part in ret.split(",")]


async def paged(graph: Any, query: str, params: dict[str, Any], page: int = PAGE) -> list[dict[str, Any]]:
    """All rows of `query`, paged with ORDER BY over every returned column + SKIP/LIMIT."""
    order = ", ".join(_columns(query))
    out: list[dict[str, Any]] = []
    skip = 0
    while True:
        res = await graph.run_cypher(f"{query} ORDER BY {order} SKIP {skip} LIMIT {page}", params)
        rows = [{k: cell(v) for k, v in r.items()} for r in getattr(res, "rows", res)]
        out.extend(rows)
        if len(rows) < page:
            return out
        skip += page


async def read_graph(graph: Any, namespace: str) -> dict[str, list[dict[str, Any]]]:
    params = {"ns": namespace}
    queries = {
        "sources": Q_SOURCES,
        "entities": Q_ENTITIES,
        "relations": Q_RELATIONS,
        "merges": Q_MERGES,
        "chunks": Q_CHUNKS,
        "evidence": Q_EVIDENCE,
    }
    return {name: await paged(graph, q, params) for name, q in queries.items()}


def compute_stats(rows: dict[str, list[dict[str, Any]]], top_n: int = TOP_N) -> dict[str, Any]:
    """Pure: the stats dict from the rows :func:`read_graph` returns."""
    entities = {str(r["sid"]): r for r in rows["entities"] if r.get("sid")}
    by_type = Counter(str(r.get("type") or "?") for r in entities.values())

    current: dict[str, dict[str, Any]] = {}  # relation id -> its current version (deduped: one per id)
    retired_versions = Counter[str]()
    invalidated = Counter[str]()
    for r in rows["relations"]:
        etype = str(r.get("etype") or "?")
        if r.get("cur") is True and r.get("inv") is None:
            current.setdefault(str(r.get("rid") or f"{r.get('src')}|{etype}|{r.get('dst')}"), r)
        else:
            retired_versions[etype] += 1
            if r.get("inv") is not None:
                invalidated[etype] += 1
    current_by_type = Counter(str(r.get("etype") or "?") for r in current.values())
    retired_ids = {str(r.get("rid")) for r in rows["relations"] if r.get("cur") is not True} - set(current)

    degree = Counter[str]()
    for r in current.values():
        degree[str(r["src"])] += 1
        degree[str(r["dst"])] += 1
    n_ent = len(entities)
    top = sorted(degree.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
    etypes = sorted(set(current_by_type) | set(retired_versions), key=lambda t: (-current_by_type[t], t))
    return {
        "articles": len({str(r["sid"]) for r in rows["sources"] if r.get("sid")}),
        "article_entities": by_type.get("Article", 0),
        "chunks": len(rows["chunks"]),
        "evidence": len(rows["evidence"]),
        "entities": n_ent,
        "entities_by_type": dict(sorted(by_type.items(), key=lambda kv: (-kv[1], kv[0]))),
        "relations": {
            "current": len(current),
            "retired_versions": sum(retired_versions.values()),
            "invalidated": sum(invalidated.values()),
            "retired_without_current": len(retired_ids),
            "edge_rows": len(rows["relations"]),
            "relation_types": len(current_by_type),
            "by_type": {t: {"current": current_by_type[t], "retired": retired_versions[t]} for t in etypes},
        },
        "mentions": current_by_type.get("MENTIONS", 0),
        "published_by": current_by_type.get("PUBLISHED_BY", 0),
        "entity_merges": len(rows["merges"]),
        "entity_merges_by_reason": dict(Counter(str(r.get("reason") or "?") for r in rows["merges"])),
        "avg_degree": round(2 * len(current) / n_ent, 3) if n_ent else 0.0,
        "isolated_entities": sum(1 for sid in entities if degree[sid] == 0),
        "top_entities": [
            {
                "id": sid,
                "name": (entities.get(sid) or {}).get("name"),
                "type": (entities.get(sid) or {}).get("type"),
                "degree": d,
            }
            for sid, d in top
        ],
    }


async def graph_stats(graph: Any, namespace: str, top_n: int = TOP_N) -> dict[str, Any]:
    return {"namespace": namespace, **compute_stats(await read_graph(graph, namespace), top_n)}


# --- report ---------------------------------------------------------------------------------------------


def _md_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def stats_markdown(stats: dict[str, Any], *, header: str = "", max_types: int = 30) -> str:
    rel = stats["relations"]
    lines = ["# Graph stats", ""]
    if header:
        lines += [header, ""]
    lines += [f"Namespace `{stats['namespace']}`, generated {stats.get('generated_at', '')}.", ""]
    summary = [
        ("Articles (sources)", stats["articles"]),
        ("Articles skipped (no cached extraction)", stats.get("articles_skipped", "n/a")),
        ("Chunks", stats["chunks"]),
        ("Entities (incl. Article nodes)", stats["entities"]),
        ("Relations, current", rel["current"]),
        ("Relation versions, retired", rel["retired_versions"]),
        ("  of which invalidated (contradiction)", rel["invalidated"]),
        ("Relation types (current)", rel["relation_types"]),
        ("MENTIONS edges (current)", stats["mentions"]),
        ("PUBLISHED_BY edges (current)", stats["published_by"]),
        ("Evidence nodes", stats["evidence"]),
        ("EntityMerge records", stats["entity_merges"]),
        ("Average degree (current relations)", stats["avg_degree"]),
        ("Isolated entities", stats["isolated_entities"]),
    ]
    if (b := stats.get("build")) is not None:
        summary += [
            ("Build time (s)", b.get("build_s")),
            ("LLM calls this run (fresh / cached log lines)", f"{b['llm']['fresh']} / {b['llm']['cached']}"),
        ]
    lines += _md_table(["Metric", "Value"], summary) + [""]
    lines += ["## Entities by type", ""]
    lines += _md_table(["Type", "Entities"], list(stats["entities_by_type"].items())) + [""]
    by_rule = (stats.get("resolution") or {}).get("merges_by_rule")
    if by_rule:
        lines += ["## Entity resolution merges by rule (from the build's plan)", ""]
        lines += _md_table(["Rule", "Merges"], list(by_rule.items())) + [""]
    types = list(rel["by_type"].items())
    lines += [f"## Relations by type (top {min(max_types, len(types))} of {len(types)} by current count)", ""]
    rel_rows = [(t, c["current"], c["retired"]) for t, c in types[:max_types]]
    lines += _md_table(["Type", "Current", "Retired versions"], rel_rows)
    lines += ["", f"## Top {len(stats['top_entities'])} entities by degree (current relations)", ""]
    top = [
        (i + 1, f"{e['name']} (`{e['id']}`)", e["type"], e["degree"])
        for i, e in enumerate(stats["top_entities"])
    ]
    lines += _md_table(["#", "Entity", "Type", "Degree"], top)
    skipped = stats.get("skipped_articles") or []
    if skipped:
        lines += ["", f"## Articles skipped ({len(skipped)}): no cached extraction", ""]
        shown = ", ".join(f"`{a}`" for a in skipped[:50])
        lines += [shown + (f" and {len(skipped) - 50} more" if len(skipped) > 50 else "")]
    return "\n".join(lines) + "\n"


def write_report(stats: dict[str, Any], prefix: Path, header: str = "") -> tuple[Path, Path]:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    md, js = prefix.with_suffix(".md"), prefix.with_suffix(".json")
    md.write_text(stats_markdown(stats, header=header))
    js.write_text(json.dumps({"header": header, **stats}, indent=2) + "\n")
    return md, js


def now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


async def _run(args: argparse.Namespace) -> int:
    from selfgraph import HydraDBStore, SelfGraph

    bolt = os.environ.get("HYDRADB_BOLT_URI", "bolt://127.0.0.1:7687")
    store = HydraDBStore(bolt, auth=("neo4j", os.environ["HYDRADB_TOKEN"]))
    async with SelfGraph(store, namespace=args.namespace) as graph:
        stats = {**await graph_stats(graph, args.namespace), "generated_at": now_iso()}
    print(json.dumps(stats, indent=2))
    if args.out:
        for p in write_report(stats, Path(args.out), header=args.header):
            print(f"wrote {p}", file=sys.stderr)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    from tracer import settings  # noqa: F401  (loads .env)

    p = argparse.ArgumentParser(description="Print graph stats for a namespace (read only)")
    p.add_argument("--namespace", default=os.environ.get("SELFGRAPH_NAMESPACE", "tracer"))
    p.add_argument("--out", default=None, help="write <out>.md and <out>.json")
    p.add_argument("--header", default="", help="a line for the top of the report")
    return asyncio.run(_run(p.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
