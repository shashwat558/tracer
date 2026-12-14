"""Snapshot a built graph namespace to JSONL, and restore it into an empty namespace (E3, for D1 deploy).

    uv run python -m tracer.graph.snapshot export --namespace tracer [--out data/snapshots/graph-<date>.jsonl]
    uv run python -m tracer.graph.snapshot restore FILE --namespace tracer-prod

Uses SelfGraph's ``export_snapshot`` / ``import_snapshot`` (NOTES_APIS.md "Reading";
``vendor/selfgraph/docs/retrieval.md`` "Snapshot backup and restore"): every stored row, with retired
relation versions, sources, chunks, evidence and merge records, so a restored graph needs no extraction.
The file is SelfGraph's format (a header row, node and edge rows, then an ``end`` row with the counts);
``import_snapshot`` checks the counts before writing anything, so a cut-off file never restores partially.

**The build stamp travels with the snapshot.** ``export`` writes a sidecar ``<file>.meta.json`` holding the
source namespace's plan stamp and completed articles (``data/graph_ledger/<namespace>.{jsonl,plan.json}``,
see :class:`tracer.graph.build.Ledger`). ``restore`` refuses a namespace that holds any data, imports the
rows, then writes the target namespace's ledger (a completion marker per restored article that was
complete in the source) and the same plan stamp. A later ``make graph`` on the restored namespace then
follows E2's stamp rules exactly as on the original: the same articles and plan skip every insert, anything
else is refused. With no sidecar, nothing is stamped, and a resolved build into that namespace is refused
("built before plans were stamped") rather than guessing.

Exit codes: 0 ok, 1 error, 2 refused (non-empty target namespace, or an existing output file).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tracer.graph.build import Ledger, existing_sources
from tracer.llm import data_dir

EXIT_REFUSED = 2


def snapshot_dir() -> Path:
    return data_dir() / "snapshots"


def default_snapshot_path(now: datetime | None = None) -> Path:
    return snapshot_dir() / f"graph-{(now or datetime.now(UTC)):%Y-%m-%d}.jsonl"


def meta_path(path: Path) -> Path:
    return path.with_name(path.name.removesuffix(".jsonl") + ".meta.json")


def write_jsonl(rows: Sequence[dict[str, Any]], path: Path) -> None:
    """Write to a temp file and rename, so a stopped export never leaves a file that looks finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp-{path.name}")
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def counts(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    return {
        "nodes": sum(1 for r in rows if r.get("kind") == "node"),
        "edges": sum(1 for r in rows if r.get("kind") == "edge"),
    }


async def holds_data(graph: Any, namespace: str) -> dict[str, int]:
    """How many Sources and Entities the namespace holds (both empty means a restore may go in)."""
    q = "MATCH (n:Entity) WHERE n.ns = $ns RETURN n.sid AS sid LIMIT 1"
    res = await graph.run_cypher(q, {"ns": namespace})
    entities = len(getattr(res, "rows", res))
    return {"sources": len(await existing_sources(graph, namespace)), "entities": entities}


async def export(graph: Any, namespace: str, out: Path, ledger: Ledger) -> dict[str, Any]:
    rows = await graph.export_snapshot()
    write_jsonl(rows, out)
    sources = await existing_sources(graph, namespace)
    meta = {
        "namespace": namespace,
        "exported_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "plan": ledger.plan_stamp(),
        "completed_articles": sorted(sources & ledger.done()),
        "sources": len(sources),
        **counts(rows),
    }
    meta_path(out).write_text(json.dumps(meta, indent=2) + "\n")
    return meta


class Refused(RuntimeError):
    pass


async def restore(graph: Any, namespace: str, path: Path, ledger: Ledger) -> dict[str, Any]:
    """Import the snapshot into an empty namespace, then write its ledger and plan stamp from the sidecar."""
    held = await holds_data(graph, namespace)
    if any(held.values()):
        raise Refused(
            f"namespace {namespace!r} is not empty ({held['sources']} source(s), entities present: "
            f"{bool(held['entities'])}): restore only into an empty namespace"
        )
    rows = read_jsonl(path)
    written = await graph.import_snapshot(rows)
    meta_file = meta_path(path)
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else None
    ledger.path.unlink(missing_ok=True)  # the namespace was empty: anything left here describes nothing
    ledger.clear_plan_stamp()
    restored = await existing_sources(graph, namespace)
    stamped = None
    if meta is not None and meta.get("plan"):
        complete = sorted(restored & set(meta.get("completed_articles") or []))
        ledger.set_plan_stamp(str(meta["plan"]), len(restored))
        for article_id in complete:
            ledger.mark(article_id)
        stamped = {"plan": meta["plan"], "completed_articles": len(complete)}
    return {
        "namespace": namespace,
        "file": str(path),
        "written": written,
        "file_counts": counts(rows),
        "sources": len(restored),
        "stamp": stamped,
    }


async def _run(args: argparse.Namespace) -> int:
    from selfgraph import HydraDBStore, SelfGraph

    bolt = os.environ.get("HYDRADB_BOLT_URI", "bolt://127.0.0.1:7687")
    store = HydraDBStore(bolt, auth=("neo4j", os.environ["HYDRADB_TOKEN"]))
    ledger = Ledger.for_namespace(args.namespace)
    async with SelfGraph(store, namespace=args.namespace) as graph:
        if args.cmd == "export":
            out = Path(args.out) if args.out else default_snapshot_path()
            if out.exists() and not args.overwrite:
                print(f"REFUSED: {out} exists (pass --overwrite or another --out)", file=sys.stderr)
                return EXIT_REFUSED
            result = await export(graph, args.namespace, out, ledger)
            result["file"] = str(out)
        else:
            try:
                result = await restore(graph, args.namespace, Path(args.file), ledger)
            except Refused as exc:
                print(f"REFUSED: {exc}", file=sys.stderr)
                return EXIT_REFUSED
    print(json.dumps(result, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    from tracer import settings  # noqa: F401  (loads .env)

    p = argparse.ArgumentParser(description="Export or restore a graph namespace snapshot")
    sub = p.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="write data/snapshots/graph-<date>.jsonl (+ .meta.json)")
    ex.add_argument("--namespace", default=os.environ.get("SELFGRAPH_NAMESPACE", "tracer"))
    ex.add_argument("--out", default=None)
    ex.add_argument("--overwrite", action="store_true")
    rs = sub.add_parser("restore", help="restore a snapshot into an empty namespace")
    rs.add_argument("file")
    rs.add_argument("--namespace", default=os.environ.get("SELFGRAPH_NAMESPACE", "tracer"))
    return asyncio.run(_run(p.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
