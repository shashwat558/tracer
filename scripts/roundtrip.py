"""Phase 0 proof: write through SelfGraph (HydraDB backend), read back with raw Cypher.

Writes a tiny temporal graph into a throwaway namespace, then reads it back three ways
without SelfGraph: Bolt (neo4j driver), the HydraDB HTTP query API, and HydraDB's native
algo.MSpaths path procedure. Also checks SelfGraph's supersede + as_of behaviour, which
the live change detection relies on. Drops the namespace at the end.

Run: make roundtrip   (needs `make db-up` and a .env)
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import uuid

import httpx
from dotenv import load_dotenv
from neo4j import GraphDatabase
from selfgraph import HydraDBStore, SelfGraph

load_dotenv()
TOKEN = os.environ["HYDRADB_TOKEN"]
BOLT = os.environ.get("HYDRADB_BOLT_URI", "bolt://127.0.0.1:7687")
HTTP = os.environ.get("HYDRADB_HTTP_URL", "http://127.0.0.1:8443")
GRAPH = os.environ.get("HYDRADB_GRAPH", "default")
CELL = os.environ.get("HYDRADB_CELL", "cell-0")
NS = f"phase0-{uuid.uuid4().hex[:8]}"

SCHEMA = {
    "relations": [
        {"type": "CEO_OF", "from": {"types": ["Person"]}, "to": {"types": ["Company"], "max_count": 1}},
    ]
}
TEXT_V1 = "Acme Corp named Jane Doe as chief executive in January 2023."
TEXT_V2 = "Acme Corp replaced Jane Doe with John Roe as chief executive in March 2024."


def ok(label: str, cond: bool, detail: object = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {label}" + (f": {detail}" if detail != "" else ""))
    if not cond:
        sys.exit(1)


async def write_with_selfgraph() -> None:
    store = HydraDBStore(BOLT, auth=("neo4j", TOKEN))
    async with SelfGraph(store, namespace=NS, schema=SCHEMA, contradiction="supersede") as g:
        # Facts supplied with their text: no LLM needed for the proof, but the text is stored
        # as a source with chunks, so evidence and passages exist as they will for articles.
        await g.insert.text(
            TEXT_V1,
            source_id="article-1",
            event_time="2023-01-15",
            metadata={"title": "Acme names CEO", "publisher": "Example Wire"},
            facts={
                "entities": [
                    {"type": "Person", "name": "Jane Doe"},
                    {"type": "Company", "name": "Acme Corp"},
                ],
                "relations": [
                    {"from_entity": "person:jane-doe", "type": "CEO_OF", "to_entity": "company:acme",
                     "evidence": [{"quote": "named Jane Doe as chief executive"}]},
                ],
            },
        )
        r2 = await g.insert.text(
            TEXT_V2,
            source_id="article-2",
            event_time="2024-03-10",
            facts={
                "entities": [
                    {"type": "Person", "name": "John Roe"},
                    {"type": "Company", "name": "Acme Corp"},
                ],
                "relations": [
                    {"from_entity": "person:john-roe", "type": "CEO_OF", "to_entity": "company:acme",
                     "evidence": [{"quote": "replaced Jane Doe with John Roe"}]},
                ],
            },
        )
        print("selfgraph insert warnings:", [w.code for w in r2.warnings])

        now = await g.retrieve("who is the chief executive of Acme", depth=1)
        then = await g.retrieve("who is the chief executive of Acme", depth=1, as_of="2023-06-01")
        cur = sorted(r.from_entity for r in now.subgraph.relations if r.type == "CEO_OF")
        old = sorted(r.from_entity for r in then.subgraph.relations if r.type == "CEO_OF")
        ok("SelfGraph supersede: current CEO", cur == ["person:john-roe"], cur)
        ok("SelfGraph as_of 2023-06-01 CEO", old == ["person:jane-doe"], old)
        # find_path walks current relations only, so the retired Jane edge is not walkable.
        path = await g.find_path("person:john-roe", "company:acme", max_depth=2)
        ok("SelfGraph find_path john -> acme", path.found, [s.entity.id for s in path.steps])


def read_with_bolt() -> None:
    driver = GraphDatabase.driver(BOLT, auth=("neo4j", TOKEN))
    with driver.session(database=GRAPH) as s:
        ents = s.run(
            "MATCH (n:Entity) WHERE n.ns = $ns "
            "RETURN n.sid AS sid, n.name AS name, n.type AS type ORDER BY sid",
            ns=NS,
        ).data()
        rels = s.run(
            "MATCH (a:Entity)-[r:RELATES]->(b:Entity) WHERE r.ns = $ns AND r.etype = 'CEO_OF' "
            "RETURN a.sid AS src, b.sid AS dst, r.is_current AS current, r.event_time AS event_time, "
            "r.invalidated_at AS invalidated_at ORDER BY event_time",
            ns=NS,
        ).data()
    driver.close()
    print("bolt entities:", json.dumps(ents))
    print("bolt CEO_OF versions:", json.dumps(rels))
    ok("Bolt read: entities written by SelfGraph", {e["sid"] for e in ents} >= {
        "person:jane-doe", "person:john-roe", "company:acme"}, len(ents))
    cur = [r for r in rels if r["current"]]
    ok("Bolt read: one current CEO_OF, older one closed",
       len(cur) == 1 and cur[0]["src"] == "person:john-roe" and any(r["invalidated_at"] for r in rels),
       f"{len(rels)} versions")


def read_with_http() -> None:
    def q(query: str, **params: object) -> dict:
        resp = httpx.post(
            f"{HTTP}/v1/graphs/{GRAPH}/query",
            headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
            json={"cell_id": CELL, "query": query, "parameters": params},
            timeout=30,
        )
        body = resp.json()
        if "error" in body or "rows" not in body:
            raise RuntimeError(body)
        return body

    body = q("MATCH (n:Entity) WHERE n.ns = $ns AND n.name = 'Acme Corp' RETURN n.sid AS sid", ns=NS)
    sids = [row[0].get("value") for row in body["rows"]]
    ok("HTTP API read: Acme by name", sids == ["company:acme"], sids)

    # Native GraphBLAS path procedure on SelfGraph's layout (label Entity, edge type RELATES).
    # List values must be inlined literals (list parameters are rejected by HydraDB).
    mp = q(
        "CALL algo.MSpaths({sourceLabel: 'Entity', sourceProperty: 'sid', "
        "sourceValues: ['person:jane-doe'], targetValues: ['person:john-roe'], "
        "relTypes: ['RELATES'], relDirection: 'both', maxLen: 3, pathCount: 5, "
        "pairwise: false, resultLimit: 50}) YIELD path RETURN path"
    )
    paths = [row[0]["value"] for row in mp["rows"]]
    hops = [[n["properties"].get("sid", {}).get("String") for n in p["nodes"]] for p in paths]
    ok("HTTP API algo.MSpaths jane -> john", len(paths) >= 1, hops)


def drop_namespace() -> None:
    async def _drop() -> None:
        async with SelfGraph(HydraDBStore(BOLT, auth=("neo4j", TOKEN)), namespace=NS) as g:
            print("drop:", await g.drop_namespace())

    asyncio.run(_drop())
    print(f"dropped namespace {NS}")


if __name__ == "__main__":
    print(f"namespace: {NS}")
    asyncio.run(write_with_selfgraph())
    read_with_bolt()
    read_with_http()
    if "--keep" not in sys.argv:
        drop_namespace()
    print("ROUNDTRIP OK")
