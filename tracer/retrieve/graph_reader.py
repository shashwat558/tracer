"""Read-only access to the news graph for seeding and traversal (E6), behind a small typed interface.

:class:`GraphReader` is what :mod:`tracer.retrieve.seed` and :mod:`tracer.retrieve.traverse` call. The
real one, :class:`HydraGraphReader`, runs raw Cypher on HydraDB through SelfGraph's ``run_cypher``; unit
tests pass an in-memory fake with the same methods.

HydraDB rules this module follows (``NOTES_APIS.md``):

- Every ``MATCH`` is anchored on a label plus an indexed property (``sid``, ``target_id``), and the
  namespace is checked with ``NOT x.ns <> $ns``, which the engine applies as a filter instead of walking
  the (very broad) ``ns`` index. SelfGraph's own HydraDB store does the same
  (``selfgraph/stores/hydradb.py`` ``_same``). Only the two index scans that read a whole namespace use
  ``x.ns = $ns``.
- Reads take no list parameters (``UNWIND`` is a write-only input): a lookup of several ids is a
  ``UNION ALL`` of anchored matches, each with its own scalar parameter.
- ``algo.MSpaths`` needs its values inlined as a list literal. Only graph ids that came out of the graph
  (never user text) are inlined, escaped per ``USING-HYDRADB.md``, and checked against the id shape first.
- ``algo.MSpaths`` is **not namespace-scoped**: the same ``sid`` exists in every namespace built from the
  same articles, and each returns its own paths. ``pathCount`` is per node pair, so other namespaces do
  not crowd a pair out, but ``resultLimit`` is shared: we over-ask and keep only this namespace's paths.
- Null cells come back as ``None`` over Bolt.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

# SelfGraph ids: a lowercase type prefix, a colon, then a slug (``org:ftx``, ``article:a_1``,
# ``relation:4b12...``). No quotes are expected, but escaping handles them anyway.
_GRAPH_ID = re.compile(r"^[a-z][a-z0-9_.-]*:[^\x00-\x1f]+$")
_BATCH = 40  # ids per UNION ALL lookup (one query each), well under the 64 KiB query cap


@dataclass(frozen=True)
class EntityRow:
    sid: str
    name: str
    type: str
    aliases: tuple[str, ...] = ()
    properties: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)


@dataclass(frozen=True)
class PublishedRow:
    """One ``Article -PUBLISHED_BY-> Org`` edge: ``published_at`` is the edge's valid time."""

    article: str  # the Article entity sid, ``article:<article_id>``
    publisher: str
    published_at: str | None


@dataclass(frozen=True)
class EdgeVersion:
    """One stored version of a relation. Versions of one relation share ``rid``."""

    rid: str
    etype: str
    src: str
    dst: str
    is_current: bool
    event_time: str | None = None
    invalidated_at: str | None = None
    valid_to: str | None = None
    source_count: int = 0
    revision: int = 0

    @property
    def live(self) -> bool:
        """A current version that nothing has retired (not invalidated, no end of validity)."""
        return self.is_current and not self.invalidated_at and not self.valid_to


@dataclass(frozen=True)
class RawPath:
    nodes: tuple[str, ...]  # sids in walk order
    edges: tuple[EdgeVersion, ...]  # edges[i] joins nodes[i] and nodes[i + 1], in either direction


@dataclass(frozen=True)
class EvidenceRow:
    rid: str  # the relation (or entity) the evidence supports
    article_id: str | None
    chunk_id: str | None
    quote: str | None
    start_offset: int | None
    end_offset: int | None
    confidence: float | None = None


@dataclass(frozen=True)
class ChunkRow:
    cid: str
    text: str
    start_offset: int | None


class GraphReader(Protocol):
    """Everything E6 reads from the graph. All ids are SelfGraph ids."""

    namespace: str

    @property
    def cache_owner(self) -> object:
        """The object the namespace index is cached on (held weakly): the graph connection, so a new
        reader over the same graph reuses the index, and a dropped graph takes its index with it."""
        ...

    async def entities(self) -> list[EntityRow]: ...

    async def published_by(self) -> list[PublishedRow]: ...

    async def edges_of(self, sids: Sequence[str]) -> list[EdgeVersion]: ...

    async def versions(self, edges: Sequence[tuple[str, str]]) -> list[EdgeVersion]:
        """Every stored version of each ``(src sid, relation id)``."""
        ...

    async def publisher_articles(
        self, publishers: Sequence[str], *, newest_first: bool = False, limit: int = 150
    ) -> list[PublishedRow]:
        """The articles of these publishers by publication time (oldest or newest first), at most
        ``limit`` per publisher."""
        ...

    async def evidence(self, rids: Sequence[str]) -> list[EvidenceRow]: ...

    async def chunks(self, cids: Sequence[str]) -> list[ChunkRow]: ...

    async def paths(
        self, sids: Sequence[str], *, max_len: int, path_count: int, result_limit: int
    ) -> list[RawPath]: ...


def cypher_string_list(values: Iterable[str]) -> str:
    """An escaped Cypher list literal of graph ids (``USING-HYDRADB.md``: backslashes first, then quotes).

    Raises ``ValueError`` for anything that is not shaped like a SelfGraph id, so free text can never be
    inlined by mistake.
    """
    out = []
    for v in values:
        if not isinstance(v, str) or not _GRAPH_ID.match(v):
            raise ValueError(f"not a graph id: {v!r}")
        out.append("'" + v.replace("\\", "\\\\").replace("'", "\\'") + "'")
    return "[" + ", ".join(out) + "]"


def sort_published(rows: Iterable[PublishedRow], *, newest_first: bool = False) -> list[PublishedRow]:
    """By publication time, oldest or newest first; undated rows last either way."""
    dated = sorted(
        (r for r in rows if r.published_at), key=lambda r: r.published_at or "", reverse=newest_first
    )
    return dated + [r for r in rows if not r.published_at]


def _int(v: Any) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _properties(doc: Any) -> dict[str, Any]:
    """A record's user properties from its JSON ``doc`` (``properties_json`` inside it)."""
    if not isinstance(doc, str):
        return {}
    try:
        record = json.loads(doc)
        props = record.get("properties_json") or "{}"
        out = json.loads(props) if isinstance(props, str) else props
    except (ValueError, AttributeError):
        return {}
    return out if isinstance(out, dict) else {}


def _aliases(doc: Any) -> tuple[str, ...]:
    if not isinstance(doc, str):
        return ()
    try:
        raw = json.loads(doc).get("aliases") or []
    except (ValueError, AttributeError):
        return ()
    return tuple(a for a in raw if isinstance(a, str) and a.strip())


def _valid_to(props: dict[str, Any]) -> str | None:
    for key in ("valid_to", "valid_until"):
        v = props.get(key)
        if v:
            return str(v)
    return None


def edge_from_row(row: dict[str, Any]) -> EdgeVersion:
    """An edge version from a ``MATCH`` row (aliases below) or an ``MSpaths`` relationship (``fa``/``tb``)."""
    return EdgeVersion(
        rid=str(row.get("rid") or row.get("sid")),
        etype=str(row.get("etype")),
        src=str(row.get("src") or row.get("fa")),
        dst=str(row.get("dst") or row.get("tb")),
        is_current=bool(row.get("is_current")),
        event_time=row.get("event_time") or None,
        invalidated_at=row.get("invalidated_at") or None,
        valid_to=_valid_to(_properties(row.get("doc"))),
        source_count=_int(row.get("source_count")),
        revision=_int(row.get("revision")),
    )


_EDGE_COLUMNS = (
    "a.sid AS src, b.sid AS dst, r.sid AS rid, r.etype AS etype, r.is_current AS is_current, "
    "r.event_time AS event_time, r.invalidated_at AS invalidated_at, r.source_count AS source_count, "
    "r.revision AS revision, r.doc AS doc"
)


def _batches(items: Sequence[Any], n: int = _BATCH) -> Iterable[Sequence[Any]]:
    for i in range(0, len(items), n):
        yield items[i : i + n]


class HydraGraphReader:
    """:class:`GraphReader` over a SelfGraph graph (anything with ``run_cypher`` and ``namespace``)."""

    def __init__(self, graph: Any, namespace: str | None = None) -> None:
        self.graph = graph
        self.namespace = namespace or graph.namespace

    @property
    def cache_owner(self) -> object:
        return self.graph

    async def _rows(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        result = await self.graph.run_cypher(query, {"ns": self.namespace, **(params or {})})
        return list(result.rows)

    async def _union(self, parts: Sequence[str], ids: Sequence[str]) -> list[dict[str, Any]]:
        """``UNION ALL`` of one anchored match per id (``$i0, $i1, ...``), batched."""
        rows: list[dict[str, Any]] = []
        for batch in _batches(list(dict.fromkeys(ids))):
            params = {f"i{i}": v for i, v in enumerate(batch)}
            query = " UNION ALL ".join(p.replace("$id", f"$i{i}") for i in range(len(batch)) for p in parts)
            rows += await self._rows(query, params)
        return rows

    async def entities(self) -> list[EntityRow]:
        rows = await self._rows(
            "MATCH (n:Entity) WHERE n.ns = $ns "
            "RETURN n.sid AS sid, n.name AS name, n.type AS type, n.doc AS doc"
        )
        return [
            EntityRow(
                sid=r["sid"],
                name=r.get("name") or "",
                type=r.get("type") or "Other",
                aliases=_aliases(r.get("doc")),
                properties=_properties(r.get("doc")),
            )
            for r in rows
            if r.get("sid")
        ]

    async def published_by(self) -> list[PublishedRow]:
        rows = await self._rows(
            "MATCH (a:Entity)-[r:RELATES]->(p:Entity) WHERE r.ns = $ns AND r.etype = 'PUBLISHED_BY' "
            "AND r.is_current = true "
            "RETURN a.sid AS article, p.sid AS publisher, r.event_time AS published_at"
        )
        return [PublishedRow(r["article"], r["publisher"], r.get("published_at")) for r in rows]

    async def edges_of(self, sids: Sequence[str]) -> list[EdgeVersion]:
        where = f"WHERE NOT r.ns <> $ns RETURN {_EDGE_COLUMNS}"
        parts = (
            f"MATCH (a:Entity {{sid: $id}})-[r:RELATES]->(b:Entity) {where}",
            f"MATCH (a:Entity)-[r:RELATES]->(b:Entity {{sid: $id}}) {where}",
        )
        return [edge_from_row(r) for r in await self._union(parts, sids)]

    async def versions(self, edges: Sequence[tuple[str, str]]) -> list[EdgeVersion]:
        rows: list[dict[str, Any]] = []
        for batch in _batches(list(dict.fromkeys(edges))):
            params: dict[str, Any] = {}
            parts = []
            for i, (src, rid) in enumerate(batch):
                params[f"s{i}"], params[f"r{i}"] = src, rid
                parts.append(
                    f"MATCH (a:Entity {{sid: $s{i}}})-[r:RELATES {{sid: $r{i}}}]->(b:Entity) "
                    f"WHERE NOT r.ns <> $ns RETURN {_EDGE_COLUMNS}"
                )
            rows += await self._rows(" UNION ALL ".join(parts), params)
        return [edge_from_row(r) for r in rows]

    async def publisher_articles(
        self, publishers: Sequence[str], *, newest_first: bool = False, limit: int = 150
    ) -> list[PublishedRow]:
        order = "DESC" if newest_first else "ASC"
        query = (
            "MATCH (a:Entity)-[r:RELATES]->(p:Entity {sid: $id}) WHERE NOT r.ns <> $ns "
            "AND r.etype = 'PUBLISHED_BY' AND r.is_current = true "
            "RETURN a.sid AS article, p.sid AS publisher, r.event_time AS published_at "
            f"ORDER BY published_at {order} LIMIT {max(1, int(limit))}"
        )
        rows: list[dict[str, Any]] = []
        for pub in dict.fromkeys(publishers):  # one query each, so the engine orders and limits by date
            rows += await self._rows(query, {"id": pub})
        out = [PublishedRow(r["article"], r["publisher"], r.get("published_at")) for r in rows]
        return sort_published(out, newest_first=newest_first)[: max(1, int(limit))]

    async def evidence(self, rids: Sequence[str]) -> list[EvidenceRow]:
        part = (
            "MATCH (e:Evidence {target_id: $id}) WHERE NOT e.ns <> $ns RETURN e.target_id AS rid, "
            "e.source_id AS article_id, e.chunk_id AS chunk_id, e.quote AS quote, "
            "e.start_offset AS start_offset, e.end_offset AS end_offset, e.confidence AS confidence"
        )
        rows = await self._union([part], rids)
        return [
            EvidenceRow(
                rid=r["rid"],
                article_id=r.get("article_id"),
                chunk_id=r.get("chunk_id"),
                quote=r.get("quote"),
                start_offset=r.get("start_offset"),
                end_offset=r.get("end_offset"),
                confidence=r.get("confidence"),
            )
            for r in rows
        ]

    async def chunks(self, cids: Sequence[str]) -> list[ChunkRow]:
        part = (
            "MATCH (c:Chunk {sid: $id}) WHERE NOT c.ns <> $ns "
            "RETURN c.sid AS cid, c.text AS text, c.start_offset AS start_offset"
        )
        rows = await self._union([part], cids)
        return [ChunkRow(r["cid"], r.get("text") or "", r.get("start_offset")) for r in rows]

    async def paths(
        self, sids: Sequence[str], *, max_len: int, path_count: int, result_limit: int
    ) -> list[RawPath]:
        values = cypher_string_list(dict.fromkeys(sids))
        query = (
            "CALL algo.MSpaths({sourceLabel: 'Entity', sourceProperty: 'sid', "
            f"sourceValues: {values}, targetValues: {values}, relTypes: ['RELATES'], relDirection: 'both', "
            "maxLen: $max_len, pathCount: $path_count, pairwise: true, resultLimit: $limit}) "
            "YIELD path RETURN path"
        )
        rows = await self._rows(
            query, {"max_len": int(max_len), "path_count": int(path_count), "limit": int(result_limit)}
        )
        out = []
        for row in rows:
            path = row.get("path") or {}
            nodes = path.get("nodes") or []
            rels = path.get("relationships") or []
            if not nodes or any(n.get("ns") != self.namespace for n in nodes):
                continue  # another namespace's copy of the same ids
            out.append(
                RawPath(tuple(str(n.get("sid")) for n in nodes), tuple(edge_from_row(e) for e in rels))
            )
        return out
