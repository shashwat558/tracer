"""Seeding (E6): match a plan's entities and sources to graph nodes by normalised name and alias.

No embeddings. Names are compared with E2's key, :func:`tracer.graph.resolve.normalize_name`, so a question
says "U.S." or "Alphabet Inc." and still finds the node E2 built for "United States" or "Alphabet".

:class:`GraphIndex` is one read of every entity and every ``PUBLISHED_BY`` edge of a namespace, keyed by
``(type, key)`` for each name and usable alias. It is cached per namespace (``ttl`` seconds) so a question
costs no scan. Matching, best first:

1. the plan entity's name, under its planned type (score 1.0);
2. one of its planned aliases, or the name matching a graph alias, under that type (0.9);
3. the same under another type, since the planner's type guess can differ from the extractor's (0.75).

Sources (news outlets) match publisher nodes (targets of ``PUBLISHED_BY``): the same key (1.0), or the
named outlet is the leading words of a publisher's name, e.g. "CNBC" for "CNBC | World Business News
Leader" (0.8). The planner drops an entity whose name equals a named source, so every source is also tried
as an ordinary entity (always, not only when no publisher matches): an outlet that is the subject of a
question, or that also appears in article text as an organisation, is not lost. Any seed that is a
publisher node gets ``role="publisher"``.

A seed's ``origin`` says whether a plan entity matched it (``"entity"``) or only a named source
(``"source"``). Traversal treats source-only Org nodes as secondary: for a question that names only an
outlet, the outlet's own articles come first (see :mod:`tracer.retrieve.traverse`).

Cache: the index is held per graph connection (weakly, ``GraphReader.cache_owner``) and namespace, for
``INDEX_TTL_S`` seconds. It does not watch the graph. ``clear_index_cache(graph)`` only drops the indexes
held for that graph object, so a writer on its own SelfGraph connection (the M4 live loop) should call
``clear_index_cache(namespace=ns)`` after each write batch, which drops that namespace's index for every
connection in this process. Readers in another process rely on the TTL (or ``load_index(refresh=True)``).
"""

from __future__ import annotations

import time
import weakref
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

from tracer.graph.facts import ARTICLE_TYPE
from tracer.graph.resolve import normalize_name, usable_alias
from tracer.retrieve.graph_reader import EntityRow, GraphReader
from tracer.retrieve.planner import ENTITY_TYPES, Plan

INDEX_TTL_S = 300.0
MAX_SEEDS_PER_NAME = 3  # an ambiguous name ("Jordan") seeds at most this many nodes

Via = Literal["name", "alias", "other_type", "publisher", "publisher_prefix"]


class Seed(BaseModel):
    sid: str
    name: str
    type: str
    role: Literal["entity", "publisher"] = "entity"
    origin: Literal["entity", "source"] = "entity"  # matched from plan.entities, or only from plan.sources
    matched: str  # the plan text that matched
    via: Via
    score: float


@dataclass(frozen=True)
class ArticleInfo:
    article_id: str
    sid: str
    title: str
    publisher: str  # the outlet's name as the article metadata gives it
    publisher_sid: str | None
    published_at: str | None  # ISO timestamp

    @property
    def date(self) -> str | None:
        return self.published_at[:10] if self.published_at else None


@dataclass
class GraphIndex:
    namespace: str
    entities: dict[str, EntityRow]
    by_key: dict[tuple[str, str], set[str]]  # (type, normalised key) -> sids, from names and aliases
    name_keys: dict[tuple[str, str], set[str]]  # names only
    publishers: dict[str, str]  # publisher sid -> name
    articles: dict[str, ArticleInfo]  # article_id -> info
    loaded_at: float = field(default_factory=time.monotonic)

    @classmethod
    async def load(cls, reader: GraphReader) -> GraphIndex:
        rows = await reader.entities()
        published = await reader.published_by()
        entities = {r.sid: r for r in rows}
        by_key: dict[tuple[str, str], set[str]] = defaultdict(set)
        name_keys: dict[tuple[str, str], set[str]] = defaultdict(set)
        for r in rows:
            if r.type == ARTICLE_TYPE or not r.name.strip():
                continue
            key = normalize_name(r.name, r.type)
            name_keys[(r.type, key)].add(r.sid)
            by_key[(r.type, key)].add(r.sid)
            for alias in r.aliases:
                akey = normalize_name(alias, r.type)
                if akey and usable_alias(akey, key):
                    by_key[(r.type, akey)].add(r.sid)
        pub_of = {p.article: p for p in published}
        publishers = {p.publisher: entities[p.publisher].name for p in published if p.publisher in entities}
        articles: dict[str, ArticleInfo] = {}
        for r in rows:
            if r.type != ARTICLE_TYPE:
                continue
            props = r.properties
            aid = str(props.get("article_id") or r.sid.split(":", 1)[-1])
            edge = pub_of.get(r.sid)
            articles[aid] = ArticleInfo(
                article_id=aid,
                sid=r.sid,
                title=str(props.get("title") or r.name),
                publisher=str(props.get("source") or (publishers.get(edge.publisher, "") if edge else "")),
                publisher_sid=edge.publisher if edge else None,
                published_at=str(props.get("published_at") or (edge and edge.published_at) or "") or None,
            )
        return cls(reader.namespace, entities, dict(by_key), dict(name_keys), publishers, articles)

    def article_of_sid(self, sid: str) -> ArticleInfo | None:
        return self.articles.get(sid.split(":", 1)[-1]) if sid.startswith("article:") else None

    def name(self, sid: str) -> str:
        row = self.entities.get(sid)
        return row.name if row else sid

    # --- matching ---------------------------------------------------------------------------------------

    def match_entity(self, name: str, etype: str, aliases: list[str] | tuple[str, ...] = ()) -> list[Seed]:
        """Graph nodes for one plan entity, best first (ties all kept, at most MAX_SEEDS_PER_NAME)."""
        types = [etype, *(t for t in ENTITY_TYPES if t != etype)]
        found: dict[str, Seed] = {}
        for t_i, t in enumerate(types):
            for text_i, text in enumerate([name, *aliases]):
                if not text or not text.strip():
                    continue
                key = normalize_name(text, t)
                exact = self.name_keys.get((t, key), set())
                for sid in self.by_key.get((t, key), set()):
                    if t_i:
                        via: Via = "other_type"
                        score = 0.75
                    elif text_i == 0 and sid in exact:
                        via, score = "name", 1.0
                    else:
                        via, score = "alias", 0.9
                    if sid not in found or found[sid].score < score:
                        row = self.entities[sid]
                        found[sid] = Seed(
                            sid=sid,
                            name=row.name,
                            type=row.type,
                            matched=text,
                            via=via,
                            score=score,
                            role="publisher" if sid in self.publishers else "entity",
                        )
            if found and t_i == 0:
                break  # a match under the planned type beats any other type
        ranked = sorted(found.values(), key=lambda s: (-s.score, s.sid))
        best = ranked[0].score if ranked else 0.0
        return [s for s in ranked if s.score == best][:MAX_SEEDS_PER_NAME]

    def match_publisher(self, source: str) -> list[Seed]:
        """Publisher nodes for a named outlet: same key, else the outlet is the publisher's leading words."""
        key = normalize_name(source, "Org")
        if not key:
            return []
        out = []
        for sid, pname in self.publishers.items():
            pkey = normalize_name(pname, "Org")
            if pkey == key:
                via: Via = "publisher"
                score = 1.0
            elif len(key) >= 3 and pkey.startswith(key + " "):
                via, score = "publisher_prefix", 0.8
            else:
                continue
            row = self.entities[sid]
            out.append(
                Seed(
                    sid=sid,
                    name=row.name,
                    type=row.type,
                    role="publisher",
                    matched=source,
                    via=via,
                    score=score,
                )
            )
        return sorted(out, key=lambda s: (-s.score, s.sid))


def seed(plan: Plan, index: GraphIndex) -> list[Seed]:
    """Seeds for a plan: its entities and its sources, one Seed per graph node (the best match wins)."""
    seeds: dict[str, Seed] = {}

    def add(found: list[Seed], origin: Literal["entity", "source"]) -> None:
        for s in found:
            have = seeds.get(s.sid)
            best = s if have is None or have.score < s.score else have
            from_entity = origin == "entity" or (have is not None and have.origin == "entity")
            seeds[s.sid] = best.model_copy(update={"origin": "entity" if from_entity else "source"})

    for ent in plan.entities:
        add(index.match_entity(ent.name, ent.type, ent.aliases), "entity")
    for source in plan.sources:
        add(index.match_publisher(source), "source")
        add(index.match_entity(source, "Org"), "source")
    return sorted(seeds.values(), key=lambda s: (s.role != "entity", -s.score, s.sid))


# graph connection (held weakly, so a dropped one frees its slot and its id can never alias another's)
# -> namespace -> index
_CACHE: weakref.WeakKeyDictionary[Any, dict[str, GraphIndex]] = weakref.WeakKeyDictionary()


async def load_index(reader: GraphReader, *, ttl: float = INDEX_TTL_S, refresh: bool = False) -> GraphIndex:
    """The namespace's :class:`GraphIndex`, cached per graph connection and namespace for ``ttl`` seconds.

    ``refresh=True`` reloads it (call after writing to the namespace). An owner that cannot be weakly
    referenced is never cached."""
    owner = reader.cache_owner
    try:
        slot = _CACHE.setdefault(owner, {})
    except TypeError:
        return await GraphIndex.load(reader)
    cached = slot.get(reader.namespace)
    if cached is not None and not refresh and time.monotonic() - cached.loaded_at < ttl:
        return cached
    index = await GraphIndex.load(reader)
    slot[reader.namespace] = index
    return index


def clear_index_cache(owner: Any = None, namespace: str | None = None) -> None:
    """Forget cached indexes: all of them; one namespace for every connection (``namespace=`` alone, the
    hook for writers); one graph connection's; or one namespace of one connection."""
    if owner is None:
        if namespace is None:
            _CACHE.clear()
        else:
            for per_ns in list(_CACHE.values()):
                per_ns.pop(namespace, None)
        return
    target = owner.cache_owner if hasattr(owner, "cache_owner") else owner
    try:
        slot = _CACHE.get(target)
    except TypeError:
        return
    if slot is None:
        return
    if namespace is None:
        slot.clear()
    else:
        slot.pop(namespace, None)
