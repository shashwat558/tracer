"""Graph traversal (E6): seeds -> scored paths -> source passages, as one typed :class:`Retrieval`.

    retrieval = await retrieve_graph(plan, store=graph, hops="multi")   # or hops=1

Strategies are general news-graph strategies, chosen by the planner's question type and the graph's
shape, never by question wording:

- **comparison / temporal** ("articles"): the seed entities' own relations, each tied to the article that
  states it (its evidence). Articles from the publishers the question names, and articles that touch
  several seeds, rank first; publisher articles are read in date order straight from Cypher
  (``ORDER BY`` the ``PUBLISHED_BY`` valid time). Evidence is returned in date order, so the answerer can
  compare what each outlet said and when. "Seed entities" are the ones the plan's entities matched. A
  question that names only an outlet reads the outlet's own articles instead; an Org node that matches the
  outlet's name only (the outlet as it appears in article text) adds its relations as a second tier, ranked
  after them. If the outlet is not a publisher in the graph, that Org node is the subject and leads.
- **inference / other / null** ("paths"): multi-source paths between all seeds with ``algo.MSpaths``
  (at most ``max_hops`` edges, both directions), scored by length and edge confidence. With fewer than two
  seeds, or no path, the seeds' direct relations are used instead ("one_hop").
- ``hops=1`` (the ``graph_1hop`` ablation) never calls ``MSpaths``: only the seeds' direct relations.
  ``hops="multi"`` (``graph_multihop``) adds ``MSpaths`` to the article strategy when there are two or more
  seeds.

Versions: ``MSpaths`` and plain matches walk every stored version of a relation, so each hop is collapsed
to one relation id. A hop is **superseded** when that relation has no live version (none current with
``invalidated_at`` / ``valid_to`` unset): it was retired, e.g. replaced by a newer contradicting fact. A
relation that has both a retired and a current version is the current one (not superseded); the retired
copy is a duplicate. Paths that differ only in versions are one path.

Hints are soft: named publishers and the plan's dates (parsed defensively; the planner sometimes adds
dates the question never stated) raise a path's score and never remove one.

Fallback: no seed -> ``fallback_reason="no_seed"``; seeds but no relation or path -> ``"no_path"``; paths
but no quotable passage -> ``"no_evidence"``. E7 then falls back to BM25 and logs it; this module never
imports a text retriever.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from tracer.graph.facts import MENTIONS, PUBLISHED_BY
from tracer.retrieve.graph_reader import (
    ChunkRow,
    EdgeVersion,
    EvidenceRow,
    GraphReader,
    HydraGraphReader,
    RawPath,
)
from tracer.retrieve.planner import Plan, TimeConstraint
from tracer.retrieve.seed import ArticleInfo, GraphIndex, Seed, load_index, seed

log = logging.getLogger(__name__)

Hops = Literal[1, "multi"]
MAX_HOPS = 3
MAX_PATHS = 50
MAX_EVIDENCE = 8
MIN_PATH_COUNT = 10  # MSpaths paths per seed pair, at least (version duplicates count against it)
MAX_PUBLISHER_ARTICLES = 30  # articles read for a question that names only an outlet
MAX_RELATIONS = 150  # direct relations considered per question (hub seeds have hundreds)
PASSAGE_CHARS = 280  # how far a passage may extend on each side of its quote, to a sentence boundary

# Hop confidence by kind: an extracted relation is a stated fact; MENTIONS only says the article names
# the entity; PUBLISHED_BY is metadata.
KIND_WEIGHT = {MENTIONS: 0.6, PUBLISHED_BY: 0.5}
SUPERSEDED_WEIGHT = 0.5
LENGTH_DECAY = 0.7
PUBLISHER_BONUS = 1.5
DATE_BONUS = 1.2
SEED_BONUS = 1.3


# --- result types -------------------------------------------------------------------------------------------


class Hop(BaseModel):
    from_entity: str = Field(description="Relation source sid (the relation's own direction).")
    from_name: str
    relation: str
    to_entity: str
    to_name: str
    relation_id: str
    article_id: str | None = None
    publisher: str | None = None
    date: str | None = Field(default=None, description="The article's publication date (YYYY-MM-DD).")
    event_time: str | None = None
    superseded: bool = False
    confidence: float = 1.0


class GraphPath(BaseModel):
    nodes: list[str]
    hops: list[Hop]
    score: float
    tier: int = Field(default=0, description="0 = main strategy; 1 = supplementary, ranked after tier 0.")

    @property
    def superseded(self) -> bool:
        return any(h.superseded for h in self.hops)


class Evidence(BaseModel):
    article_id: str
    publisher: str | None
    date: str | None
    passage: str = Field(description="Verbatim article text around the quote (sentence bounded).")
    quote: str
    relation_id: str
    chunk_id: str | None = None
    start_offset: int | None = None
    end_offset: int | None = None


class Retrieval(BaseModel):
    mode: str  # "1" or "multi"
    question_type: str
    strategy: str = "none"  # "articles", "paths", "one_hop", "articles+paths" or "none"
    seeds: list[Seed] = Field(default_factory=list)
    paths: list[GraphPath] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    fallback_reason: str | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.fallback_reason is None


# --- soft hints ---------------------------------------------------------------------------------------------

_DATE = re.compile(r"^\s*(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?")


def parse_date(value: Any, *, end: bool = False) -> date | None:
    """``YYYY``, ``YYYY-MM`` or ``YYYY-MM-DD`` (anything after is ignored) as the first or last day it
    covers. Anything else, including impossible dates, is ``None``."""
    if not isinstance(value, str):
        return None
    m = _DATE.match(value)
    if not m:
        return None
    try:
        year = int(m.group(1))
        month = int(m.group(2)) if m.group(2) else (12 if end else 1)
        if m.group(3):
            return date(year, month, int(m.group(3)))
        if not end:
            return date(year, month, 1)
        nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
        return date.fromordinal(nxt.toordinal() - 1)
    except ValueError:
        return None


def date_windows(constraints: Sequence[TimeConstraint]) -> list[tuple[date, date]]:
    """Soft date windows from the plan. Unparseable or missing dates give no window."""
    out = []
    for tc in constraints:
        lo, hi = parse_date(tc.start), parse_date(tc.end or tc.start, end=True)
        if lo is None and hi is None:
            continue
        if tc.relation == "after" and lo:
            window = (lo, date.max)
        elif tc.relation == "before" and lo:
            window = (date.min, lo)
        else:
            window = (lo or date.min, hi or date.max)
        if window[0] <= window[1]:
            out.append(window)
    return out


def _in_windows(day: str | None, windows: Sequence[tuple[date, date]]) -> bool:
    d = parse_date(day)
    return d is not None and any(lo <= d <= hi for lo, hi in windows)


@dataclass
class _Hints:
    publishers: set[str]  # publisher sids named by the question
    windows: list[tuple[date, date]]
    seeds: set[str]
    order: str | None  # "earlier" / "later" / "first" / "latest" from the plan


# --- versions and hops --------------------------------------------------------------------------------------


@dataclass
class _Rel:
    """One relation (all its versions collapsed)."""

    rid: str
    etype: str
    src: str
    dst: str
    superseded: bool
    event_time: str | None
    source_count: int

    @classmethod
    def collapse(cls, versions: Iterable[EdgeVersion]) -> _Rel:
        vs = list(versions)
        live = [v for v in vs if v.live]
        pick = max(live or vs, key=lambda v: (v.revision, v.event_time or ""))
        return cls(pick.rid, pick.etype, pick.src, pick.dst, not live, pick.event_time, pick.source_count)

    @property
    def confidence(self) -> float:
        c = KIND_WEIGHT.get(self.etype, 1.0) * min(1.0, 0.8 + 0.1 * max(self.source_count, 1))
        return c * (SUPERSEDED_WEIGHT if self.superseded else 1.0)


@dataclass
class _Candidate:
    nodes: tuple[str, ...]
    rids: tuple[str, ...]
    article: str | None = None  # pinned article for one-hop article paths
    tier: int = 0  # 0 = the question's main strategy; 1 = supplementary, ranked after every tier-0 path

    @property
    def key(self) -> tuple[str, ...]:
        fwd = (*self.rids, self.article or "")
        return min(fwd, (*reversed(self.rids), self.article or ""))


def dedupe_paths(raw: Iterable[RawPath]) -> list[_Candidate]:
    """One candidate per distinct sequence of relations (versions and reversed walks are duplicates).

    A path that goes through a publisher node on two ``PUBLISHED_BY`` edges (article -> outlet <- article)
    is dropped: every two articles of one outlet are joined that way, so it says nothing.
    """
    seen: set[tuple[str, ...]] = set()
    out = []
    for p in raw:
        if len(p.edges) != len(p.nodes) - 1 or not p.edges:
            continue
        if any(
            p.edges[i].etype == PUBLISHED_BY and p.edges[i + 1].etype == PUBLISHED_BY
            for i in range(len(p.edges) - 1)
        ):
            continue
        cand = _Candidate(p.nodes, tuple(e.rid for e in p.edges))
        if cand.key in seen or len(set(p.nodes)) != len(p.nodes):
            continue
        seen.add(cand.key)
        out.append(cand)
    return out


# --- evidence -----------------------------------------------------------------------------------------------

_SENTENCE_END = re.compile(r"[.!?][\"'”’)]*\s|\n")


def passage_from(chunk: ChunkRow | None, ev: EvidenceRow, width: int = PASSAGE_CHARS) -> str | None:
    """Verbatim chunk text around the evidence quote, widened to sentence boundaries (at most ``width``
    characters each side). The quote itself when the chunk is missing or does not contain it."""
    quote = ev.quote
    if not quote:
        return None
    if chunk is None or not chunk.text:
        return quote
    text = chunk.text
    pos = -1
    if ev.start_offset is not None and chunk.start_offset is not None:
        local = ev.start_offset - chunk.start_offset
        if 0 <= local and text[local : local + len(quote)] == quote:
            pos = local
    if pos < 0:
        pos = text.find(quote)
    if pos < 0:
        return quote
    lo_limit, hi_limit = max(0, pos - width), min(len(text), pos + len(quote) + width)
    start = lo_limit
    for m in _SENTENCE_END.finditer(text, lo_limit, pos):
        start = m.end()
    if start == lo_limit and lo_limit > 0:  # no boundary in range: start at a word
        space = text.find(" ", lo_limit, pos)
        start = space + 1 if space >= 0 else pos
    end = hi_limit
    after = _SENTENCE_END.search(text, pos + len(quote), hi_limit)
    if after:
        end = after.start() + 1
    elif hi_limit < len(text):
        space = text.rfind(" ", pos + len(quote), hi_limit)
        end = space if space >= 0 else pos + len(quote)
    return text[start:end].strip() or quote


def _best_evidence(rows: Sequence[EvidenceRow], index: GraphIndex, hints: _Hints) -> EvidenceRow | None:
    """The evidence row to cite for a hop: a named publisher's article first, then one in the date window,
    then one with a quote, then the earliest article."""

    def rank(e: EvidenceRow) -> tuple[int, int, int, str]:
        art = index.articles.get(e.article_id or "")
        named = bool(art and art.publisher_sid in hints.publishers)
        in_window = bool(art and _in_windows(art.date, hints.windows))
        return (-named, -in_window, -bool(e.quote), (art.published_at or "") if art else "~")

    return min(rows, key=rank) if rows else None


# --- traversal ----------------------------------------------------------------------------------------------


def as_reader(store: Any) -> GraphReader:
    if hasattr(store, "edges_of") and hasattr(store, "paths"):
        return store  # type: ignore[no-any-return]
    return HydraGraphReader(store)


class _Run:
    def __init__(
        self, reader: GraphReader, index: GraphIndex, plan: Plan, seeds: list[Seed], hops: Hops,
        max_paths: int, max_hops: int, max_evidence: int,
    ) -> None:  # fmt: skip
        self.reader, self.index, self.plan, self.seeds, self.hops = reader, index, plan, seeds, hops
        self.max_paths, self.max_hops, self.max_evidence = max_paths, max_hops, max_evidence
        self.hints = _Hints(
            publishers={s.sid for s in seeds if s.role == "publisher"},
            windows=date_windows(plan.time_constraints),
            seeds={s.sid for s in seeds},
            order=next((tc.order for tc in plan.time_constraints if tc.order), None),
        )
        self.rels: dict[str, _Rel] = {}
        self._versions: dict[str, set[EdgeVersion]] = defaultdict(set)  # every version seen, per relation
        self.evidence: dict[str, list[EvidenceRow]] = {}
        self.timings: dict[str, float] = {}

    async def _timed(self, name: str, coro: Any) -> Any:
        t = time.perf_counter()
        try:
            return await coro
        finally:
            self.timings[name] = self.timings.get(name, 0.0) + round((time.perf_counter() - t) * 1000, 1)

    def add_edges(self, edges: Iterable[EdgeVersion]) -> dict[str, _Rel]:
        """Record edge versions and re-collapse their relations over **every** version seen so far, so a
        relation one strategy saw live is never marked superseded because another walked only a retired
        copy. Returns the touched relations."""
        touched = set()
        for e in edges:
            self._versions[e.rid].add(e)
            touched.add(e.rid)
        out = {rid: _Rel.collapse(self._versions[rid]) for rid in touched}
        self.rels.update(out)
        return out

    # candidate generation

    async def one_hop(
        self, *, pin_articles: bool, sids: Sequence[str] | None = None, tier: int = 0
    ) -> list[_Candidate]:
        """The seeds' direct relations (not PUBLISHED_BY: outlets are handled as hints)."""
        entity_seeds = list(sids or [])
        if not entity_seeds:
            entity_seeds = [s.sid for s in self.seeds if s.role == "entity"] or [s.sid for s in self.seeds]
        edges = await self._timed("edges", self.reader.edges_of(entity_seeds))
        rels = {rid: r for rid, r in self.add_edges(edges).items() if r.etype != PUBLISHED_BY}

        def prior(r: _Rel) -> tuple[int, int, float, str]:
            both = r.src in self.hints.seeds and r.dst in self.hints.seeds
            return (-both, r.etype == MENTIONS, -r.confidence, r.rid)

        chosen = sorted(rels.values(), key=prior)[:MAX_RELATIONS]
        await self.load_evidence([r.rid for r in chosen])
        out = []
        for r in chosen:
            start = r.src if r.src in self.hints.seeds else r.dst
            nodes = (start, r.dst if start == r.src else r.src)
            if pin_articles:  # one candidate per article that states the relation
                arts = {e.article_id for e in self.evidence.get(r.rid, []) if e.article_id}
                pinned = [_Candidate(nodes, (r.rid,), a, tier) for a in sorted(arts)]
                out += pinned or [_Candidate(nodes, (r.rid,), None, tier)]
            else:
                out.append(_Candidate(nodes, (r.rid,), None, tier))
        return out

    async def multi_paths(self) -> list[_Candidate]:
        sids = [s.sid for s in self.seeds]
        if len(sids) < 2:
            return []
        pairs = len(sids) * (len(sids) - 1) // 2
        # pathCount is per pair: enough for the cap twice over (duplicate versions use up slots), split
        # across the pairs. resultLimit is shared with other namespaces' copies of the ids, so over-ask.
        path_count = max(MIN_PATH_COUNT, math.ceil(2 * self.max_paths / pairs))
        raw = await self._timed(
            "mspaths",
            self.reader.paths(
                sids, max_len=self.max_hops, path_count=path_count,
                result_limit=min(5000, max(500, pairs * path_count * 4)),
            ),
        )  # fmt: skip
        cands = dedupe_paths(raw)
        walked = self.add_edges(e for p in raw for e in p.edges)

        def prior(c: _Candidate) -> tuple[int, float]:
            return (len(c.rids), -sum(walked[r].confidence for r in c.rids) / len(c.rids))

        cands = sorted(cands, key=prior)[: self.max_paths * 4]
        # A hop the walk only saw retired versions of is re-checked against all its stored versions: its
        # current version may simply not have been returned (pathCount counts version duplicates).
        src = {e.rid: e.src for p in raw for e in p.edges}
        recheck = sorted({(src[r], r) for c in cands for r in c.rids if walked[r].superseded})
        if recheck:
            self.add_edges(await self._timed("versions", self.reader.versions(recheck)))
        return cands

    async def load_evidence(self, rids: Sequence[str]) -> None:
        todo = [r for r in dict.fromkeys(rids) if r not in self.evidence]
        if not todo:
            return
        rows = await self._timed("evidence", self.reader.evidence(todo))
        for r in todo:
            self.evidence.setdefault(r, [])
        for e in rows:
            self.evidence.setdefault(e.rid, []).append(e)

    # scoring

    def _article(self, rid: str, pinned: str | None) -> tuple[EvidenceRow | None, ArticleInfo | None]:
        rows = self.evidence.get(rid, [])
        if pinned:
            rows = [e for e in rows if e.article_id == pinned] or rows
        ev = _best_evidence(rows, self.index, self.hints)
        return ev, self.index.articles.get(ev.article_id or "") if ev else None

    def build(self, cand: _Candidate, coverage: dict[str, int]) -> GraphPath | None:
        hops = []
        for rid in cand.rids:
            rel = self.rels.get(rid)
            if rel is None:
                return None
            ev, art = self._article(rid, cand.article)
            hops.append(
                Hop(
                    from_entity=rel.src, from_name=self.index.name(rel.src), relation=rel.etype,
                    to_entity=rel.dst, to_name=self.index.name(rel.dst), relation_id=rid,
                    article_id=art.article_id if art else (ev.article_id if ev else None),
                    publisher=art.publisher if art else None, date=art.date if art else None,
                    event_time=rel.event_time, superseded=rel.superseded, confidence=round(rel.confidence, 3),
                )
            )  # fmt: skip
        conf = math.exp(sum(math.log(max(h.confidence, 1e-6)) for h in hops) / len(hops))
        score = conf * LENGTH_DECAY ** (len(hops) - 1)
        if any(n in self.hints.seeds for n in cand.nodes[1:-1]):
            score *= SEED_BONUS
        if len(cand.rids) == 1 and cand.nodes[0] in self.hints.seeds and cand.nodes[-1] in self.hints.seeds:
            score *= SEED_BONUS  # a direct relation between two seeds
        if self.hints.publishers and any(self._named(h.article_id) for h in hops):
            score *= PUBLISHER_BONUS
        if self.hints.windows and any(_in_windows(h.date, self.hints.windows) for h in hops):
            score *= DATE_BONUS
        arts = {h.article_id for h in hops if h.article_id}
        if arts:  # an article that touches several seeds is worth more
            score *= 1 + 0.25 * (max(coverage.get(a, 1) for a in arts) - 1)
        return GraphPath(nodes=list(cand.nodes), hops=hops, score=round(score, 4), tier=cand.tier)

    def rank(self, cands: Sequence[_Candidate]) -> list[GraphPath]:
        coverage: dict[str, set[str]] = defaultdict(set)
        for rid, rows in self.evidence.items():
            rel = self.rels.get(rid)
            if rel is None:
                continue
            for e in rows:
                if e.article_id:
                    coverage[e.article_id] |= {rel.src, rel.dst} & self.hints.seeds
        cov = {a: len(s) for a, s in coverage.items()}
        seen: set[tuple[str, ...]] = set()
        built: set[tuple[tuple[str, str], ...]] = set()
        paths = []
        for c in cands:
            if c.key in seen:
                continue
            seen.add(c.key)
            if (p := self.build(c, cov)) is None:
                continue
            # The same relations cited from the same articles is one path, however it was found.
            hops = tuple((h.relation_id, h.article_id or "") for h in p.hops)
            if hops in built or hops[::-1] in built:
                continue
            built.add(hops)
            paths.append(p)
        paths.sort(key=lambda p: (p.tier, -p.score, len(p.hops), [h.relation_id for h in p.hops]))
        return paths[: self.max_paths]

    def _named(self, article_id: str | None) -> bool:
        art = self.index.articles.get(article_id or "")
        return bool(art and art.publisher_sid in self.hints.publishers)

    async def select_evidence(self, paths: Sequence[GraphPath], *, by_date: bool) -> list[Evidence]:
        """Passages for the top paths: one per distinct article first, then more, capped and deduped."""
        picks: list[tuple[Hop, EvidenceRow]] = []
        tier_of: dict[int, int] = {}
        for p in paths:
            for h in p.hops:
                rows = [e for e in self.evidence.get(h.relation_id, []) if e.quote]
                if h.article_id:
                    rows = [e for e in rows if e.article_id == h.article_id] or rows
                if ev := _best_evidence(rows, self.index, self.hints):
                    picks.append((h, ev))
                    tier_of[id(h)] = p.tier
        # Main-strategy passages before supplementary ones; within a tier the named outlets' first (stable,
        # so path order holds inside each group).
        picks.sort(key=lambda pick: (tier_of[id(pick[0])], not self._named(pick[1].article_id)))
        first_pass: list[tuple[Hop, EvidenceRow]] = []
        rest: list[tuple[Hop, EvidenceRow]] = []
        seen_articles: set[str | None] = set()
        for h, ev in picks:
            (rest if ev.article_id in seen_articles else first_pass).append((h, ev))
            seen_articles.add(ev.article_id)
        ordered = first_pass + rest
        chunk_ids = [ev.chunk_id for _, ev in ordered[: self.max_evidence * 3] if ev.chunk_id]
        chunks: dict[str, ChunkRow] = {}
        if chunk_ids:
            chunks = {c.cid: c for c in await self._timed("chunks", self.reader.chunks(chunk_ids))}
        out: list[Evidence] = []
        seen_text: set[tuple[str, str]] = set()
        for h, ev in ordered:
            if len(out) >= self.max_evidence:
                break
            passage = passage_from(chunks.get(ev.chunk_id or ""), ev)
            if not passage or not ev.article_id:
                continue
            key = (ev.article_id, passage)
            if key in seen_text or any(
                o.article_id == ev.article_id and (passage in o.passage or o.passage in passage) for o in out
            ):
                continue
            seen_text.add(key)
            art = self.index.articles.get(ev.article_id)
            out.append(
                Evidence(
                    article_id=ev.article_id, publisher=art.publisher if art else h.publisher,
                    date=art.date if art else h.date, passage=passage, quote=ev.quote or passage,
                    relation_id=h.relation_id, chunk_id=ev.chunk_id, start_offset=ev.start_offset,
                    end_offset=ev.end_offset,
                )
            )  # fmt: skip
        if by_date:  # undated passages last, whichever way the dates run
            newest = self.hints.order in ("later", "latest")
            dated = sorted((e for e in out if e.date), key=lambda e: e.date or "", reverse=newest)
            out = dated + [e for e in out if not e.date]
        return out

    async def publisher_articles(self) -> list[_Candidate]:
        """Used when no entity seed exists: the named outlets' articles, read in date order by Cypher
        (``ORDER BY`` the PUBLISHED_BY valid time, newest first when the plan asks for the latest, with a
        ``LIMIT``), and their relations (MENTIONS and extracted facts) as one-hop candidates."""
        if not self.hints.publishers:
            return []
        pubs = sorted(self.hints.publishers)
        newest = self.hints.order in ("later", "latest")
        rows = await self._timed(
            "publisher_articles",
            self.reader.publisher_articles(pubs, newest_first=newest, limit=MAX_PUBLISHER_ARTICLES),
        )
        if not rows:
            return []
        articles = [r.article for r in rows[:MAX_PUBLISHER_ARTICLES]]
        edges = await self._timed("edges", self.reader.edges_of(articles))
        rels = {rid: r for rid, r in self.add_edges(edges).items() if r.etype != PUBLISHED_BY}
        chosen = sorted(rels.values(), key=lambda r: (r.etype == MENTIONS, -r.confidence, r.rid))
        chosen = chosen[:MAX_RELATIONS]
        await self.load_evidence([r.rid for r in chosen])
        return [_Candidate((r.src, r.dst), (r.rid,)) for r in chosen]


async def retrieve_graph(
    plan: Plan,
    *,
    store: Any,
    hops: Hops | str | int = "multi",
    index: GraphIndex | None = None,
    max_paths: int = MAX_PATHS,
    max_hops: int = MAX_HOPS,
    max_evidence: int = MAX_EVIDENCE,
) -> Retrieval:
    """Seed the plan in the graph and traverse it (see the module docstring).

    ``store`` is a SelfGraph graph (anything with ``run_cypher`` and ``namespace``) or a
    :class:`~tracer.retrieve.graph_reader.GraphReader`. ``hops`` is ``1`` or ``"multi"``.
    """
    mode: Hops = 1 if str(hops) == "1" else "multi"
    t0 = time.perf_counter()
    reader = as_reader(store)
    if index is None:
        index = await load_index(reader)
    t_index = round((time.perf_counter() - t0) * 1000, 1)
    seeds = seed(plan, index)
    qtype = plan.question_type
    result = Retrieval(mode=str(mode), question_type=qtype, seeds=seeds)
    if not seeds:
        result.fallback_reason = "no_seed"
        result.timings_ms = {"index": t_index, "total": round((time.perf_counter() - t0) * 1000, 1)}
        return result

    run = _Run(reader, index, plan, seeds, mode, max_paths, max(1, min(max_hops, MAX_HOPS)), max_evidence)
    articles_first = qtype in ("comparison", "temporal")
    # Plan entities lead; an Org node matched only from a named source (an outlet that also appears in
    # article text) is secondary, unless the outlet is not a publisher here (then it is the subject).
    plan_entities = [s.sid for s in seeds if s.role == "entity" and s.origin == "entity"]
    source_entities = [s.sid for s in seeds if s.role == "entity" and s.origin == "source"]
    cands: list[_Candidate] = []
    strategy = []
    if articles_first:
        if plan_entities:
            cands += await run.one_hop(pin_articles=True, sids=plan_entities)
        elif run.hints.publishers:
            cands += await run.publisher_articles()
        if source_entities:
            secondary = bool(plan_entities or run.hints.publishers)
            cands += await run.one_hop(pin_articles=True, sids=source_entities, tier=int(secondary))
        strategy.append("articles")
        if mode == "multi" and (multi := await run.multi_paths()):
            cands += multi
            strategy.append("paths")
    else:
        if mode == "multi" and (multi := await run.multi_paths()):
            cands += multi
            strategy.append("paths")
        if not cands:
            cands += await run.one_hop(pin_articles=False)
            strategy.append("one_hop")
    # Evidence for the path candidates (already cut to 4x the cap); one-hop candidates have theirs.
    await run.load_evidence([rid for c in cands for rid in c.rids])
    paths = run.rank(cands)
    result.strategy = "+".join(strategy) or "none"
    result.paths = paths
    if not paths:
        result.fallback_reason = "no_path"
    else:
        result.evidence = await run.select_evidence(paths, by_date=articles_first)
        if not result.evidence:
            result.fallback_reason = "no_evidence"
    total = round((time.perf_counter() - t0) * 1000, 1)
    result.timings_ms = {"index": t_index, **run.timings, "total": total}
    log.info(
        "graph retrieval mode=%s type=%s seeds=%d paths=%d evidence=%d fallback=%s %.0fms",
        mode, qtype, len(seeds), len(paths), len(result.evidence), result.fallback_reason,
        result.timings_ms["total"],
    )  # fmt: skip
    return result
