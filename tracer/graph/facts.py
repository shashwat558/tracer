"""Cached extraction + article -> the arguments of one SelfGraph ``insert.text`` call. Pure: no I/O.

Steps, in order:

1. ``retype``: map every entity type onto ENTITY_TYPES (``Company`` -> ``Org``, SelfGraph's ``Thing``
   fallback -> ``Other``, ...). Ids derive from type + name, so ids and relation endpoints are rewritten
   and entities that now share an id are merged.
2. ``resolve``: the entity-resolution seam (E2). Takes and returns an ``Extraction``. Identity by default
   (SelfGraph's ``default`` resolver runs at insert time); the build passes a
   :class:`tracer.graph.resolve.ResolutionPlan`, which renames entities to canonical names.
3. ``attach_quotes``: the relation pass puts a verbatim ``quote`` in each relation's properties. It moves
   to the relation's evidence with exact character offsets into the article text, and the evidence
   ``chunk_id`` is set to the stored chunk that contains it. A quote not found in the text is dropped
   (the evidence keeps its chunk).
4. Article scaffolding (NOTES_APIS.md section 3): one ``Article`` entity per article, an
   ``Article -PUBLISHED_BY-> Org`` (publisher) relation, and ``Article -MENTIONS-> Entity`` for each entity
   with no other relation in the article, with the first passage that names it as evidence.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any

from selfgraph import Extraction
from selfgraph import ids as sg_ids
from selfgraph.extraction import chunk_text
from selfgraph.models import EntityInput, EvidenceInput, RelationInput

from tracer.graph.extract import ENTITY_TYPES, ChunkSpan, ExtractRecord, article_text
from tracer.ingest.articles import Article

Resolver = Callable[[Extraction], Extraction]

ARTICLE_TYPE = "Article"
PUBLISHER_TYPE = "Org"
PUBLISHED_BY = "PUBLISHED_BY"
MENTIONS = "MENTIONS"
OTHER = "Other"

_TYPE_SYNONYMS: dict[str, str] = {
    **{t.lower(): t for t in ENTITY_TYPES},
    **dict.fromkeys(
        ("people", "individual", "human", "author", "journalist", "politician", "executive", "athlete",
         "celebrity", "official"),
        "Person",
    ),
    **dict.fromkeys(
        ("organization", "organisation", "company", "corporation", "corp", "business", "agency", "government",
         "institution", "team", "club", "party", "political party", "publisher", "nonprofit", "university",
         "school", "union", "band", "league", "court", "media", "news outlet", "bank", "firm", "startup"),
        "Org",
    ),
    **dict.fromkeys(
        ("service", "software", "app", "application", "device", "platform", "technology", "game",
         "video game", "vehicle", "drug", "model", "hardware", "website", "tool", "brand"),
        "Product",
    ),
    **dict.fromkeys(
        ("conference", "election", "tournament", "match", "war", "incident", "holiday", "sale", "deal",
         "launch", "trial", "lawsuit", "announcement"),
        "Event",
    ),
    **dict.fromkeys(
        ("place", "country", "city", "state", "region", "gpe", "address", "continent", "venue", "facility",
         "province", "county", "town", "nation"),
        "Location",
    ),
}  # fmt: skip


def canonical_type(raw: str) -> str:
    """Map an extracted type onto ENTITY_TYPES; anything unknown (including SelfGraph's Thing) is Other."""
    return _TYPE_SYNONYMS.get(" ".join(raw.replace("_", " ").split()).lower(), OTHER)


def identity(extraction: Extraction) -> Extraction:
    return extraction


# --- 1. retype ----------------------------------------------------------------------------------------------


def _entity_key(ent: EntityInput) -> str:
    return ent.id or sg_ids.entity_id(ent.type, ent.name)


def retype(extraction: Extraction) -> Extraction:
    """Coerce entity types to ENTITY_TYPES, rewriting ids and relation endpoints, merging collisions."""
    remap: dict[str, str] = {}
    merged: dict[str, EntityInput] = {}
    for ent in extraction.entities:
        new_type = canonical_type(ent.type)
        new_id = sg_ids.entity_id(new_type, ent.name)
        remap[_entity_key(ent)] = new_id
        if new_id in merged:
            have = merged[new_id]
            have.aliases = list(dict.fromkeys([*have.aliases, ent.name, *ent.aliases]))
            have.aliases = [a for a in have.aliases if a != have.name]
        else:
            merged[new_id] = EntityInput(type=new_type, name=ent.name, aliases=list(ent.aliases))
    relations = merge_relations(
        r.model_copy(
            update={
                "from_entity": remap.get(r.from_entity, r.from_entity),
                "to_entity": remap.get(r.to_entity, r.to_entity),
            }
        )
        for r in extraction.relations
    )
    return Extraction(entities=list(merged.values()), relations=relations)


def merge_relations(relations: Iterable[RelationInput]) -> list[RelationInput]:
    """Fold relations that share SelfGraph's id (endpoints + type), keeping all their evidence."""
    out: dict[str, RelationInput] = {}
    for rel in relations:
        rid = rel.id or sg_ids.relation_id(rel.from_entity, rel.type, rel.to_entity)
        if rid not in out:
            out[rid] = rel
            continue
        have = out[rid]
        have.properties = {**rel.properties, **have.properties}
        have.event_time = have.event_time or rel.event_time
        have.evidence = [*have.evidence, *(e for e in rel.evidence if e not in have.evidence)]
    return list(out.values())


# --- 3. quotes -> evidence ----------------------------------------------------------------------------------


class _Chunks:
    """The article's chunks as stored by SelfGraph now, plus the spans the extraction was made from."""

    def __init__(self, article_id: str, text: str, cached: list[ChunkSpan]) -> None:
        self.article_id = article_id
        self.text = text
        version = sg_ids.source_version_id(article_id, sg_ids.content_hash(text.encode("utf-8")))
        self.spans = [(c.start_offset, c.end_offset) for c in chunk_text(text)]
        self.ids = [sg_ids.chunk_id(version, i) for i in range(len(self.spans))]
        self.cached = {sg_ids.chunk_id(version, c.index): (c.start, c.end) for c in cached}

    def span_of(self, chunk_id: str | None) -> tuple[int, int] | None:
        """Span the extraction saw for this chunk id (from the cache), else the stored one."""
        if chunk_id is None:
            return None
        if chunk_id in self.cached:
            return self.cached[chunk_id]
        return self.spans[self.ids.index(chunk_id)] if chunk_id in self.ids else None

    def chunk_at(self, offset: int, end: int | None = None) -> str | None:
        """Id of the stored chunk holding [offset, end) whole, else the first one holding `offset`.

        Chunks overlap, so a span near a boundary can sit in two: prefer one that contains all of it.
        """
        stop = offset + 1 if end is None else max(end, offset + 1)
        pairs = list(zip(self.ids, self.spans, strict=True))
        for cid, (lo, hi) in pairs:
            if lo <= offset and stop <= hi:
                return cid
        for cid, (lo, hi) in pairs:
            if lo <= offset < hi:
                return cid
        return None

    def find(self, needle: str, within: tuple[int, int] | None = None) -> tuple[int, int] | None:
        """Exact, then whitespace-insensitive, then case-insensitive search for `needle`."""
        words = needle.split()
        if not words:
            return None
        start, end = within or (0, len(self.text))
        if (i := self.text.find(needle.strip(), start, end)) >= 0:
            return i, i + len(needle.strip())
        pattern = re.compile(r"\s+".join(re.escape(w) for w in words))
        m = pattern.search(self.text, start, end) or re.compile(pattern.pattern, re.IGNORECASE).search(
            self.text, start, end
        )
        return (m.start(), m.end()) if m else None


def _quoted(rel: RelationInput, chunks: _Chunks) -> RelationInput:
    """Move the relation's `quote` property into its evidence, with offsets and the chunk that holds it."""
    props = dict(rel.properties)
    quote = props.pop("quote", None)
    evidence = [_rechunk(e, chunks) for e in rel.evidence]
    rel = rel.model_copy(update={"properties": props, "evidence": evidence})
    if not isinstance(quote, str) or not quote.strip():
        return rel
    found = None
    for ev in rel.evidence:  # prefer the chunk(s) the relation was extracted from
        if (span := chunks.span_of(ev.chunk_id)) and (found := chunks.find(quote, span)):
            break
    if (found := found or chunks.find(quote)) is None:
        return rel  # a quote the text doesn't contain is never stored
    start, end = found
    cited = EvidenceInput(
        source_id=chunks.article_id,
        chunk_id=chunks.chunk_at(start, end),
        quote=chunks.text[start:end],
        start_offset=start,
        end_offset=end,
    )
    rel.evidence = [cited, *(e for e in rel.evidence if e.chunk_id != cited.chunk_id)]
    return rel


def _rechunk(ev: EvidenceInput, chunks: _Chunks) -> EvidenceInput:
    """Point chunk-level evidence at the stored chunk (a no-op unless chunking changed since extraction)."""
    span = chunks.span_of(ev.chunk_id)
    if span is None or ev.chunk_id in chunks.ids and chunks.spans[chunks.ids.index(ev.chunk_id)] == span:
        return ev
    return ev.model_copy(update={"chunk_id": chunks.chunk_at(span[0], span[1])})


def attach_quotes(extraction: Extraction, chunks: _Chunks) -> Extraction:
    return Extraction(
        entities=extraction.entities, relations=[_quoted(r, chunks) for r in extraction.relations]
    )


# --- 4. article scaffolding ---------------------------------------------------------------------------------


def article_entity_id(article_id: str) -> str:
    return f"article:{article_id}"


def _mention_evidence(article_id: str, ent: EntityInput, chunks: _Chunks) -> list[EvidenceInput]:
    for name in (ent.name, *ent.aliases):
        if found := chunks.find(name):
            start, end = found
            return [
                EvidenceInput(
                    source_id=article_id,
                    chunk_id=chunks.chunk_at(start, end),
                    quote=chunks.text[start:end],
                    start_offset=start,
                    end_offset=end,
                )
            ]
    return [EvidenceInput(source_id=article_id)]


def scaffold(article: Article, extraction: Extraction, chunks: _Chunks) -> Extraction:
    """Add the Article entity, its publisher, PUBLISHED_BY, and MENTIONS for entities with no relation."""
    art_id = article_entity_id(article.id)
    article_ent = EntityInput(
        id=art_id,
        type=ARTICLE_TYPE,
        name=" ".join(article.title.split()) or article.id,
        properties={
            "article_id": article.id,
            "title": article.title,
            "source": article.source,
            "url": article.url,
            "category": article.category,
            "published_at": article.published_at.isoformat(),
        },
    )
    publisher = EntityInput(type=PUBLISHER_TYPE, name=article.source)
    pub_id = sg_ids.entity_id(publisher.type, publisher.name)
    entities = [e for e in extraction.entities if _entity_key(e) != pub_id]
    if len(entities) != len(extraction.entities):  # the article also names its publisher: keep that record
        publisher = next(e for e in extraction.entities if _entity_key(e) == pub_id)
    linked = {r.from_entity for r in extraction.relations} | {r.to_entity for r in extraction.relations}
    relations = [
        *extraction.relations,
        RelationInput(
            from_entity=art_id,
            type=PUBLISHED_BY,
            to_entity=pub_id,
            evidence=[EvidenceInput(source_id=article.id)],
        ),
        *(
            RelationInput(
                from_entity=art_id,
                type=MENTIONS,
                to_entity=_entity_key(e),
                evidence=_mention_evidence(article.id, e, chunks),
            )
            for e in entities
            if _entity_key(e) not in linked
        ),
    ]
    return Extraction(entities=[article_ent, publisher, *entities], relations=relations)


# --- the mapping --------------------------------------------------------------------------------------------


def insert_args(
    article: Article, record: ExtractRecord, resolve: Resolver = identity, resolver: str = "default"
) -> dict[str, Any]:
    """Keyword arguments for ``graph.insert.text(**args)`` for one article.

    ``resolver`` is SelfGraph's insert-time mode. With an E2 plan (:mod:`tracer.graph.resolve`) as
    ``resolve`` the build passes ``"exact"``, so only the plan decides merges.
    """
    if record.article_id != article.id:
        raise ValueError(f"extraction is for {record.article_id}, not {article.id}")
    text = article_text(article)
    chunks = _Chunks(article.id, text, record.chunks)
    facts = scaffold(article, attach_quotes(resolve(retype(record.facts())), chunks), chunks)
    return {
        "text": text,
        "source_id": article.id,
        "event_time": article.published_at.isoformat(),
        "metadata": {
            "title": article.title,
            "source": article.source,
            "url": article.url,
            "category": article.category,
        },
        "facts": facts.model_dump(mode="json", exclude_none=True),
        "resolver": resolver,
        "redact": False,
    }
