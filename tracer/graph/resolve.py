"""E2 entity resolution: normalise names, merge on aliases and abbreviations, ask an LLM about close pairs.

Resolution runs over the cached extractions of every article in a build, before any fact reaches SelfGraph,
and is deterministic: the same extractions (and the same cached judge verdicts) give the same plan.

Rules, in order (each merge is tagged with the rule that made it):

1. ``normalise``: :func:`normalize_name` folds case, punctuation, whitespace, dotted initials, possessives,
   a leading "The" and, for ``Org``, company suffixes (Inc, Corp, Ltd, LLC, plc, Co, Group, ...). Names with
   the same key are one entity. SelfGraph's own id derivation (``selfgraph.ids.entity_id``) folds case,
   punctuation and, for org-like types only, the same suffix list plus "the"; it does not fold possessives,
   dotted initials or the abbreviation table, so two names can share our key and still get two SelfGraph
   ids. :meth:`ResolutionPlan.rewrite` renames every entity to its key's canonical surface name (keeping the
   old name as an alias) so SelfGraph derives one id. These are id-level folds, like SelfGraph's, with no
   merge record.
2. ``abbreviation``: a small, generic table of well-known country and organisation variants ("U.S." / "US"
   / "United States") is part of the key (so it is a rename, like rule 1), and an all-caps name that spells
   the initials of exactly one other same-type name merges with it (CFTC, OSHA, MLB).
3. ``alias``: an extracted alias that matches another same-type entity's name or alias merges them, unless
   the alias is ambiguous: claimed by names that are not compatible with each other ("Baltimore" as an
   alias of both the Ravens and the Orioles). Ambiguous aliases are also dropped before insert, so SelfGraph
   cannot merge on them.
4. ``llm``: same-type pairs that are lexically close (SelfGraph's ``name_similarity`` in the band, and not
   ``distinct_names``) or where one name's words are a subset of the other's go to a batched LLM judge
   through :mod:`tracer.llm` (cached, logged, capped). Only "same" verdicts merge.

Rules 2 (initials), 3 and 4 are applied to the stored graph after insert with SelfGraph's
``entities.merge``, so each one has a reversible ``EntityMerge`` record (``entities.unmerge``). Inserts use
``resolver="exact"`` so SelfGraph makes no alias merges of its own beyond what this plan decides.

    uv run python -m tracer.graph.resolve --limit 20 --audit reports/entity_audit.md
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import random
import re
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from selfgraph import Extraction
from selfgraph import ids as sg_ids
from selfgraph.models import EntityInput
from selfgraph.resolution import distinct_names, name_similarity

from tracer.graph.extract import ExtractRecord, article_text, cache_path
from tracer.graph.facts import OTHER, canonical_type, merge_relations, retype
from tracer.ingest.articles import Article, load_articles
from tracer.llm import (
    QuotaExhausted,
    StructuredOutputError,
    acomplete_json,
    current_run_id,
    data_dir,
    resolve_model,
    runs_dir,
)

log = logging.getLogger("tracer.graph.resolve")

NORMALISE, ABBREVIATION, ALIAS, LLM = "normalise", "abbreviation", "alias", "llm"
RULES = (NORMALISE, ABBREVIATION, ALIAS, LLM)
MAX_JUDGED = 75  # judged pairs per run (RESOLVE_MAX_JUDGED): 3 calls at 25 pairs per call

# --- 1. normalisation ---------------------------------------------------------------------------------------

# The same list SelfGraph folds for org-like types (selfgraph/ids.py `_ENTITY_SUFFIXES`, minus "the", which we
# strip as a prefix for every type), so our key and SelfGraph's id never disagree about a suffix.
COMPANY_SUFFIXES = frozenset(
    {"inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited", "llc", "llp", "lp",
     "plc", "group", "holdings", "gmbh", "ag", "sa", "nv"}
)  # fmt: skip
SUFFIX_TYPES = frozenset({"Org"})

# Well-known country and organisation variants, as normalised keys. Generic world knowledge only.
KNOWN_VARIANTS: dict[str, str] = {
    **dict.fromkeys(("us", "usa", "united states of america", "the united states"), "united states"),
    **dict.fromkeys(("uk", "great britain and northern ireland"), "united kingdom"),
    "eu": "european union",
    "un": "united nations",
    "uae": "united arab emirates",
    "nyc": "new york city",
    "ussr": "soviet union",
}
VARIANT_TYPES = frozenset({"Location", "Org"})  # "US" is a country or a government, not a product
# Types where an all-caps name is usually an abbreviation of a longer name (not Person, not the Other bag).
ACRONYM_TYPES = frozenset({"Org", "Location", "Event", "Product"})

_APOSTROPHES = str.maketrans({c: "'" for c in "’‘ʼ`´"})
_MARKS = re.compile("[©®℠™]")
_DOTTED = re.compile(r"(?<!\w)[^\W\d_](?:\.[^\W\d_])+\.?(?!\w)")  # u.s. / u.s / l.a. -> us / la
_POSSESSIVE = re.compile(r"(?<=\w{3})'s$|(?<=\w{2}s)'$")
_WEB_TLD = re.compile(r"\.(?:com|net|org|io)(?!\w)")
_PUNCT = re.compile(r"[^\w\s]|_")
_STOPWORDS = frozenset({"of", "the", "and", "for", "in", "on", "at", "de", "a", "an", "to"})


def _base_key(name: str, etype: str) -> str:
    """Case, punctuation, whitespace, dotted initials, possessive, "The" and (Org) company-suffix folding."""
    s = unicodedata.normalize("NFKC", _MARKS.sub("", name)).casefold().translate(_APOSTROPHES).strip()
    s = s.lstrip("@#").strip()
    s = _POSSESSIVE.sub("", s).replace("'", "")
    s = _DOTTED.sub(lambda m: m.group().replace(".", ""), s)
    if etype in SUFFIX_TYPES:
        s = _WEB_TLD.sub("", s)
    words = _PUNCT.sub(" ", s.replace("&", " and ")).split()
    if len(words) > 1 and words[0] == "the":
        words = words[1:]
    if etype in SUFFIX_TYPES:
        while len(words) > 1 and (words[-1] in COMPANY_SUFFIXES or words[-1] == "and"):
            words.pop()
    return " ".join(words) or " ".join(name.casefold().split())


def normalize_name(name: str, type: str) -> str:
    """The resolution key of an entity name: equal keys (within one type) are the same entity.

    Pure and idempotent. ``type`` is mapped onto Tracer's entity types first (``company`` -> ``Org``).
    E6 uses this to match question entities to graph nodes: compare keys of the same type.
    """
    etype = canonical_type(type)
    key = _base_key(name, etype)
    if etype in VARIANT_TYPES:
        key = KNOWN_VARIANTS.get(key, key)
    return key


def usable_alias(alias_key: str, name_key: str) -> bool:
    """Whether an extracted alias may link entities (rule 3). Rejected:

    - short fragments: at most two words with a bare number or a word of one or two letters ("Go 3",
      "L.A.", "D-Backs"), which name many things;
    - a multi-word tail of the name that drops its first word ("Laptop Go 3" of "Surface Laptop Go 3").
      A one-word tail (a nickname or surname: "Braves", "Goff") is kept.
    """
    words, name = alias_key.split(), name_key.split()
    if len(words) <= 2 and any(w.isdigit() or len(w) <= 2 for w in words):
        return False
    return not (2 <= len(words) < len(name) and name[-len(words) :] == words)


def _initials(key: str, *, skip_stopwords: bool) -> str:
    words = key.split()
    if skip_stopwords:
        words = [w for w in words if w not in _STOPWORDS]
    return "".join(w[0] for w in words if w and not w.isdigit())


def _acronym_surface(name: str) -> bool:
    """An all-caps (or dotted) 2-6 letter name such as CFTC, U.N. or D.O.J."""
    letters = re.sub(r"[.\s&]", "", name.strip().lstrip("@"))
    return 2 <= len(letters) <= 6 and letters.isalpha() and letters.isupper()


def _compatible(a: str, b: str) -> bool:
    """Could two keys name the same thing? Used to tell an ambiguous alias from a shared one.

    SelfGraph's ``distinct_names`` vetoes first (different numbers, single letters, Jr/II suffixes, or a
    word with no counterpart: "2017 World Series" vs "World Series"). Then one name's words must be a subset
    of the other's, or one is the other's initials, or they are lexically very close.
    """
    if a == b:
        return True
    if distinct_names(a, b):
        return False
    ta, tb = set(a.split()), set(b.split())
    if ta <= tb or tb <= ta:
        return True
    for short, long in ((a, b), (b, a)):
        if " " not in short and short in {_initials(long, skip_stopwords=s) for s in (True, False)}:
            return True
    return name_similarity(a, b) >= 0.92


# --- mentions and the plan ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Mention:
    """One entity as extracted from one article (after retype)."""

    type: str
    name: str
    aliases: tuple[str, ...]
    article_id: str


Node = tuple[str, str]  # (type, normalised key)


@dataclass
class Merge:
    """Two nodes joined by a rule. ``detail`` says why (the shared alias, the acronym, the judge)."""

    type: str
    a: str
    b: str
    rule: str
    detail: str = ""


@dataclass
class Group:
    """One resolved entity: its canonical name and everything folded into it."""

    type: str
    canonical: str
    names: list[str]  # every extracted name folded into it, survivor's first
    surfaces: list[str]  # names and extracted aliases
    mentions: int  # entity occurrences across articles
    articles: list[str]
    rules: list[str]

    @property
    def merged(self) -> bool:
        """More than one extracted name ended up here (extracted aliases alone are not a merge)."""
        return len(set(self.names)) > 1


@dataclass
class JudgeStats:
    candidates: int = 0
    judged: int = 0
    same: int = 0
    skipped_over_cap: int = 0
    refused: int = 0  # merges (any rule) refused because they would join distinct names
    unanswered: int = (
        0  # pairs under the cap with no verdict (judge quota or a skipped batch): plan incomplete
    )


@dataclass
class ResolutionPlan:
    """Everything resolution decided, plus the pre-insert rewrite and the post-insert merge list."""

    surface: dict[Node, str]  # canonical surface name of each key
    parent: dict[Node, Node]  # union-find result: node -> group root (survivor node)
    merges: list[Merge]
    ambiguous_aliases: set[Node]
    mentions: dict[Node, int]
    articles: dict[Node, list[str]]
    names: dict[Node, list[str]]  # entity names (not aliases) that normalised to each key
    surfaces: dict[Node, list[str]]  # names and aliases
    judge: JudgeStats = field(default_factory=JudgeStats)

    # --- pre-insert rewrite (the facts.py `resolve` hook) ---------------------------------------------------

    def canonical_name(self, name: str, etype: str) -> str:
        return self.surface.get((etype, normalize_name(name, etype)), name)

    def __call__(self, extraction: Extraction) -> Extraction:
        return self.rewrite(extraction)

    def rewrite(self, extraction: Extraction) -> Extraction:
        """Rename entities to their key's canonical surface, drop ambiguous aliases, merge id collisions.

        Entities with an explicit ``id`` are left alone (SelfGraph never merges them either).
        """
        remap: dict[str, str] = {}
        out: dict[str, EntityInput] = {}
        for ent in extraction.entities:
            old_id = ent.id or sg_ids.entity_id(ent.type, ent.name)
            if ent.id:
                out.setdefault(old_id, ent)
                continue
            name = self.canonical_name(ent.name, ent.type)
            aliases = [
                a for a in dict.fromkeys([ent.name, *ent.aliases])
                if (ent.type, normalize_name(a, ent.type)) not in self.ambiguous_aliases
            ]  # fmt: skip
            new_id = sg_ids.entity_id(ent.type, name)
            remap[old_id] = new_id
            if new_id in out:
                have = out[new_id]
                aliases = [*have.aliases, *aliases]
                have.aliases = [a for a in dict.fromkeys(aliases) if a != have.name]
            else:
                out[new_id] = ent.model_copy(
                    update={"name": name, "aliases": [a for a in aliases if a != name]}, deep=True
                )
        relations = merge_relations(
            r.model_copy(
                update={
                    "from_entity": remap.get(r.from_entity, r.from_entity),
                    "to_entity": remap.get(r.to_entity, r.to_entity),
                }
            )
            for r in extraction.relations
        )
        return Extraction(entities=list(out.values()), relations=relations)

    def fingerprint(self) -> str:
        """A digest of everything that decides stored ids and merges: keys, canonical names, groups and
        dropped aliases. Two plans with the same fingerprint write the same graph."""
        blob = json.dumps(
            {
                "surface": sorted([*n, s] for n, s in self.surface.items()),
                "parent": sorted([*n, *r] for n, r in self.parent.items()),
                "ambiguous": sorted(list(n) for n in self.ambiguous_aliases),
            },
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    # --- groups ---------------------------------------------------------------------------------------------

    def root(self, node: Node) -> Node:
        return self.parent.get(node, node)

    def entity_id(self, node: Node) -> str:
        return sg_ids.entity_id(node[0], self.surface[node])

    def _fold_rules(self, node: Node) -> list[str]:
        """How the names of one key were folded: ``normalise`` and/or ``abbreviation`` (the variant table)."""
        bases = Counter(_base_key(s, node[0]) for s in self.names[node])
        rules = []
        if any(n > 1 for n in bases.values()):
            rules.append(NORMALISE)
        if len(bases) > 1:
            rules.append(ABBREVIATION)
        return rules

    def groups(self) -> list[Group]:
        members: dict[Node, list[Node]] = defaultdict(list)
        for node in sorted(self.surface):
            members[self.root(node)].append(node)
        rules: dict[Node, list[str]] = defaultdict(list)
        for m in self.merges:
            rules[self.root((m.type, m.a))].append(m.rule)
        out = []
        for root, nodes in sorted(members.items()):
            nodes = [root, *(n for n in nodes if n != root)]
            group_rules = {r for n in nodes for r in self._fold_rules(n)} | set(rules[root])
            out.append(
                Group(
                    type=root[0],
                    canonical=self.surface[root],
                    names=list(dict.fromkeys(s for n in nodes for s in self.names[n])),
                    surfaces=list(dict.fromkeys(s for n in nodes for s in self.surfaces[n])),
                    mentions=sum(self.mentions[n] for n in nodes),
                    articles=sorted({a for n in nodes for a in self.articles[n]}),
                    rules=sorted(group_rules, key=RULES.index),
                )
            )
        return out

    def merge_pairs(self) -> list[tuple[str, str]]:
        """(survivor id, absorbed id) for every post-insert merge, in a stable order."""
        pairs = []
        for node in sorted(self.surface):
            root = self.root(node)
            if root == node:
                continue
            survivor, absorbed = self.entity_id(root), self.entity_id(node)
            if survivor != absorbed:
                pairs.append((survivor, absorbed))
        return pairs

    def counts(self) -> dict[str, Any]:
        """Entity counts and merges by rule, computed from the plan alone.

        ``entities_selfgraph_ids`` is what SelfGraph's id derivation alone gives (``resolver="exact"``).
        A rename merge is one SelfGraph id folded away by our key: counted as ``abbreviation`` when the key
        came from the variant table, else ``normalise``.
        """
        raw = 0
        renames = Counter[str]()
        for node, names in self.names.items():
            ids_by_base: dict[str, set[str]] = defaultdict(set)
            for s in names:
                ids_by_base[_base_key(s, node[0])].add(sg_ids.entity_id(node[0], s))
            n_ids = len(set().union(*ids_by_base.values()))
            raw += n_ids
            table = len(ids_by_base) - 1  # each extra base key joined through KNOWN_VARIANTS
            renames[ABBREVIATION] += table
            renames[NORMALISE] += max(0, n_ids - 1 - table)
        rule_count = Counter(m.rule for m in self.merges)
        return {
            "entities_selfgraph_ids": raw,
            "entities_after_normalise": len(self.surface),
            "entities_after_resolution": len({self.root(n) for n in self.surface}),
            "merges_by_rule": {
                NORMALISE: renames[NORMALISE],
                ABBREVIATION: renames[ABBREVIATION] + rule_count[ABBREVIATION],
                ALIAS: rule_count[ALIAS],
                LLM: rule_count[LLM],
            },
            "ambiguous_aliases_dropped": len(self.ambiguous_aliases),
        }


class _UnionFind:
    """Groups of nodes; the root is the best-ranked member. A union that would put two names SelfGraph's
    ``distinct_names`` tells apart into one group ("Chad Pennington" and "Cole Pennington", each joined to a
    bare "Pennington") is refused, so merges never chain across distinct entities. So is one that would join
    two one-word names that are not :func:`_compatible` ("SMU" and "Mustangs", "Houston" and "Astros")."""

    def __init__(self, nodes: Iterable[Node], rank: Callable[[Node], Any]) -> None:
        self.parent = {n: n for n in nodes}
        self.members = {n: [n[1]] for n in self.parent}
        self.rank = rank
        self.refused = 0

    def find(self, n: Node) -> Node:
        while self.parent[n] != n:
            self.parent[n] = self.parent[self.parent[n]]
            n = self.parent[n]
        return n

    def union(self, a: Node, b: Node) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        pairs = [(x, y) for x in self.members[ra] for y in self.members[rb]]
        if any(distinct_names(x, y) for x, y in pairs) or any(
            not _compatible(x, y) for x, y in pairs if " " not in x and " " not in y
        ):
            self.refused += 1
            return False
        keep, drop = (ra, rb) if self.rank(ra) >= self.rank(rb) else (rb, ra)
        self.parent[drop] = keep
        self.members[keep] += self.members.pop(drop)
        return True


def _pick_surface(key: str, etype: str, counts: Counter[str]) -> str:
    """Canonical surface for a key: a full form over a variant (United States over U.S.), then the most
    frequent, then the longest, then the alphabetically first."""
    return min(counts, key=lambda s: (_base_key(s, etype) != key, -counts[s], -len(s), s))


# --- the judge ----------------------------------------------------------------------------------------------


class Verdict(BaseModel):
    id: int
    same: bool


class Verdicts(BaseModel):
    verdicts: list[Verdict]


JUDGE_SYSTEM = (
    "You resolve entities extracted from news articles. For each numbered pair, decide whether the two "
    "names refer to the same real-world entity of the given type. Use the context lines. Say same=true only "
    "when you are confident: a part of a name (a surname, a city name used for a team, a parent company) is "
    "not the same entity unless the context shows it is used as a name for it. Answer every id."
)


@dataclass(frozen=True)
class Pair:
    type: str
    a: str
    b: str
    similarity: float


def judge_prompt(pairs: Sequence[Pair], names: dict[Node, str], context: dict[Node, str]) -> str:
    lines = []
    for i, p in enumerate(pairs):
        lines.append(f"{i}. type={p.type}")
        for side in (p.a, p.b):
            node = (p.type, side)
            lines.append(f"   - {json.dumps(names[node])}: {json.dumps(context.get(node, ''))}")
    return "Pairs:\n" + "\n".join(lines)


def verdict_cache_path() -> Path:
    return data_dir() / "resolve_cache" / "verdicts.json"


class LLMJudge:
    """Batched pair judge over :func:`tracer.llm.acomplete_json`: cached, logged and spend-capped.

    Verdicts are also cached **per pair** (``data/resolve_cache/verdicts.json``), keyed on the model, the
    system prompt and exactly what the judge sees for the pair (type, both names, both context lines). Only
    pairs with no cached verdict are sent, batched in a stable order (type, then names), so adding articles
    re-pays only the new or changed pairs. tracer/llm.py's response cache sits underneath as before.

    With ``cache_only=True`` (the E3 from-cache rebuild) it never calls the LLM: pairs with no cached
    verdict are left unanswered and counted in ``self.uncached``, so the plan is incomplete and the build
    refuses instead of spending quota.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        run_id: str | None = None,
        batch_size: int = 25,
        cache_only: bool = False,
    ) -> None:
        self.model = model or os.environ.get("RESOLVE_MODEL") or resolve_model(None, "extract")
        self.run_id = current_run_id(run_id)
        self.batch_size = batch_size
        self.cache_only = cache_only
        self.quota: str | None = None
        self.cached_pairs = 0
        self.uncached = 0  # cache_only: pairs left unanswered because no verdict was cached

    def pair_key(self, pair: Pair, names: dict[Node, str], context: dict[Node, str]) -> str:
        a, b = (pair.type, pair.a), (pair.type, pair.b)
        blob = [
            self.model,
            JUDGE_SYSTEM,
            pair.type,
            names[a],
            names[b],
            context.get(a, ""),
            context.get(b, ""),
        ]
        return hashlib.sha256(json.dumps(blob, ensure_ascii=False).encode()).hexdigest()

    @staticmethod
    def _load() -> dict[str, bool]:
        try:
            raw = json.loads(verdict_cache_path().read_text())
        except (FileNotFoundError, ValueError):
            return {}
        return {str(k): bool(v) for k, v in raw.items()} if isinstance(raw, dict) else {}

    @staticmethod
    def _save(cache: dict[str, bool]) -> None:
        path = verdict_cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(cache, f, sort_keys=True)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    async def __call__(
        self, pairs: Sequence[Pair], names: dict[Node, str], context: dict[Node, str]
    ) -> dict[Pair, bool]:
        """Verdicts for the pairs: cached ones first, the rest ``batch_size`` per call. On QuotaExhausted,
        returns what it has so far (``self.quota`` is set; the next run asks only the rest)."""
        cache = self._load()
        keys = {p: self.pair_key(p, names, context) for p in pairs}
        out = {p: cache[k] for p, k in keys.items() if k in cache}
        self.cached_pairs = len(out)
        todo = sorted((p for p in pairs if p not in out), key=lambda p: (p.type, names[(p.type, p.a)],
                                                                          names[(p.type, p.b)]))  # fmt: skip
        if self.cache_only:
            self.uncached = len(todo)
            return out
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start : start + self.batch_size]
            try:
                reply = await acomplete_json(
                    judge_prompt(batch, names, context),
                    Verdicts,
                    purpose="resolve",
                    model=self.model,
                    system=JUDGE_SYSTEM,
                    run_id=self.run_id,
                )
            except QuotaExhausted as exc:
                log.warning("judge stopped by quota after %d of %d pairs: %s", len(out), len(pairs), exc)
                self.quota = str(exc)
                break
            except StructuredOutputError as exc:
                log.warning("judge batch %d skipped: %s", start // self.batch_size, exc)
                continue
            for v in reply.verdicts:
                if 0 <= v.id < len(batch):
                    out[batch[v.id]] = v.same
                    cache[keys[batch[v.id]]] = v.same
            self._save(cache)
        return out


PairJudge = Callable[[Sequence[Pair], dict[Node, str], dict[Node, str]], Any]


# --- building the plan --------------------------------------------------------------------------------------


def mentions_from(records: Iterable[ExtractRecord]) -> list[Mention]:
    out = []
    for record in records:
        for ent in retype(record.facts()).entities:
            if ent.id:
                continue
            out.append(Mention(ent.type, ent.name, tuple(ent.aliases), record.article_id))
    return out


def snippet(text: str, needle: str, width: int = 160) -> str | None:
    """The sentence-ish window around the first case-insensitive occurrence of `needle`, on one line."""
    m = re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", text, re.IGNORECASE)
    if m is None:
        return None
    lo = max(0, m.start() - width // 2)
    hi = min(len(text), m.end() + width // 2)
    body = " ".join(text[lo:hi].split())
    return ("..." if lo else "") + body + ("..." if hi < len(text) else "")


def _alias_merges(
    nodes_by_type: dict[str, set[Node]], claims: dict[Node, set[Node]], articles: dict[Node, set[str]]
) -> tuple[list[Merge], set[Node]]:
    """Rule 3: an alias key merges the names that claim it (and the entity named by it, if any).

    The alias is ambiguous, and merges nothing, when two claimants are not :func:`_compatible` ("Baltimore"
    as an alias of the Ravens and of the Orioles), or when SelfGraph's ``distinct_names`` tells a claimant
    from the entity the alias names ("2017 World Series" claiming "World Series").

    A one-word Person name ("Goff") only merges with a fuller one ("Jared Goff") named in the same article:
    across articles a bare surname or first name is too often someone else (those pairs go to the judge).
    """
    merges: list[Merge] = []
    ambiguous: set[Node] = set()
    for alias_node in sorted(claims):
        etype, key = alias_node
        claimants = sorted(claims[alias_node] - {alias_node})
        if not claimants:
            continue
        keys = [c[1] for c in claimants]
        named = alias_node in nodes_by_type[etype]
        if any(not _compatible(x, y) for i, x in enumerate(keys) for y in keys[i + 1 :]) or (
            named and any(distinct_names(key, k) for k in keys)
        ):
            ambiguous.add(alias_node)
            continue
        members = ([alias_node] if alias_node in nodes_by_type[etype] else []) + claimants
        for other in members[1:]:
            a, b = members[0], other
            bare = etype == "Person" and (" " not in a[1] or " " not in b[1])
            if bare and not articles[a] & articles[b]:
                continue
            merges.append(Merge(etype, a[1], b[1], ALIAS, f"shared alias {key!r}"))
    return merges, ambiguous


def _acronym_merges(nodes_by_type: dict[str, set[Node]], acronyms: set[Node]) -> list[Merge]:
    """Rule 2 (initials): an all-caps name that spells the initials of exactly one same-type name."""
    merges = []
    for etype, nodes in sorted(nodes_by_type.items()):
        if etype not in ACRONYM_TYPES:
            continue
        by_initials: dict[str, set[str]] = defaultdict(set)
        for _, key in nodes:
            if len(key.split()) >= 2:
                for skip in (True, False):
                    by_initials[_initials(key, skip_stopwords=skip)].add(key)
        for node in sorted(n for n in acronyms if n[0] == etype):
            hits = by_initials.get(node[1].replace(" ", ""), set()) - {node[1]}
            if len(hits) == 1:
                (full,) = hits
                merges.append(Merge(etype, full, node[1], ABBREVIATION, f"{node[1].upper()} = initials"))
    return merges


def candidate_pairs(
    roots: dict[str, list[Node]],
    keys_of: dict[Node, list[str]],
    articles_of: dict[Node, set[str]],
    band_low: float = 0.85,
) -> list[Pair]:
    """Rule 4 candidates, best first: same type, never told apart by SelfGraph's ``distinct_names``, and

    - one name's content words are a subset of the other's ("Getty" / "Getty Images"), or
    - lexical similarity (SelfGraph's ``name_similarity``) reaches ``band_low`` ("Jaden" / "Jayden").

    Subset pairs come first (they are the likelier merges), then by similarity. A Person pair with a
    one-word side ("Alex" / "Alex Cora") is only a candidate when both are named in the same article.
    ``Other`` (laws, concepts, amounts) is skipped: too noisy to judge cheaply.
    """
    out: list[tuple[bool, Pair]] = []
    for etype, nodes in sorted(roots.items()):
        if etype == OTHER:
            continue
        for i, ra in enumerate(nodes):
            for rb in nodes[i + 1 :]:
                if etype == "Person" and not articles_of[ra] & articles_of[rb]:
                    if any(" " not in k for k in (*keys_of[ra], *keys_of[rb])):
                        continue
                best, subset = 0.0, False
                for ka in keys_of[ra]:
                    for kb in keys_of[rb]:
                        if distinct_names(ka, kb, band_low):
                            continue
                        ta, tb = set(ka.split()) - _STOPWORDS, set(kb.split()) - _STOPWORDS
                        if ta and tb and (ta <= tb or tb <= ta) and len(min(ka, kb, key=len)) >= 3:
                            subset = True
                        best = max(best, name_similarity(ka, kb))
                if subset or best >= band_low:
                    out.append((subset, Pair(etype, ra[1], rb[1], round(best, 4))))
    out.sort(key=lambda sp: (not sp[0], -sp[1].similarity, sp[1].type, sp[1].a, sp[1].b))
    return [p for _, p in out]


async def plan_resolution(
    mentions: Sequence[Mention],
    *,
    texts: dict[str, str] | None = None,
    judge: PairJudge | None = None,
    max_judged: int = MAX_JUDGED,
) -> ResolutionPlan:
    """Build the resolution plan. ``judge=None`` skips rule 4 (no LLM). Deterministic for a given input.

    Keys are global per type: every "Goff" (Person) in every article is one node before any merge, like
    every "Apple" (Org). The same-article checks only decide whether such a one-word Person node may merge
    into a fuller name; they never split it. A plan covers exactly the mentions it was built from, so the
    build only inserts under a plan built from every target article (see tracer.graph.build).
    """
    texts = texts or {}
    surface_counts: dict[Node, Counter[str]] = defaultdict(Counter)
    mention_count: Counter[Node] = Counter()
    articles: dict[Node, set[str]] = defaultdict(set)
    surfaces: dict[Node, list[str]] = defaultdict(list)
    claims: dict[Node, set[Node]] = defaultdict(set)
    acronyms: set[Node] = set()
    for m in sorted(mentions, key=lambda m: (m.article_id, m.type, m.name, m.aliases)):
        node = (m.type, normalize_name(m.name, m.type))
        surface_counts[node][m.name] += 1
        mention_count[node] += 1
        articles[node].add(m.article_id)
        for s in (m.name, *m.aliases):
            if s not in surfaces[node]:
                surfaces[node].append(s)
        if _acronym_surface(m.name):
            acronyms.add(node)
        for alias in m.aliases:
            alias_node = (m.type, normalize_name(alias, m.type))
            if alias_node != node and usable_alias(alias_node[1], node[1]):
                claims[alias_node].add(node)
    surface = {n: _pick_surface(n[1], n[0], c) for n, c in surface_counts.items()}
    nodes_by_type: dict[str, set[Node]] = defaultdict(set)
    for n in surface:
        nodes_by_type[n[0]].add(n)

    def rank(n: Node) -> tuple[bool, int, int, str]:
        """The group survivor: a multi-word name (Jared Goff over Goff), then most mentions, then longest."""
        return (len(n[1].split()) > 1, mention_count[n], len(n[1]), n[1])

    uf = _UnionFind(surface, rank)
    merges: list[Merge] = []
    abbrev = _acronym_merges(nodes_by_type, acronyms)
    shared, ambiguous = _alias_merges(nodes_by_type, claims, articles)
    # An entity *named* by an ambiguous alias ("Baltimore" as an Org) joins no claimant by the alias rule.
    shared = [mg for mg in shared if (mg.type, mg.a) not in ambiguous and (mg.type, mg.b) not in ambiguous]
    for mg in [*abbrev, *shared]:
        a, b = (mg.type, mg.a), (mg.type, mg.b)
        if a in uf.parent and b in uf.parent and uf.union(a, b):
            merges.append(mg)

    stats = JudgeStats()
    keys_of: dict[Node, list[str]] = defaultdict(list)
    for n in sorted(surface):
        keys_of[uf.find(n)].append(n[1])
    roots: dict[str, list[Node]] = defaultdict(list)
    for r in sorted(keys_of):
        roots[r[0]].append(r)
    articles_of = {r: {a for k in ks for a in articles[(r[0], k)]} for r, ks in keys_of.items()}
    pairs = candidate_pairs(roots, keys_of, articles_of)
    stats.candidates = len(pairs)
    if judge is not None and pairs:
        stats.skipped_over_cap = max(0, len(pairs) - max_judged)
        pairs = pairs[:max_judged]
        sides = sorted({(p.type, k) for p in pairs for k in (p.a, p.b)})
        names = {n: _describe(n, keys_of, surface) for n in sides}
        context = {n: _context(n, keys_of, surface, articles, texts) for n in sides}
        verdicts = await judge(pairs, names, context)
        stats.judged = len(pairs)
        stats.unanswered = sum(1 for p in pairs if p not in verdicts)
        stats.same = sum(1 for p in pairs if verdicts.get(p))
        for p in pairs:
            if verdicts.get(p) and uf.union((p.type, p.a), (p.type, p.b)):
                merges.append(Merge(p.type, p.a, p.b, LLM, f"judge said same (similarity {p.similarity})"))
    stats.refused = uf.refused

    return ResolutionPlan(
        surface=surface,
        parent={n: uf.find(n) for n in surface if uf.find(n) != n},
        merges=merges,
        ambiguous_aliases=ambiguous,
        mentions=dict(mention_count),
        articles={n: sorted(a) for n, a in articles.items()},
        names={n: sorted(c) for n, c in surface_counts.items()},
        surfaces=dict(surfaces),
        judge=stats,
    )


def _describe(root: Node, keys_of: dict[Node, list[str]], surface: dict[Node, str]) -> str:
    names = [surface[(root[0], k)] for k in keys_of[root]]
    return " / ".join(dict.fromkeys(names))


def _context(
    root: Node,
    keys_of: dict[Node, list[str]],
    surface: dict[Node, str],
    articles: dict[Node, set[str]],
    texts: dict[str, str],
) -> str:
    for k in keys_of[root]:
        node = (root[0], k)
        for art in sorted(articles[node]):
            if art in texts and (s := snippet(texts[art], surface[node], width=200)):
                return s
    return ""


# --- applying merges to the stored graph --------------------------------------------------------------------


@dataclass
class AppliedMerge:
    survivor: str
    absorbed: str
    merge_id: str | None
    status: str  # merged | already_merged | missing_survivor | error


async def apply_merges(graph: Any, plan: ResolutionPlan) -> list[AppliedMerge]:
    """Merge each absorbed entity into its group's survivor with ``entities.merge`` (reversible EntityMerge).

    Idempotent: an absorbed id that is no longer stored was merged already and is skipped. Must run in the
    single writer process (one SelfGraph write lease per database).
    """
    out: list[AppliedMerge] = []
    for survivor, absorbed in plan.merge_pairs():
        if await graph.entities.get(absorbed) is None:
            out.append(AppliedMerge(survivor, absorbed, None, "already_merged"))
            continue
        if await graph.entities.get(survivor) is None:
            out.append(AppliedMerge(survivor, absorbed, None, "missing_survivor"))
            continue
        try:
            result = await graph.entities.merge(survivor, absorbed)
        except Exception as exc:  # one bad pair (e.g. a certified relation) must not stop the rest
            log.warning("merge %s <- %s failed: %s", survivor, absorbed, exc)
            out.append(AppliedMerge(survivor, absorbed, None, "error"))
            continue
        records = getattr(result, "merges", None) or []
        out.append(AppliedMerge(survivor, absorbed, records[0].id if records else None, "merged"))
    return out


# --- stats, audit, CLI --------------------------------------------------------------------------------------


def judge_call_stats(run_id: str) -> dict[str, Any]:
    path = runs_dir() / run_id / "calls.jsonl"
    lines = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    lines = [x for x in lines if x.get("purpose") == "resolve"]
    fresh = [x for x in lines if not x["cached"]]
    return {
        "calls": len(fresh),
        "cache_hits": len(lines) - len(fresh),
        "cost_usd": round(sum(x["cost_usd"] for x in fresh), 6),
    }


def plan_summary(plan: ResolutionPlan, run_id: str | None = None) -> dict[str, Any]:
    j = plan.judge
    out: dict[str, Any] = {
        **plan.counts(),
        "judge": {
            "candidate_pairs": j.candidates,
            "judged_pairs": j.judged,
            "said_same": j.same,
            "over_cap": j.skipped_over_cap,
            "merges_refused_as_distinct": j.refused,
            "unanswered": j.unanswered,
        },
    }
    if run_id is not None:
        out["judge"]["llm"] = judge_call_stats(run_id)
    return out


def audit_markdown(
    plan: ResolutionPlan, texts: dict[str, str], *, n: int = 50, seed: int = 9, header: str = ""
) -> str:
    """50 random merged entities (seeded) with names, type, mentions and a sample passage, for spot checks."""
    merged = [g for g in plan.groups() if g.merged and g.type != "Article"]
    rng = random.Random(seed)
    sample = sorted(rng.sample(merged, min(n, len(merged))), key=lambda g: (g.type, g.canonical.casefold()))
    lines = [
        "# Entity resolution audit",
        "",
        header,
        "",
        f"{len(sample)} of {len(merged)} merged entities, sampled with seed {seed}. A merged entity is one "
        "whose extracted names fold into one canonical entity. Extracted aliases are listed apart; an "
        "ambiguous alias (claimed by unrelated entities) is dropped before insert and links nothing. "
        "Rules: `normalise` (case, "
        'punctuation, suffix, possessive, "The"), `abbreviation` (known variant table or initials), '
        "`alias` (shared extracted alias), `llm` (batched pair judge).",
        "",
        "Mark each row ok or wrong in the last column.",
        "",
        "| # | Canonical | Type | Merged names | Aliases kept | Aliases dropped (ambiguous) | Rules "
        "| Mentions | Sample passage | ok? |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, g in enumerate(sample, 1):
        passage = ""
        for art in g.articles:
            for s in g.surfaces:
                if art in texts and (found := snippet(texts[art], s)):
                    passage = f"{found} ({art})"
                    break
            if passage:
                break
        names = [s for s in g.names if s != g.canonical]
        aliases = [s for s in g.surfaces if s not in g.names]
        dropped = [a for a in aliases if (g.type, normalize_name(a, g.type)) in plan.ambiguous_aliases]
        kept = [a for a in aliases if a not in dropped and a != g.canonical]
        cells = [
            str(i),
            g.canonical,
            g.type,
            "; ".join(names),
            "; ".join(kept),
            "; ".join(dropped),
            ", ".join(g.rules) or NORMALISE,
            str(g.mentions),
            passage,
            "",
        ]
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    lines.append("")
    return "\n".join(lines)


def load_records(articles: Sequence[Article]) -> list[ExtractRecord]:
    """Cached extractions for these articles (any model / prompt version). Never extracts."""
    out = []
    for art in articles:
        try:
            out.append(ExtractRecord.model_validate_json(cache_path(art.id).read_text()))
        except (FileNotFoundError, ValueError):
            continue
    return out


async def _run(args: argparse.Namespace) -> int:
    corpus = load_articles(Path(args.corpus))
    articles = corpus[args.offset : args.offset + args.limit] if args.limit else corpus[args.offset :]
    records = load_records(articles)
    texts = {a.id: article_text(a) for a in articles}
    run_id = current_run_id()
    judge = None if args.no_llm else LLMJudge(model=args.model, run_id=run_id, batch_size=args.batch_size)
    plan = await plan_resolution(mentions_from(records), texts=texts, judge=judge, max_judged=args.max_judged)
    summary = {"articles": len(articles), "with_extraction": len(records), **plan_summary(plan, run_id)}
    if judge is not None:
        summary["judge"]["verdict_cache_hits"] = judge.cached_pairs
    if args.examples:
        summary["merges"] = [m.__dict__ for m in plan.merges]
    print(json.dumps(summary, indent=2))
    if args.audit:
        header = (
            f"Generated by `uv run python -m tracer.graph.resolve --limit {args.limit} --audit {args.audit}` "
            f"from the cached extractions of the first {len(records)} corpus articles "
            f"(the {args.limit}-article dev graph), not the full corpus."
        )
        Path(args.audit).write_text(audit_markdown(plan, texts, header=header))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Plan entity resolution over cached extractions, write the audit")
    p.add_argument("--limit", type=int, default=0, help="articles (corpus order, 0 = all)")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--corpus", default=str(data_dir() / "multihop_rag" / "corpus.json"))
    p.add_argument("--max-judged", type=int, default=int(os.environ.get("RESOLVE_MAX_JUDGED") or MAX_JUDGED))
    p.add_argument("--batch-size", type=int, default=25, help="pairs per judge call")
    p.add_argument("--model", default=None, help="judge model (default RESOLVE_MODEL, else EXTRACT_MODEL)")
    p.add_argument("--no-llm", action="store_true", help="skip the LLM judge")
    p.add_argument("--audit", default=None, help="write the audit markdown here")
    p.add_argument("--examples", action="store_true", help="print every merge")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    sys.exit(main())
