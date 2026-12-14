"""The one answer prompt skeleton and output schema, shared by every answering system.

The graph modes and the vector RAG baseline build their prompt here and parse the reply into
:class:`AnswerOutput`, so they share the system prompt, the instructions, the output schema, the evidence
budget and the null rule. Only the evidence block differs: the graph modes fill
:attr:`EvidenceBlock.paths` and graph passages, the baseline fills only retrieved chunks (empty paths).

The null answer is :data:`INSUFFICIENT`, MultiHop-RAG's insufficient-information answer (see
``benchmark/README.md`` for the source). The prompt asks for it with a generic "say you don't know" rule.
Keep this file free of benchmark-specific phrasing.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from tracer.ingest.chunk import estimate_tokens

# Bump whenever ANSWER_SYSTEM, the rendering or the schema changes: it is part of the prompt, so the LLM
# cache key changes with it and stale answers are never replayed.
PROMPT_VERSION = "answer-v2"
INSUFFICIENT = "Insufficient information."

# The evidence budget, the same for every system: at most this many passages and graph paths, and at most
# this many estimated tokens (tracer.ingest.chunk.estimate_tokens) for the whole evidence block.
MAX_PASSAGES = 8
MAX_PATHS = 8
EVIDENCE_TOKEN_CAP = 3000

ANSWER_SYSTEM = f"""You are a news analyst. Answer the user's question using only the evidence given.
(prompt version: {PROMPT_VERSION})

Rules:
- Use only facts stated in the evidence. Do not use outside knowledge.
- `answer`: the shortest phrase that answers the question: a name, yes/no, or a short phrase, followed
  by nothing else.
- If the evidence does not answer the question, say you don't know: set `answer` to exactly
  "{INSUFFICIENT}" and leave the other fields empty.
- `citations`: one item per passage that supports the answer, with its `article_id` exactly as shown and
  the sentence you relied on as `passage`.
- `path`: if graph paths are given, the hops you used, copied from them (`from`, `relation`, `to`,
  `article_id`, `source`, `date`); otherwise an empty list.
- `timeline`: when the answer depends on when things happened, the relevant dated events in date order
  (`date`, `event`, `article_id`); otherwise an empty list.
- `superseded`: facts the evidence shows were later replaced or contradicted by a newer report (a hop
  marked superseded, or an older passage a later one corrects), with the article that stated the old
  fact and what replaced it. Prefer the latest dated evidence in `answer`."""


class PathHop(BaseModel):
    """One graph hop as it appears in an answer's `path` (the JSON key is ``from``)."""

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)

    from_: str = Field(alias="from")
    relation: str
    to: str
    article_id: str | None = None
    source: str | None = None
    date: str | None = None


class Citation(BaseModel):
    article_id: str
    passage: str = ""


class TimelineEntry(BaseModel):
    date: str
    event: str
    article_id: str | None = None


class SupersededFact(BaseModel):
    claim: str = Field(description="The older fact that was replaced.")
    article_id: str | None = Field(default=None, description="The article that stated the older fact.")
    superseded_by: str | None = Field(default=None, description="What replaced it, if stated.")


class AnswerOutput(BaseModel):
    """The answer format shared by all systems (what the model returns, after validation)."""

    answer: str
    path: list[PathHop] = Field(default_factory=list)  # graph hops used; empty for the vector baseline
    citations: list[Citation] = Field(default_factory=list)
    timeline: list[TimelineEntry] = Field(default_factory=list)
    superseded: list[SupersededFact] = Field(default_factory=list)


# --- evidence ---------------------------------------------------------------------------------------------


class EvidenceItem(BaseModel):
    """One passage shown to the model. ``id`` (E1, E2, ...) labels it; the model cites ``article_id``."""

    id: str
    article_id: str
    text: str
    ref: str | None = None  # the system's own handle for it: a chunk id or a graph relation id
    title: str | None = None
    source: str | None = None
    date: str | None = None  # YYYY-MM-DD


class ShownHop(PathHop):
    """A hop of a graph path shown to the model, with its superseded mark."""

    superseded: bool = False


class EvidenceBlock(BaseModel):
    """What one system retrieved for a question: passages, and graph paths (empty for the baseline)."""

    passages: list[EvidenceItem] = Field(default_factory=list)
    paths: list[list[ShownHop]] = Field(default_factory=list)

    @property
    def article_ids(self) -> set[str]:
        return {p.article_id for p in self.passages}

    @property
    def empty(self) -> bool:
        return not self.passages


def render_passage(item: EvidenceItem) -> str:
    meta = [f"article_id: {item.article_id}", item.title, item.source, item.date]
    return f"[{item.id}] " + " | ".join(m for m in meta if m) + f"\n{item.text.strip()}"


def render_path(n: int, hops: list[ShownHop]) -> str:
    parts = []
    for h in hops:
        where = ", ".join(x for x in (h.article_id, h.source, h.date) if x)
        mark = " [superseded]" if h.superseded else ""
        parts.append(f"{h.from_} -[{h.relation}]-> {h.to} ({where}){mark}")
    return f"P{n}: " + " ; ".join(parts)


def fit_budget(block: EvidenceBlock) -> EvidenceBlock:
    """Cut the block to the shared budget: passages first (in rank order), then paths, until
    :data:`MAX_PASSAGES` / :data:`MAX_PATHS` or :data:`EVIDENCE_TOKEN_CAP` is reached. Passages are
    renumbered E1..En. A single passage longer than the whole cap is kept, cut to it."""
    used = 0
    passages: list[EvidenceItem] = []
    for item in block.passages[:MAX_PASSAGES]:
        item = item.model_copy(update={"id": f"E{len(passages) + 1}"})
        cost = estimate_tokens(render_passage(item))
        if used + cost > EVIDENCE_TOKEN_CAP:
            if passages:
                break
            item = item.model_copy(update={"text": item.text[: EVIDENCE_TOKEN_CAP * 4]})
            cost = EVIDENCE_TOKEN_CAP
        passages.append(item)
        used += cost
    paths: list[list[ShownHop]] = []
    for hops in block.paths[:MAX_PATHS]:
        cost = estimate_tokens(render_path(len(paths) + 1, hops))
        if used + cost > EVIDENCE_TOKEN_CAP:
            break
        paths.append(hops)
        used += cost
    return EvidenceBlock(passages=passages, paths=paths)


def render_evidence(block: EvidenceBlock) -> str:
    paths = "\n".join(render_path(n, hops) for n, hops in enumerate(block.paths, start=1)) or "(none)"
    passages = "\n\n".join(render_passage(p) for p in block.passages) or "(no evidence)"
    return f"Graph paths:\n{paths}\n\nPassages:\n\n{passages}"


def build_answer_prompt(question: str, block: EvidenceBlock) -> tuple[str, str]:
    """Return ``(system, user)`` for the answer call. Apply :func:`fit_budget` first."""
    user = f"Evidence:\n\n{render_evidence(block)}\n\nQuestion: {question.strip()}"
    return ANSWER_SYSTEM, user
