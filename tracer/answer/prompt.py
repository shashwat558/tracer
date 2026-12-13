"""Shared answer prompt skeleton and output schema.

Every answering system (the graph pipeline and the vector RAG baseline) builds its prompt here and parses
the reply into :class:`AnswerOutput`, so they differ only in the evidence they retrieve. This is the
minimal skeleton: system rules + an evidence block + the question. E7 extends it (graph paths, timeline
and superseded facts); keep it free of benchmark-specific phrasing.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from pydantic import BaseModel, Field

INSUFFICIENT = "Insufficient information."

ANSWER_SYSTEM = f"""You are a news analyst. Answer the question using only the evidence below.

Rules:
- Use only facts stated in the evidence. Do not use outside knowledge.
- Cite the evidence ids (for example E1) that support the answer in `citations`.
- Put the shortest complete answer in `answer`: a name, a number, a date, "Yes" or "No", or one short
  sentence.
- When sources disagree or a later report updates an earlier one, prefer the latest dated evidence and
  list the replaced claim in `superseded`.
- If the evidence does not answer the question, set `answer` to "{INSUFFICIENT}" and leave `citations`
  empty."""


class EvidenceItem(BaseModel):
    """One piece of evidence shown to the model. `id` is what the model cites (E1, E2, ...)."""

    id: str
    text: str
    ref: str | None = None  # the system's own handle for it, e.g. a chunk id or graph edge id
    title: str | None = None
    source: str | None = None
    published_at: datetime | None = None


class TimelineEntry(BaseModel):
    date: str
    event: str
    citations: list[str] = Field(default_factory=list)


class SupersededClaim(BaseModel):
    claim: str
    superseded_by: str
    citations: list[str] = Field(default_factory=list)


class AnswerOutput(BaseModel):
    """The answer format shared by all systems. E7 may add fields; never rename these."""

    answer: str
    path: list[str] = Field(default_factory=list)  # graph hops used; empty for the vector baseline
    citations: list[str] = Field(default_factory=list)
    timeline: list[TimelineEntry] = Field(default_factory=list)
    superseded: list[SupersededClaim] = Field(default_factory=list)


def format_evidence(items: Sequence[EvidenceItem]) -> str:
    """Render evidence as ``[E1] title | source | date`` header lines, each followed by its text."""
    blocks = []
    for item in items:
        meta = [item.title, item.source, item.published_at.date().isoformat() if item.published_at else None]
        header = " | ".join(m for m in meta if m)
        blocks.append(f"[{item.id}] {header}\n{item.text.strip()}" if header else f"[{item.id}]\n{item.text}")
    return "\n\n".join(blocks) if blocks else "(no evidence)"


def build_answer_prompt(question: str, evidence: Sequence[EvidenceItem]) -> tuple[str, str]:
    """Return ``(system, user)`` for an answer call through :mod:`tracer.llm`."""
    user = f"Evidence:\n\n{format_evidence(evidence)}\n\nQuestion: {question.strip()}"
    return ANSWER_SYSTEM, user
