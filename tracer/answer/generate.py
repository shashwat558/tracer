"""The answer step: one ANSWER_MODEL call through :mod:`tracer.llm`, then validation against the evidence.

    result = answer_question(question, EvidenceBlock(passages=..., paths=...))

Every system calls this with its own evidence block; nothing else differs (see :mod:`tracer.answer.prompt`).

Rules, the same for every system:

- **Null rule.** No evidence: no model call, the answer is :data:`INSUFFICIENT`. A reply that spells the
  null answer differently ("insufficient information", any case or final punctuation) is normalised to
  it, and a null answer carries no path, citations or timeline.
- **Invalid output.** ``complete_json_usage`` asks once more; if the second reply is invalid too, the
  answer is :data:`INSUFFICIENT` with ``error="invalid_output"`` (a benchmark run does not stop on one
  bad reply).
- **Invented references are dropped and logged.** A citation, timeline entry or superseded fact must name
  an ``article_id`` from the evidence shown (an evidence label such as ``E3`` is mapped to its article). A
  path hop must match a shown hop (``from``, ``relation``, ``to``, case-insensitive) and is replaced by
  the shown hop, so its article, source and date are the graph's, not the model's.
- **Path.** If the model returns no valid hop but graph paths were shown, the path is the shown paths'
  hops whose article the answer cites (empty for the baseline, which shows no paths).
- **Superseded.** Hops marked superseded in the final path, or in a shown path whose article is cited,
  plus the model's own items that name a shown article.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from tracer import llm
from tracer.answer.prompt import (
    INSUFFICIENT,
    AnswerOutput,
    Citation,
    EvidenceBlock,
    PathHop,
    ShownHop,
    SupersededFact,
    TimelineEntry,
    build_answer_prompt,
    fit_budget,
)

log = logging.getLogger(__name__)

# (prompt, output type, *, purpose, system, run_id) -> (validated output, LLMResults of every attempt)
JsonUsageLLM = Callable[..., tuple[Any, list[llm.LLMResult]]]

_NULL = re.compile(r"^\s*insufficient\s+information\s*[.!]?\s*$", re.IGNORECASE)


@dataclass
class AnswerResult:
    output: AnswerOutput
    block: EvidenceBlock  # the evidence actually shown (after the budget)
    called: bool = False  # False when the null rule answered without a model call
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0
    cached_calls: int = 0
    dropped: dict[str, int] = field(default_factory=dict)  # invented items removed, per field

    def add_usage(self, results: list[llm.LLMResult]) -> None:
        for r in results:
            self.input_tokens += r.input_tokens
            self.output_tokens += r.output_tokens
            self.cost_usd += r.cost_usd
            self.llm_calls += 1
            self.cached_calls += int(r.cached)


def is_null(answer: str) -> bool:
    return bool(_NULL.match(answer))


def null_output() -> AnswerOutput:
    return AnswerOutput(answer=INSUFFICIENT)


def answer_question(
    question: str,
    block: EvidenceBlock,
    *,
    llm_fn: JsonUsageLLM = llm.complete_json_usage,
    run_id: str | None = None,
) -> AnswerResult:
    """Answer `question` from `block` with one ANSWER_MODEL call (none if the block is empty)."""
    block = fit_budget(block)
    if block.empty:
        return AnswerResult(null_output(), block)
    system, user = build_answer_prompt(question, block)
    result = AnswerResult(null_output(), block, called=True)
    try:
        raw, results = llm_fn(user, AnswerOutput, purpose="answer", system=system, run_id=run_id)
    except llm.StructuredOutputError as exc:
        result.add_usage(exc.results)
        result.error = "invalid_output"
        log.warning("answer model gave no valid AnswerOutput; answering %r: %s", INSUFFICIENT, exc)
        return result
    result.add_usage(results)
    output = raw if isinstance(raw, AnswerOutput) else AnswerOutput.model_validate(raw)
    result.output, result.dropped = clean_output(output, block)
    if any(result.dropped.values()):
        log.warning("answer: dropped invented references %s", result.dropped)
    return result


def _key(text: str | None) -> str:
    return " ".join((text or "").lower().split())


def _hop_key(h: PathHop) -> tuple[str, str, str]:
    return (_key(h.from_), _key(h.relation), _key(h.to))


def clean_output(output: AnswerOutput, block: EvidenceBlock) -> tuple[AnswerOutput, dict[str, int]]:
    """Validate `output` against the evidence shown; return it cleaned and the dropped counts per field."""
    dropped = {"citations": 0, "path": 0, "timeline": 0, "superseded": 0}
    if is_null(output.answer) or not output.answer.strip():
        return null_output(), dropped
    by_label = {p.id.lower(): p.article_id for p in block.passages}
    known = block.article_ids

    def article(value: str | None) -> str | None:
        """The shown article `value` names (an article id or an evidence label), else None."""
        if value is None:
            return None
        value = value.strip().strip("[]")
        return value if value in known else by_label.get(value.lower())

    citations: list[Citation] = []
    seen: set[tuple[str, str]] = set()
    for c in output.citations:
        aid = article(c.article_id)
        if aid is None:
            dropped["citations"] += 1
            continue
        passage = c.passage.strip() or next(p.text for p in block.passages if p.article_id == aid)
        if (aid, passage) not in seen:
            seen.add((aid, passage))
            citations.append(Citation(article_id=aid, passage=passage))
    cited = {c.article_id for c in citations}

    shown: dict[tuple[str, str, str], ShownHop] = {}
    for hops in block.paths:
        for h in hops:
            shown.setdefault(_hop_key(h), h)
    path: list[ShownHop] = []
    for given in output.path:
        match = shown.get(_hop_key(given))
        if match is None:
            dropped["path"] += 1
        elif match not in path:
            path.append(match)
    if not path and block.paths:
        for hops in block.paths:
            for h in hops:
                if h.article_id in cited and h not in path:
                    path.append(h)

    timeline = []
    for t in output.timeline:
        aid = article(t.article_id)
        if aid is None:
            dropped["timeline"] += 1
            continue
        timeline.append(TimelineEntry(date=t.date, event=t.event, article_id=aid))
    timeline.sort(key=lambda t: t.date)

    superseded: list[SupersededFact] = []
    claims: set[str] = set()
    hop_pool = path + [h for hops in block.paths for h in hops if h.article_id in cited]
    for h in hop_pool:
        if not h.superseded:
            continue
        claim = f"{h.from_} {h.relation} {h.to}"
        if _key(claim) not in claims:
            claims.add(_key(claim))
            superseded.append(SupersededFact(claim=claim, article_id=h.article_id))
    for s in output.superseded:
        aid = article(s.article_id)
        if aid is None:
            dropped["superseded"] += 1
            continue
        if _key(s.claim) not in claims:
            claims.add(_key(s.claim))
            superseded.append(SupersededFact(claim=s.claim, article_id=aid, superseded_by=s.superseded_by))

    out = AnswerOutput(
        answer=output.answer.strip(),
        path=[PathHop.model_validate(h.model_dump(exclude={"superseded"})) for h in path],
        citations=citations,
        timeline=timeline,
        superseded=superseded,
    )
    return out, dropped
