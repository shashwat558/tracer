"""Question planner: one PLAN_MODEL call turns a news question into a structured `Plan`.

The plan lists the entities named in the question (with a graph type guess and aliases), the news
sources it names, its time constraints, a question-type guess and optional sub-questions. Seeding (E6)
and routing (E7) read it. `plan()` is **sync**; wrap it in `asyncio.to_thread` from async code.

If the model's reply does not validate, `tracer.llm.complete_json` asks once more; if that fails too,
`plan()` returns `default_plan(question)`, which has no entities and so sends retrieval down the
fallback path.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel, Field, field_validator, model_validator

from tracer import llm as tracer_llm

log = logging.getLogger(__name__)

# Bump whenever SYSTEM_PROMPT or the Plan schema changes: it is part of the prompt, so the LLM cache
# key changes with it and stale plans are never replayed.
PROMPT_VERSION = "plan-v3"

EntityType = Literal["Person", "Org", "Product", "Event", "Location", "Other"]
QuestionType = Literal["inference", "comparison", "temporal", "null", "other"]
Relation = Literal["on", "before", "after", "between", "during"]
ENTITY_TYPES: tuple[str, ...] = ("Person", "Org", "Product", "Event", "Location", "Other")
QUESTION_TYPES: tuple[str, ...] = ("inference", "comparison", "temporal", "null", "other")
RELATIONS: tuple[str, ...] = ("on", "before", "after", "between", "during")

# Common spellings a model may use for a type; anything else unknown becomes the catch-all.
_TYPE_SYNONYMS = {
    "organization": "Org",
    "organisation": "Org",
    "company": "Org",
    "publisher": "Org",
    "people": "Person",
    "place": "Location",
    "country": "Location",
    "city": "Location",
}

M = TypeVar("M", bound=BaseModel)


def _pick(
    value: Any, allowed: tuple[str, ...], fallback: str | None, synonyms: dict[str, str] | None = None
) -> Any:
    """Case-insensitive match onto a closed vocabulary; unknown strings become `fallback`."""
    if not isinstance(value, str):
        return value
    key = value.strip().lower()
    for name in allowed:
        if name.lower() == key:
            return name
    return (synonyms or {}).get(key, fallback)


def _strings(value: Any) -> Any:
    """Unwrap list items a model sends as one-field objects ({"question": "..."}) into plain strings."""
    if not isinstance(value, list):
        return value
    out: list[Any] = []
    for item in value:
        if isinstance(item, dict):
            texts = [v for v in item.values() if isinstance(v, str) and v.strip()]
            item = texts[0] if len(texts) == 1 else item
        out.append(item)
    return out


class Entity(BaseModel):
    name: str = Field(min_length=1, description="The entity as written in the question.")
    type: EntityType = Field(default="Other", description="Best guess of the entity type.")
    aliases: list[str] = Field(
        default_factory=list,
        description="Other names the same entity commonly goes by (former names, short forms, tickers).",
    )

    @field_validator("type", mode="before")
    @classmethod
    def _type(cls, v: Any) -> Any:
        return _pick(v, ENTITY_TYPES, "Other", _TYPE_SYNONYMS)

    @field_validator("aliases", mode="before")
    @classmethod
    def _aliases(cls, v: Any) -> Any:
        return _strings(v)


class TimeConstraint(BaseModel):
    phrase: str = Field(description="The time expression exactly as written in the question.")
    relation: Relation | None = Field(
        default=None, description="How the asked-about event relates to the time: on/before/after/..."
    )
    start: str | None = Field(default=None, description="ISO date (YYYY, YYYY-MM or YYYY-MM-DD) if stated.")
    end: str | None = Field(default=None, description="ISO end date for ranges, if stated.")
    anchor: str | None = Field(
        default=None, description="The event or report the time is relative to, if not a date."
    )
    order: Literal["earlier", "later", "first", "latest"] | None = Field(
        default=None, description="Relative ordering the question asks about, if any."
    )

    @field_validator("relation", mode="before")
    @classmethod
    def _relation(cls, v: Any) -> Any:
        return _pick(v, RELATIONS, None) if v else None

    @field_validator("order", mode="before")
    @classmethod
    def _order(cls, v: Any) -> Any:
        return _pick(v, ("earlier", "later", "first", "latest"), None) if v else None


class Plan(BaseModel):
    entities: list[Entity] = Field(description="Entities the question mentions.")
    sources: list[str] = Field(
        default_factory=list, description="News outlets or publishers the question names."
    )
    time_constraints: list[TimeConstraint] = Field(default_factory=list)
    question_type: QuestionType = Field(description="Best guess of the question's type.")
    sub_questions: list[str] = Field(
        default_factory=list, description="Simpler questions whose answers combine into the answer."
    )

    @field_validator("question_type", mode="before")
    @classmethod
    def _qtype(cls, v: Any) -> Any:
        return _pick(v, QUESTION_TYPES, "other")

    @field_validator("sources", "sub_questions", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> Any:
        return _strings(v)

    @model_validator(mode="after")
    def _sources_are_not_entities(self) -> Plan:
        named = {s.strip().lower() for s in self.sources}
        self.entities = [e for e in self.entities if e.name.strip().lower() not in named]
        return self


def default_plan(question: str) -> Plan:
    """The safe plan when the model gives no usable reply: no entities, so retrieval falls back."""
    del question  # same default for every question; kept for a stable call shape
    return Plan(entities=[], question_type="other")


SYSTEM_PROMPT = f"""\
You analyse a user's question about news before a search system looks for articles that answer it.
Do not answer the question. Describe what it asks about. (prompt version: {PROMPT_VERSION})

Return:
- entities: every person, organisation, product, event or place the question names or clearly
  refers to. Use the name as written. Pick a type from Person, Org, Product, Event, Location, Other.
  If someone is named only by role, list the organisation and also the full role phrase with its
  owner as written (for example "the bank's chairman", not "chairman"), typed as Person.
  Add aliases only when you are confident they name the same entity (former names, short forms,
  stock tickers, a parent brand commonly used for it). Do not invent aliases.
- sources: every news outlet, wire service, newspaper, broadcaster, publisher or news website the
  question names. These go in sources only, never in entities. Do not guess sources that are not
  named.
- time_constraints: one item per time expression. Keep the exact phrase. Give start/end as ISO
  dates (YYYY, YYYY-MM or YYYY-MM-DD) only when the date is stated; never guess a year that is not
  given. Set relation (on, before, after, between, during) for how the asked-about event relates to
  that time. If the time is relative to another event ("after the merger"), put that event in anchor.
  Set order (earlier, later, first, latest) when the question asks which came first or last.
- question_type, one of:
  inference: needs facts from one or more reports combined to identify or explain something;
  comparison: compares two or more things, sources or reports (same/different, more/less, agree);
  temporal: asks about order, timing or change over time;
  null: rests on a false, fictional or impossible premise, or asks something no news report could
  contain;
  other: anything else.
- sub_questions: if answering needs several separate lookups, list them as short standalone
  questions; otherwise an empty list.

Use empty lists when nothing applies."""


class JsonLLM(Protocol):
    """The shape of `tracer.llm.complete_json`; tests pass a fake."""

    def __call__(
        self, prompt: str, output: type[M], *, purpose: str, system: str | None = ..., **params: Any
    ) -> M: ...


def plan(question: str, *, llm: JsonLLM | Callable[..., Any] = tracer_llm.complete_json) -> Plan:
    """Plan one question with a single PLAN_MODEL call (sync).

    `llm` defaults to `tracer.llm.complete_json`, which retries an invalid reply once. If it still
    fails, the result is `default_plan(question)`. Other errors (quota, spend cap) propagate.
    """
    question = question.strip()
    if not question:
        return default_plan(question)
    try:
        result = llm(f"Question: {question}", Plan, purpose="plan", system=SYSTEM_PROMPT)
    except tracer_llm.StructuredOutputError as exc:
        log.warning("planner fell back to the default plan: %s (%s)", exc, exc.__cause__)
        return default_plan(question)
    return result if isinstance(result, Plan) else Plan.model_validate(result)
