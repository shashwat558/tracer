"""Question planner with the model mocked out: no network in any test."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from tracer import llm
from tracer.retrieve import planner
from tracer.retrieve.planner import Plan

MODEL = "gemini/gemini-3.5-flash-lite"
QUESTION = "Did Nvidia's CEO comment on export rules after the October announcement?"

GOOD = {
    "entities": [
        {"name": "Nvidia", "type": "Org", "aliases": ["NVDA"]},
        {"name": "Nvidia's CEO", "type": "person", "aliases": []},
        {"name": "export rules", "type": "Regulation"},
    ],
    "sources": [],
    "time_constraints": [
        {"phrase": "after the October announcement", "relation": "after", "anchor": "October announcement"}
    ],
    "question_type": "Temporal",
    "sub_questions": ["What was announced in October?", "What did Nvidia's CEO say about export rules?"],
}


def _response(text: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


class FakeLiteLLM:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.replies: list[str] = []

    def completion(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return _response(self.replies.pop(0))


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeLiteLLM]:
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(f"models:\n  {MODEL}: {{input: 0.0, output: 0.0, list_price: null}}\n")
    monkeypatch.setenv("TRACER_PRICING_PATH", str(pricing))
    monkeypatch.setenv("TRACER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TRACER_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("TRACER_RUN_ID", "t1")
    monkeypatch.setenv("PLAN_MODEL", MODEL)
    monkeypatch.delenv("LLM_MAX_RPM", raising=False)
    f = FakeLiteLLM()
    monkeypatch.setattr(llm.litellm, "completion", f.completion)
    monkeypatch.setattr(llm.litellm, "token_counter", lambda **_: 100)
    llm.reset_spend()
    yield f
    llm.reset_spend()


def test_valid_reply_becomes_a_normalised_plan(fake: FakeLiteLLM) -> None:
    fake.replies = [json.dumps(GOOD)]
    p = planner.plan(QUESTION)
    assert len(fake.calls) == 1
    sent = fake.calls[0]
    assert sent["model"] == MODEL
    assert sent["response_format"] == {"type": "json_object"}
    assert planner.PROMPT_VERSION in sent["messages"][0]["content"]
    assert QUESTION in sent["messages"][1]["content"]
    assert [(e.name, e.type) for e in p.entities] == [
        ("Nvidia", "Org"),
        ("Nvidia's CEO", "Person"),  # case normalised
        ("export rules", "Other"),  # unknown type -> catch-all
    ]
    assert p.entities[0].aliases == ["NVDA"]
    assert p.question_type == "temporal"
    tc = p.time_constraints[0]
    assert (tc.relation, tc.anchor, tc.start) == ("after", "October announcement", None)
    assert len(p.sub_questions) == 2


def test_schema_rejects_missing_required_fields() -> None:
    with pytest.raises(ValidationError):
        Plan.model_validate({"sources": []})  # no entities, no question_type
    with pytest.raises(ValidationError):
        Plan.model_validate({"entities": [{"name": ""}], "question_type": "other"})
    ok = Plan.model_validate({"entities": [{"name": "Meta", "aliases": ["Facebook"]}], "question_type": "x"})
    assert ok.entities[0].type == "Other" and ok.question_type == "other"


def test_partial_json_is_retried_once(fake: FakeLiteLLM) -> None:
    fake.replies = ['{"entities": [{"name": "Nvid', json.dumps(GOOD)]
    p = planner.plan(QUESTION)
    assert len(fake.calls) == 2
    assert p.entities[0].name == "Nvidia"


def test_two_bad_replies_give_the_default_plan(fake: FakeLiteLLM, tmp_path: Path) -> None:
    fake.replies = ["not json", '{"sources": ["Reuters"]}']
    p = planner.plan(QUESTION)
    assert len(fake.calls) == 2
    assert p == planner.default_plan(QUESTION)
    assert p.entities == [] and p.question_type == "other"
    assert not list((tmp_path / "data" / "llm_cache").rglob("*.json"))  # bad replies not cached


def test_good_plan_is_cached(fake: FakeLiteLLM) -> None:
    fake.replies = [json.dumps(GOOD)]
    first = planner.plan(QUESTION)
    second = planner.plan(QUESTION)
    assert first == second and len(fake.calls) == 1


def test_injected_llm_and_empty_question() -> None:
    seen: list[dict[str, Any]] = []

    def fake_llm(prompt: str, output: type[Plan], **kwargs: Any) -> Plan:
        seen.append({"prompt": prompt, **kwargs})
        return output.model_validate(GOOD)

    p = planner.plan("  " + QUESTION + " ", llm=fake_llm)
    assert seen[0]["purpose"] == "plan" and seen[0]["prompt"].endswith(QUESTION)
    assert p.entities[0].name == "Nvidia"
    assert planner.plan("   ", llm=fake_llm) == planner.default_plan("")
    assert len(seen) == 1


def test_other_errors_propagate() -> None:
    def broken(*_: Any, **__: Any) -> Plan:
        raise llm.SpendCapExceeded("cap")

    with pytest.raises(llm.SpendCapExceeded):
        planner.plan(QUESTION, llm=broken)


def test_wrapped_strings_are_unwrapped_and_sources_leave_entities() -> None:
    p = Plan.model_validate(
        {
            "entities": [
                {"name": "Reuters", "type": "Org"},
                {"name": "Meta", "aliases": [{"name": "Facebook"}]},
            ],
            "sources": ["Reuters"],
            "question_type": "comparison",
            "sub_questions": [{"question": "Why did Meta cut costs?"}],
        }
    )
    assert [e.name for e in p.entities] == ["Meta"]
    assert p.entities[0].aliases == ["Facebook"]
    assert p.sub_questions == ["Why did Meta cut costs?"]
