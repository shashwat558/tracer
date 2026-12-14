"""The shared answer module (E7): schema, prompt skeleton, budget, null rule, invented-reference checks.

No network: the model is a fake `llm_fn` (or `tracer.llm.complete` patched) in every test.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tracer import llm
from tracer.answer.generate import answer_question, clean_output, is_null
from tracer.answer.prompt import (
    ANSWER_SYSTEM,
    EVIDENCE_TOKEN_CAP,
    INSUFFICIENT,
    MAX_PASSAGES,
    AnswerOutput,
    EvidenceBlock,
    EvidenceItem,
    PathHop,
    ShownHop,
    build_answer_prompt,
    fit_budget,
)


def _result(inp: int = 100, out: int = 20, cached: bool = False) -> llm.LLMResult:
    return llm.LLMResult("{}", "fake/model", inp, out, 0.0, None, 0.01, cached, "key")


class FakeLLM:
    """Returns `reply` (validated as the requested type) and records every call."""

    def __init__(self, reply: dict[str, Any] | Exception) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def __call__(self, prompt: str, output: type[Any], **kw: Any) -> tuple[Any, list[llm.LLMResult]]:
        self.calls.append({"prompt": prompt, "output": output, **kw})
        if isinstance(self.reply, Exception):
            raise self.reply
        return output.model_validate(self.reply), [_result()]


def _passage(n: int, aid: str, text: str = "Acme named John Roe chief executive.", **kw: Any) -> EvidenceItem:
    return EvidenceItem(id=f"E{n}", article_id=aid, text=text, **kw)


def _hop(frm: str, rel: str, to: str, aid: str, superseded: bool = False) -> ShownHop:
    return ShownHop.model_validate(
        {"from": frm, "relation": rel, "to": to, "article_id": aid, "source": "Herald", "date": "2024-03-10",
         "superseded": superseded}
    )  # fmt: skip


GRAPH = EvidenceBlock(
    passages=[
        _passage(1, "a2", "John Roe replaced Jane Doe as Acme's chief executive.", source="Gazette"),
        _passage(2, "a1", "Jane Doe was named chief executive of Acme.", source="Herald"),
    ],
    paths=[
        [_hop("John Roe", "CEO_OF", "Acme", "a2")],
        [_hop("Jane Doe", "CEO_OF", "Acme", "a1", superseded=True)],
    ],
)
VECTOR = EvidenceBlock(passages=GRAPH.passages, paths=[])


# --- schema -------------------------------------------------------------------------------------------------


def test_answer_output_validates_the_structured_shape() -> None:
    raw = {
        "answer": "John Roe",
        "path": [
            {
                "from": "John Roe",
                "relation": "CEO_OF",
                "to": "Acme",
                "article_id": "a2",
                "source": "Gazette",
                "date": "2024-03-10",
            }
        ],  # fmt: skip
        "citations": [{"article_id": "a2", "passage": "John Roe replaced Jane Doe"}],
        "timeline": [{"date": "2024-03-10", "event": "Roe named CEO", "article_id": "a2"}],
        "superseded": [{"claim": "Jane Doe CEO_OF Acme", "article_id": "a1", "superseded_by": "John Roe"}],
    }
    out = AnswerOutput.model_validate(raw)
    assert out.path[0].from_ == "John Roe"
    assert out.model_dump()["path"][0]["from"] == "John Roe"  # serialises with the "from" key
    assert json.loads(out.model_dump_json()) == raw
    schema = json.dumps(AnswerOutput.model_json_schema())
    assert '"from"' in schema and '"from_"' not in schema  # the model is asked for "from"
    assert AnswerOutput.model_validate({"answer": "Yes"}).model_dump() == {
        "answer": "Yes", "path": [], "citations": [], "timeline": [], "superseded": [],
    }  # fmt: skip


@pytest.mark.parametrize(
    "bad",
    [
        {"citations": []},  # no answer
        {"answer": "x", "citations": ["E1"]},  # citations are objects now
        {"answer": "x", "citations": [{"passage": "p"}]},  # no article_id
        {"answer": "x", "path": [{"relation": "R", "to": "B"}]},  # no from
        {"answer": "x", "timeline": [{"event": "e"}]},  # no date
    ],
)
def test_answer_output_rejects_invalid(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        AnswerOutput.model_validate(bad)


# --- prompt skeleton ----------------------------------------------------------------------------------------


def test_one_skeleton_for_both_systems_only_evidence_differs() -> None:
    sys_g, user_g = build_answer_prompt(" Who runs Acme? ", GRAPH)
    sys_v, user_v = build_answer_prompt(" Who runs Acme? ", VECTOR)
    assert sys_g == sys_v == ANSWER_SYSTEM
    assert INSUFFICIENT in ANSWER_SYSTEM and "don't know" in ANSWER_SYSTEM
    assert "P1: John Roe -[CEO_OF]-> Acme (a2, Herald, 2024-03-10)" in user_g
    assert "P2: Jane Doe -[CEO_OF]-> Acme (a1, Herald, 2024-03-10) [superseded]" in user_g
    assert "Graph paths:\n(none)" in user_v
    assert "[E1] article_id: a2 | Gazette\nJohn Roe replaced" in user_g
    head = lambda u: u.split("Graph paths:")[0]  # noqa: E731
    tail = lambda u: u.split("Passages:")[1]  # noqa: E731
    assert head(user_g) == head(user_v) and tail(user_g) == tail(user_v)
    assert user_g.endswith("Question: Who runs Acme?")
    assert "(no evidence)" in build_answer_prompt("q", EvidenceBlock())[1]


def test_budget_is_the_same_cap_for_every_system() -> None:
    many = EvidenceBlock(passages=[_passage(n, f"a{n}") for n in range(1, 13)])
    fitted = fit_budget(many)
    assert len(fitted.passages) == MAX_PASSAGES
    assert [p.id for p in fitted.passages] == [f"E{n}" for n in range(1, 9)]
    long = EvidenceBlock(passages=[_passage(n, f"a{n}", "word " * 900) for n in range(1, 6)])
    fitted = fit_budget(long)
    assert 1 <= len(fitted.passages) < 5  # ~1,125 tokens each: the token cap stops it first
    huge = fit_budget(EvidenceBlock(passages=[_passage(1, "a1", "x" * (EVIDENCE_TOKEN_CAP * 10))]))
    assert len(huge.passages) == 1 and len(huge.passages[0].text) == EVIDENCE_TOKEN_CAP * 4
    # graph paths count against the same cap, after the passages
    full = fit_budget(EvidenceBlock(passages=long.passages, paths=GRAPH.paths * 20))
    assert len(full.paths) <= 8


# --- answering ----------------------------------------------------------------------------------------------


def test_empty_evidence_answers_null_without_a_model_call() -> None:
    fake = FakeLLM({"answer": "should not be called"})
    res = answer_question("Who won?", EvidenceBlock(), llm_fn=fake)
    assert res.output.answer == INSUFFICIENT and not res.called and fake.calls == []
    assert res.llm_calls == 0


def test_answer_question_makes_one_answer_call_with_the_shared_skeleton() -> None:
    fake = FakeLLM(
        {"answer": "John Roe", "citations": [{"article_id": "a2", "passage": "John Roe replaced"}]}
    )
    res = answer_question("Who runs Acme?", GRAPH, llm_fn=fake, run_id="r1")
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["purpose"] == "answer" and call["system"] == ANSWER_SYSTEM and call["output"] is AnswerOutput
    assert call["run_id"] == "r1"
    assert res.output.answer == "John Roe" and res.called
    assert (res.input_tokens, res.output_tokens, res.llm_calls) == (100, 20, 1)


@pytest.mark.parametrize(
    "spelled", ["Insufficient information.", "insufficient Information", " INSUFFICIENT INFORMATION! "]
)
def test_null_reply_is_normalised_and_carries_nothing(spelled: str) -> None:
    fake = FakeLLM({"answer": spelled, "citations": [{"article_id": "a2", "passage": "x"}],
                    "path": [{"from": "John Roe", "relation": "CEO_OF", "to": "Acme"}]})  # fmt: skip
    res = answer_question("Who runs Initech?", GRAPH, llm_fn=fake)
    assert res.output == AnswerOutput(answer=INSUFFICIENT)
    assert is_null(spelled)
    assert not is_null("Insufficient information about the merger was released")


def test_invalid_model_output_gives_null_with_error_and_counts_tokens() -> None:
    err = llm.StructuredOutputError("bad", [_result(), _result(cached=True)])
    res = answer_question("Who runs Acme?", GRAPH, llm_fn=FakeLLM(err))
    assert res.output.answer == INSUFFICIENT and res.error == "invalid_output"
    assert (res.llm_calls, res.cached_calls, res.input_tokens) == (2, 1, 200)


def test_complete_json_usage_retries_once_then_raises_with_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TRACER_DATA_DIR", str(tmp_path))
    replies = iter(["not json", '{"answer": 3}'])
    sent: list[str] = []

    def fake_complete(prompt: str, **kw: Any) -> llm.LLMResult:
        sent.append(kw["system"])
        return llm.LLMResult(next(replies), "fake/model", 10, 5, 0.0, None, 0.0, False, "k")

    monkeypatch.setattr(llm, "complete", fake_complete)
    with pytest.raises(llm.StructuredOutputError) as info:
        llm.complete_json_usage("q", AnswerOutput, purpose="answer", system="S")
    assert len(info.value.results) == 2 and len(sent) == 2

    monkeypatch.setattr(
        llm, "complete", lambda p, **kw: llm.LLMResult('{"answer": "ok"}', "m", 1, 2, 0, None, 0, True, "k")
    )
    value, results = llm.complete_json_usage("q", AnswerOutput, purpose="answer")
    assert value.answer == "ok" and results[0].cached
    assert llm.complete_json("q", AnswerOutput, purpose="answer").answer == "ok"


# --- invented references ------------------------------------------------------------------------------------


def test_invented_citations_are_dropped_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    fake = FakeLLM(
        {
            "answer": "John Roe",
            "citations": [
                {"article_id": "a2", "passage": "John Roe replaced Jane Doe"},
                {"article_id": "E2", "passage": ""},  # an evidence label: mapped to a1, passage filled in
                {"article_id": "zz-invented", "passage": "made up"},
            ],
            "timeline": [
                {"date": "2024-03-10", "event": "Roe named", "article_id": "a2"},
                {"date": "2023-01-15", "event": "Doe named", "article_id": "a1"},
                {"date": "2022-01-01", "event": "made up", "article_id": "nope"},
            ],
            "superseded": [{"claim": "made up", "article_id": "nope"}],
        }
    )
    with caplog.at_level(logging.WARNING, logger="tracer.answer.generate"):
        res = answer_question("Who runs Acme?", GRAPH, llm_fn=fake)
    out = res.output
    assert [c.article_id for c in out.citations] == ["a2", "a1"]
    assert out.citations[1].passage == "Jane Doe was named chief executive of Acme."
    assert [t.date for t in out.timeline] == ["2023-01-15", "2024-03-10"]  # sorted, invented one gone
    assert res.dropped == {"citations": 1, "path": 0, "timeline": 1, "superseded": 1}
    assert "dropped invented references" in caplog.text


def test_path_hops_must_match_shown_hops() -> None:
    reply = AnswerOutput.model_validate(
        {
            "answer": "John Roe",
            "path": [
                {
                    "from": "john roe",
                    "relation": "ceo_of",
                    "to": "ACME",
                    "article_id": "wrong",
                    "date": "1999",
                },
                {"from": "Acme", "relation": "OWNS", "to": "Moon"},  # invented
            ],
            "citations": [{"article_id": "a2", "passage": "x"}],
        }
    )
    out, dropped = clean_output(reply, GRAPH)
    assert dropped["path"] == 1
    expected = {"from": "John Roe", "relation": "CEO_OF", "to": "Acme", "article_id": "a2"}
    assert out.path == [PathHop.model_validate({**expected, "source": "Herald", "date": "2024-03-10"})]


def test_path_falls_back_to_cited_hops_and_superseded_comes_from_hops() -> None:
    reply = AnswerOutput.model_validate(
        {
            "answer": "John Roe",
            "citations": [{"article_id": "a2", "passage": "x"}, {"article_id": "a1", "passage": "y"}],
        }
    )
    out, _ = clean_output(reply, GRAPH)
    assert [h.from_ for h in out.path] == ["John Roe", "Jane Doe"]
    assert [(s.claim, s.article_id) for s in out.superseded] == [("Jane Doe CEO_OF Acme", "a1")]
    # the vector baseline shows no paths, so its path stays empty
    out_v, _ = clean_output(reply, VECTOR)
    assert out_v.path == [] and out_v.superseded == []
