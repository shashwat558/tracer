"""tracer/llm.py with litellm mocked out: no network in any test."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import litellm
import pytest
from pydantic import BaseModel
from selfgraph import EntitiesOut

from tracer import llm

FREE = "gemini/gemini-3.5-flash-lite"
PAID = "test/paid"
LISTED = "test/listed"

PRICING = f"""
models:
  {FREE}: {{input: 0.0, output: 0.0, list_price: null}}
  {PAID}: {{input: 2.0, output: 10.0}}
  {LISTED}: {{input: 0.0, output: 0.0, list_price: {{input: 1.0, output: 4.0}}}}
"""

LOG_KEYS = {
    "ts", "run_id", "purpose", "model", "input_tokens", "output_tokens", "cost_usd",
    "list_cost_usd", "latency_s", "cached", "cache_key",
}  # fmt: skip


def _response(text: str = "hi", prompt_tokens: int = 100, completion_tokens: int = 20) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class FakeLiteLLM:
    """Records calls; replies come from a queue of responses or exceptions."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.replies: list[Any] = []

    def _next(self, kwargs: dict[str, Any]) -> Any:
        self.calls.append(kwargs)
        reply = self.replies.pop(0) if self.replies else _response()
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def completion(self, **kwargs: Any) -> Any:
        return self._next(kwargs)

    async def acompletion(self, **kwargs: Any) -> Any:
        return self._next(kwargs)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[FakeLiteLLM]:
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(PRICING)
    monkeypatch.setenv("TRACER_PRICING_PATH", str(pricing))
    monkeypatch.setenv("TRACER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TRACER_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("TRACER_RUN_ID", "t1")
    monkeypatch.setenv("RUN_SPEND_CAP_USD", "1")
    monkeypatch.setenv("EXTRACT_MODEL", FREE)
    monkeypatch.delenv("LLM_MAX_RPM", raising=False)
    monkeypatch.delenv("LLM_MAX_RETRIES", raising=False)
    f = FakeLiteLLM()
    monkeypatch.setattr(llm.litellm, "completion", f.completion)
    monkeypatch.setattr(llm.litellm, "acompletion", f.acompletion)
    monkeypatch.setattr(llm.litellm, "token_counter", lambda **_: 1000)
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    f.sleeps = sleeps  # type: ignore[attr-defined]
    llm.reset_spend()
    yield f
    llm.reset_spend()


def _log_lines(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "runs" / "t1" / "calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_model_from_env_and_cache_miss_then_hit(fake: FakeLiteLLM, tmp_path: Path) -> None:
    first = llm.complete("hello", purpose="extract")
    second = llm.complete("hello", purpose="extract")
    assert len(fake.calls) == 1  # the hit made no call
    assert fake.calls[0]["model"] == FREE
    assert (first.cached, second.cached) == (False, True)
    assert second.text == first.text == "hi"
    assert second.cost_usd == 0.0
    lines = _log_lines(tmp_path)
    assert [line["cached"] for line in lines] == [False, True]
    assert all(set(line) == LOG_KEYS for line in lines)
    assert lines[0]["purpose"] == "extract" and lines[0]["run_id"] == "t1"
    assert (lines[0]["input_tokens"], lines[0]["output_tokens"]) == (100, 20)
    assert list((tmp_path / "data" / "llm_cache").rglob("*.json"))  # no temp files left behind
    assert not list((tmp_path / "data" / "llm_cache").rglob(".tmp-*"))


def test_different_params_miss_the_cache(fake: FakeLiteLLM) -> None:
    llm.complete("hello", purpose="x", model=PAID, max_tokens=10)
    llm.complete("hello", purpose="x", model=PAID, max_tokens=11)
    assert len(fake.calls) == 2


def test_missing_model_env_fails(fake: FakeLiteLLM, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANSWER_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="ANSWER_MODEL"):
        llm.complete("hello", purpose="answer")


def test_cost_math_and_list_price(fake: FakeLiteLLM, tmp_path: Path) -> None:
    fake.replies = [_response(prompt_tokens=1_000, completion_tokens=500)]
    paid = llm.complete("a", purpose="answer", model=PAID)
    assert paid.cost_usd == pytest.approx((1_000 * 2.0 + 500 * 10.0) / 1e6)
    assert paid.list_cost_usd is None
    assert llm.spent_usd() == pytest.approx(paid.cost_usd)

    fake.replies = [_response(prompt_tokens=1_000_000, completion_tokens=1_000_000)]
    listed = llm.complete("b", purpose="answer", model=LISTED)
    assert listed.cost_usd == 0.0
    assert listed.list_cost_usd == pytest.approx(5.0)
    assert _log_lines(tmp_path)[-1]["list_cost_usd"] == pytest.approx(5.0)


def test_missing_pricing_raises_before_any_call(fake: FakeLiteLLM) -> None:
    with pytest.raises(llm.MissingPricingError, match="not/priced"):
        llm.complete("hello", purpose="x", model="not/priced")
    assert fake.calls == []


def test_spend_cap_blocks_before_sending(fake: FakeLiteLLM, monkeypatch: pytest.MonkeyPatch) -> None:
    # estimate: 1000 input tokens * $2/M + 2048 default output * $10/M ~= $0.0225
    monkeypatch.setenv("RUN_SPEND_CAP_USD", "0.02")
    with pytest.raises(llm.SpendCapExceeded):
        llm.complete("hello", purpose="x", model=PAID)
    assert fake.calls == []
    # a smaller max_tokens brings the estimate under the cap
    llm.complete("hello", purpose="x", model=PAID, max_tokens=100)
    assert len(fake.calls) == 1


def test_spend_cap_counts_actual_spend(fake: FakeLiteLLM, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUN_SPEND_CAP_USD", "0.05")
    fake.replies = [_response(prompt_tokens=1_000, completion_tokens=4_600)]  # $0.048
    llm.complete("one", purpose="x", model=PAID, max_tokens=4_600)
    with pytest.raises(llm.SpendCapExceeded):
        llm.complete("two", purpose="x", model=PAID, max_tokens=100)
    assert len(fake.calls) == 1


def test_429_retries_with_server_delay(fake: FakeLiteLLM) -> None:
    fake.replies = [
        litellm.RateLimitError(
            message="quota exceeded. Please retry in 7.5s.", llm_provider="gemini", model=FREE
        ),
        litellm.ServiceUnavailableError(message="overloaded", llm_provider="gemini", model=FREE),
        _response("ok"),
    ]
    result = llm.complete("hello", purpose="extract")
    assert result.text == "ok"
    assert len(fake.calls) == 3
    sleeps = fake.sleeps  # type: ignore[attr-defined]
    assert sleeps[0] == pytest.approx(8.0)  # server delay + margin
    assert len(sleeps) == 2


def test_retry_delay_from_gemini_retryinfo_and_header() -> None:
    body = litellm.RateLimitError(
        message='{"error": {"details": [{"retryDelay": "41s"}]}}', llm_provider="gemini", model=FREE
    )
    assert llm.server_retry_delay(body) == 41.0
    header = litellm.RateLimitError(
        message="slow down", llm_provider="x", model="m", headers={"Retry-After": "3"}
    )
    header.litellm_response_headers = {"Retry-After": "3"}
    assert llm.server_retry_delay(header) == 3.0


def test_429_gives_up_after_max_retries(fake: FakeLiteLLM, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")
    fake.replies = [litellm.RateLimitError(message="no", llm_provider="gemini", model=FREE) for _ in range(3)]
    with pytest.raises(litellm.RateLimitError):
        llm.complete("hello", purpose="extract")
    assert len(fake.calls) == 3


def test_non_retryable_error_is_not_retried(fake: FakeLiteLLM) -> None:
    fake.replies = [litellm.BadRequestError(message="bad", llm_provider="gemini", model=FREE)]
    with pytest.raises(litellm.BadRequestError):
        llm.complete("hello", purpose="extract")
    assert len(fake.calls) == 1


def test_temperature_dropped_for_gemini(fake: FakeLiteLLM) -> None:
    llm.complete("hello", purpose="extract", temperature=0, max_tokens=5, timeout=30)
    sent = fake.calls[0]
    assert "temperature" not in sent
    assert sent["max_tokens"] == 5 and sent["timeout"] == 30


def test_rpm_throttle_spaces_calls(fake: FakeLiteLLM, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MAX_RPM", "60")
    llm.complete("a", purpose="extract")
    llm.complete("b", purpose="extract")
    assert any(s > 0.5 for s in fake.sleeps)  # type: ignore[attr-defined]


class Answer(BaseModel):
    answer: str
    score: int


def test_complete_json_validates(fake: FakeLiteLLM) -> None:
    fake.replies = [_response('```json\n{"answer": "x", "score": 3}\n```')]
    out = llm.complete_json("q", Answer, purpose="extract", system="be brief")
    assert out == Answer(answer="x", score=3)
    sent = fake.calls[0]
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["messages"][0]["role"] == "system" and "be brief" in sent["messages"][0]["content"]


def test_complete_json_invalid_reply_is_evicted_and_raises(fake: FakeLiteLLM, tmp_path: Path) -> None:
    fake.replies = [_response('{"answer": "x"}'), _response("not json")]
    with pytest.raises(llm.StructuredOutputError):
        llm.complete_json("q", Answer, purpose="extract")
    assert len(fake.calls) == 2  # retried once, and not served from cache
    assert not list((tmp_path / "data" / "llm_cache").rglob("*.json"))


@pytest.mark.asyncio
async def test_selfgraph_adapter_routes_through_wrapper(fake: FakeLiteLLM, tmp_path: Path) -> None:
    fake.replies = [_response('{"entities": []}')]
    adapter = llm.SelfGraphLLM()
    out = await adapter.generate(system="extract", user="Acme hired Jane.", output=EntitiesOut)
    assert isinstance(out, EntitiesOut)
    again = await adapter.generate(system="extract", user="Acme hired Jane.", output=EntitiesOut)
    assert again == out
    assert len(fake.calls) == 1
    assert [line["cached"] for line in _log_lines(tmp_path)] == [False, True]


@pytest.mark.asyncio
async def test_acomplete_retries_429(fake: FakeLiteLLM, monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []

    async def fake_sleep(s: float) -> None:
        waits.append(s)

    monkeypatch.setattr(llm.asyncio, "sleep", fake_sleep)
    fake.replies = [
        litellm.RateLimitError(message="retry in 2s", llm_provider="gemini", model=FREE),
        _response(),
    ]
    result = await llm.acomplete("hello", purpose="extract")
    assert not result.cached and waits == [pytest.approx(2.5)]


def test_cache_write_is_thread_safe(fake: FakeLiteLLM) -> None:
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            llm.complete("same", purpose="extract")
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert llm.complete("same", purpose="extract").cached
