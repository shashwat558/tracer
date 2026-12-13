"""QuotaExhausted: a 429 that asks for a longer wait than LLM_MAX_RETRY_WAIT_S fails fast, no sleep."""

from __future__ import annotations

import litellm
import pytest

from tests.test_llm import FREE, FakeLiteLLM, _response, fake  # noqa: F401  (fixture import)
from tracer import llm


def test_long_429_raises_quota_exhausted_without_sleeping(fake: FakeLiteLLM) -> None:  # noqa: F811
    fake.replies = [
        litellm.RateLimitError(
            message="quota exceeded. Please retry in 3600s.", llm_provider="gemini", model=FREE
        )
    ]
    with pytest.raises(llm.QuotaExhausted) as info:
        llm.complete("hello", purpose="extract")
    assert info.value.retry_after_s == 3600
    assert isinstance(info.value.__cause__, litellm.RateLimitError)
    assert fake.sleeps == []  # type: ignore[attr-defined]
    assert len(fake.calls) == 1
    assert llm.complete("hello", purpose="extract").text == "hi"  # nothing cached by the failure


def test_retry_wait_cap_is_env_configurable(fake: FakeLiteLLM, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setenv("LLM_MAX_RETRY_WAIT_S", "5")
    fake.replies = [litellm.RateLimitError(message="retry in 7s", llm_provider="gemini", model=FREE)]
    with pytest.raises(llm.QuotaExhausted):
        llm.complete("hello", purpose="extract")
    monkeypatch.setenv("LLM_MAX_RETRY_WAIT_S", "10")
    fake.replies = [
        litellm.RateLimitError(message="retry in 7s", llm_provider="gemini", model=FREE),
        _response(),
    ]
    assert llm.complete("hello", purpose="extract").text == "hi"
    assert fake.sleeps == [pytest.approx(7.5)]  # type: ignore[attr-defined]


def test_per_day_quota_raises_even_with_short_delay(fake: FakeLiteLLM) -> None:  # noqa: F811
    msg = '{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "retryDelay": "20s"}'
    fake.replies = [litellm.RateLimitError(message=msg, llm_provider="gemini", model=FREE)]
    with pytest.raises(llm.QuotaExhausted):
        llm.complete("hello", purpose="extract")
    assert fake.sleeps == []  # type: ignore[attr-defined]


def test_503_with_long_delay_is_not_quota(fake: FakeLiteLLM) -> None:  # noqa: F811
    fake.replies = [
        litellm.ServiceUnavailableError(message="retry in 500s", llm_provider="gemini", model=FREE),
        _response(),
    ]
    assert llm.complete("hello", purpose="extract").text == "hi"


@pytest.mark.asyncio
async def test_async_429_raises_quota_exhausted(
    fake: FakeLiteLLM,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []

    async def fake_sleep(s: float) -> None:
        waits.append(s)

    monkeypatch.setattr(llm.asyncio, "sleep", fake_sleep)
    fake.replies = [litellm.RateLimitError(message="retry in 999s", llm_provider="gemini", model=FREE)]
    with pytest.raises(llm.QuotaExhausted):
        await llm.acomplete("hello", purpose="extract")
    assert waits == []


def test_gemini_per_minute_429_is_retried_not_quota(fake: FakeLiteLLM) -> None:  # noqa: F811
    body = (
        '{"error": {"code": 429, "message": "You exceeded your current quota.", '
        '"status": "RESOURCE_EXHAUSTED", '
        '"details": [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaMetric": '
        '"generativelanguage.googleapis.com/generate_content_free_tier_requests", "quotaId": '
        '"GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]}, '
        '{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "34s"}]}}'
    )
    fake.replies = [litellm.RateLimitError(message=body, llm_provider="gemini", model=FREE), _response("ok")]
    assert llm.complete("hello", purpose="extract").text == "ok"
    assert fake.sleeps == [pytest.approx(34.5)]  # type: ignore[attr-defined]
