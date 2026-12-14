"""tracer.llm.embed with litellm.embedding mocked out (the answer prompt tests are in test_answer.py)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import litellm
import pytest

from tracer import llm
from tracer.retrieve.embed import LiteLLMEmbedder, make_embedder

MODEL = "gemini/gemini-embedding-2"
PRICING = f"models:\n  {MODEL}: {{input: 0.0, output: 0.0, list_price: null}}\n"


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(PRICING)
    monkeypatch.setenv("TRACER_PRICING_PATH", str(pricing))
    monkeypatch.setenv("TRACER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TRACER_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("TRACER_RUN_ID", "test-run")
    monkeypatch.delenv("LLM_MAX_RPM", raising=False)
    llm.reset_spend()


class FakeEmbedding:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.errors: list[BaseException] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.errors:
            raise self.errors.pop(0)
        data = [{"index": i, "embedding": [float(len(t)), float(i)]} for i, t in enumerate(kwargs["input"])]
        return SimpleNamespace(data=list(reversed(data)), usage=SimpleNamespace(prompt_tokens=7))


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeEmbedding:
    f = FakeEmbedding()
    monkeypatch.setattr(litellm, "embedding", f)
    return f


def _log(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "runs" / "test-run" / "calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_embed_batches_caches_and_logs(fake: FakeEmbedding, tmp_path: Path) -> None:
    out = llm.embed(["a", "bb", "ccc"], model=MODEL, batch_size=2)
    assert out == [[1.0, 0.0], [2.0, 1.0], [3.0, 0.0]]  # reordered by response index
    assert [c["input"] for c in fake.calls] == [["a", "bb"], ["ccc"]]

    again = llm.embed(["ccc", "dddd"], model=MODEL)
    assert again[0] == [3.0, 0.0]  # cached
    assert fake.calls[-1]["input"] == ["dddd"]  # only the miss is sent

    lines = _log(tmp_path)
    assert {line["purpose"] for line in lines} == {"embed"}
    assert [line["cached"] for line in lines] == [False, False, True, False]
    assert lines[0]["input_tokens"] == 7 and lines[0]["cost_usd"] == 0.0


def test_embed_params_are_part_of_the_cache_key(fake: FakeEmbedding) -> None:
    llm.embed(["x"], model=MODEL)
    llm.embed(["x"], model=MODEL, dimensions=2)
    assert len(fake.calls) == 2
    assert fake.calls[1]["dimensions"] == 2


def test_embed_unpriced_model_fails_before_sending(fake: FakeEmbedding) -> None:
    with pytest.raises(llm.MissingPricingError):
        llm.embed(["x"], model="gemini/unpriced-embedder")
    assert fake.calls == []


def test_embed_retries_429_then_succeeds(fake: FakeEmbedding, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    err = litellm.RateLimitError("quota, retry in 1s", llm_provider="gemini", model=MODEL)
    fake.errors.append(err)
    assert llm.embed(["x"], model=MODEL) == [[1.0, 0.0]]
    assert len(fake.calls) == 2


def test_embed_non_retryable_error_propagates(fake: FakeEmbedding) -> None:
    fake.errors.append(ValueError("bad request"))
    with pytest.raises(ValueError, match="bad request"):
        llm.embed(["x"], model=MODEL)
    assert llm.spent_usd() == 0.0


def test_litellm_embedder_routes_through_llm(fake: FakeEmbedding) -> None:
    emb = make_embedder(MODEL)
    assert isinstance(emb, LiteLLMEmbedder)
    assert emb.embed_documents(["ab", "c"]).shape == (2, 2)
    assert emb.embed_query("abc").tolist() == [3.0, 0.0]
