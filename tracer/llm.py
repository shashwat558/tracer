"""The only place in Tracer that talks to a model provider.

Every call goes through litellm and gets, in order: a model from the argument or the purpose's env var,
unsupported params dropped, a disk-cache lookup, a pricing check and a spend-cap check (before anything
is sent), an optional RPM throttle, 429/503 backoff that honours the server's retry delay, and one JSON
line in ``runs/<run_id>/calls.jsonl``.
"""

from __future__ import annotations

import asyncio
import email.utils
import hashlib
import json
import os
import random
import re
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar

import litellm
import yaml
from pydantic import BaseModel, ValidationError

from tracer.settings import ROOT

T = TypeVar("T", bound=BaseModel)
litellm.suppress_debug_info = True  # no provider-list banners on stdout
Messages = list[dict[str, Any]]

PURPOSE_ENV = {"extract": "EXTRACT_MODEL", "plan": "PLAN_MODEL", "answer": "ANSWER_MODEL"}
DEFAULT_OUTPUT_TOKENS = 2048  # output estimate for the spend cap when max_tokens is not given
DEFAULT_SPEND_CAP_USD = 5.0
MAX_RETRIES = 6
BASE_BACKOFF_S = 2.0
MAX_BACKOFF_S = 120.0
DEFAULT_MAX_RETRY_WAIT_S = 120.0  # a 429 asking for longer than LLM_MAX_RETRY_WAIT_S raises QuotaExhausted
RETRYABLE_STATUS = (429, 503)
# litellm client args: always passed through, never part of the cache key
CLIENT_ARGS = frozenset({"api_key", "api_base", "base_url", "timeout", "extra_headers"})


class SpendCapExceeded(RuntimeError):
    """A call would push this process past RUN_SPEND_CAP_USD; nothing was sent."""


class MissingPricingError(LookupError):
    """The model has no entry in config/pricing.yaml; we never price it at $0 silently."""


class StructuredOutputError(ValueError):
    """The model's reply did not validate against the requested pydantic model.

    ``results`` holds every attempt's :class:`LLMResult`, so callers can still count its tokens.
    """

    def __init__(self, message: str, results: Sequence[LLMResult] = ()) -> None:
        super().__init__(message)
        self.results = list(results)


class QuotaExhausted(RuntimeError):
    """A 429 asked us to wait longer than LLM_MAX_RETRY_WAIT_S (or named a daily quota): stop, don't sleep.

    Callers keep what they cached so far and resume on the next run.
    """

    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    list_cost_usd: float | None
    latency_s: float
    cached: bool
    cache_key: str


# --- paths, run id, pricing -------------------------------------------------------------------------


def data_dir() -> Path:
    return Path(os.environ.get("TRACER_DATA_DIR") or ROOT / "data")


def runs_dir() -> Path:
    return Path(os.environ.get("TRACER_RUNS_DIR") or ROOT / "runs")


_DEFAULT_RUN_ID = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"


def current_run_id(run_id: str | None = None) -> str:
    return run_id or os.environ.get("TRACER_RUN_ID") or _DEFAULT_RUN_ID


def resolve_model(model: str | None, purpose: str) -> str:
    if model:
        return model
    env = PURPOSE_ENV.get(purpose)
    value = os.environ.get(env) if env else None
    if not value:
        hint = f"set {env}" if env else f"pass model= (no env var for purpose {purpose!r})"
        raise RuntimeError(f"no model for purpose {purpose!r}: {hint}")
    return value


@lru_cache(maxsize=4)
def _load_pricing(path: Path) -> dict[str, Any]:
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    return dict(data.get("models") or {})


def pricing_path() -> Path:
    return Path(os.environ.get("TRACER_PRICING_PATH") or ROOT / "config" / "pricing.yaml")


def _rate(entry: Mapping[str, Any], model: str) -> tuple[float, float]:
    try:
        return float(entry["input"]), float(entry["output"])
    except (KeyError, TypeError, ValueError) as exc:
        raise MissingPricingError(f"pricing for {model!r} needs numeric input and output") from exc


def compute_cost(model: str, input_tokens: int, output_tokens: int) -> tuple[float, float | None]:
    """Return (cost, list-price cost or None) in USD for one call. Prices are USD per 1M tokens."""
    entry = _load_pricing(pricing_path()).get(model)
    if entry is None:
        raise MissingPricingError(f"model {model!r} is not in {pricing_path()}; add its price first")
    inp, out = _rate(entry, model)
    cost = (input_tokens * inp + output_tokens * out) / 1_000_000
    list_price = entry.get("list_price")
    if not list_price:
        return cost, None
    lin, lout = _rate(list_price, model)
    return cost, (input_tokens * lin + output_tokens * lout) / 1_000_000


# --- spend cap and throttle ---------------------------------------------------------------------------

_lock = threading.Lock()
_spent_usd = 0.0  # actual spend this process
_reserved_usd = 0.0  # estimates of calls in flight
_next_slot = 0.0  # monotonic time the next call may start (LLM_MAX_RPM)


def spend_cap_usd() -> float:
    return float(os.environ.get("RUN_SPEND_CAP_USD") or DEFAULT_SPEND_CAP_USD)


def spent_usd() -> float:
    return _spent_usd


def reset_spend() -> None:
    """Forget this process's spend (tests and long-lived servers that start a new run)."""
    global _spent_usd, _reserved_usd, _next_slot
    with _lock:
        _spent_usd = _reserved_usd = _next_slot = 0.0


def _reserve(model: str, estimate: float) -> None:
    global _reserved_usd
    with _lock:
        cap = spend_cap_usd()
        if _spent_usd + _reserved_usd + estimate > cap:
            raise SpendCapExceeded(
                f"{model}: estimated ${estimate:.4f} on top of ${_spent_usd + _reserved_usd:.4f} "
                f"would cross RUN_SPEND_CAP_USD=${cap:.2f}"
            )
        _reserved_usd += estimate


def _settle(estimate: float, actual: float) -> None:
    global _spent_usd, _reserved_usd
    with _lock:
        _reserved_usd = max(0.0, _reserved_usd - estimate)
        _spent_usd += actual


def _throttle_wait() -> float:
    """Claim the next start slot under LLM_MAX_RPM and return how long to wait for it."""
    global _next_slot
    rpm = float(os.environ.get("LLM_MAX_RPM") or 0)
    if rpm <= 0:
        return 0.0
    with _lock:
        now = time.monotonic()
        start = max(now, _next_slot)
        _next_slot = start + 60.0 / rpm
        return start - now


# --- params, cache, log --------------------------------------------------------------------------------


def _messages(prompt: str | Sequence[Mapping[str, Any]], system: str | None) -> Messages:
    if isinstance(prompt, str):
        msgs: Messages = [{"role": "user", "content": prompt}]
    else:
        msgs = [dict(m) for m in prompt]
    if system is not None:
        msgs.insert(0, {"role": "system", "content": system})
    return msgs


def _supported_params(model: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """Drop params the provider rejects (Gemini refuses `temperature`, CHALLENGES #5)."""
    try:
        supported = litellm.get_supported_openai_params(model=model)
    except Exception:
        supported = None
    if supported is None:
        return dict(params)
    return {k: v for k, v in params.items() if k in supported}


def _split(params: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    model_params = {k: v for k, v in params.items() if k not in CLIENT_ARGS}
    return model_params, {k: v for k, v in params.items() if k in CLIENT_ARGS}


def cache_key(model: str, messages: Messages, params: Mapping[str, Any]) -> str:
    blob = json.dumps({"model": model, "messages": messages, "params": params}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _cache_path(key: str) -> Path:
    return data_dir() / "llm_cache" / key[:2] / f"{key}.json"


def _cache_get(key: str) -> dict[str, Any] | None:
    try:
        return dict(json.loads(_cache_path(key).read_text()))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _cache_put(key: str, value: Mapping[str, Any]) -> None:
    path = _cache_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f)
        os.replace(tmp, path)  # atomic: readers see the old file or the whole new one
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def evict(key: str) -> None:
    _cache_path(key).unlink(missing_ok=True)


def _log(run_id: str, purpose: str, result: LLMResult) -> None:
    line = {
        "ts": datetime.now(UTC).isoformat(),
        "run_id": run_id,
        "purpose": purpose,
        "model": result.model,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
        "list_cost_usd": result.list_cost_usd,
        "latency_s": round(result.latency_s, 4),
        "cached": result.cached,
        "cache_key": result.cache_key,
    }
    path = runs_dir() / run_id / "calls.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a") as f:  # one short write per line; O_APPEND keeps processes apart
        f.write(json.dumps(line) + "\n")


# --- retries -------------------------------------------------------------------------------------------

_DELAY_PATTERNS = (
    re.compile(r'"?retryDelay"?\s*[:=]\s*"?(\d+(?:\.\d+)?)s'),
    re.compile(r"retry in (\d+(?:\.\d+)?)\s*s", re.IGNORECASE),
)


def _status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    return status if isinstance(status, int) else None


def server_retry_delay(exc: BaseException) -> float | None:
    """The wait the server asked for: Retry-After headers, else Gemini's RetryInfo `retryDelay`."""
    headers = getattr(exc, "litellm_response_headers", None) or getattr(
        getattr(exc, "response", None), "headers", None
    )
    if headers:
        lower = {str(k).lower(): v for k, v in dict(headers).items()}
        if (ms := lower.get("retry-after-ms")) is not None:
            try:
                return float(ms) / 1000
            except ValueError:
                pass
        if (value := lower.get("retry-after")) is not None:
            try:
                return float(value)
            except ValueError:
                parsed = email.utils.parsedate_tz(value)
                if parsed is not None:
                    return max(0.0, email.utils.mktime_tz(parsed) - time.time())
    text = str(exc)
    for pattern in _DELAY_PATTERNS:
        if m := pattern.search(text):
            return float(m.group(1))
    return None


def max_retry_wait_s() -> float:
    return float(os.environ.get("LLM_MAX_RETRY_WAIT_S") or DEFAULT_MAX_RETRY_WAIT_S)


def _backoff(exc: BaseException, attempt: int) -> float | None:
    """Seconds to wait before retrying, or None if the error is not a retryable 429/503.

    Raises QuotaExhausted (chained to `exc`) for a 429 whose server delay exceeds LLM_MAX_RETRY_WAIT_S,
    or that names a per-day quota (Gemini's `quotaId` ends in `PerDay`): waiting would not help.
    """
    status = _status(exc)
    if status not in RETRYABLE_STATUS:
        return None
    wait = server_retry_delay(exc)
    if status == 429:
        cap = max_retry_wait_s()
        if wait is not None and wait > cap:
            msg = f"429 asks for a {wait:.0f}s wait, over LLM_MAX_RETRY_WAIT_S={cap:.0f}"
            raise QuotaExhausted(msg, wait) from exc
        if "PerDay" in str(exc):
            raise QuotaExhausted("429 on a per-day quota", wait) from exc
    if wait is None:
        wait = min(BASE_BACKOFF_S * 2**attempt, MAX_BACKOFF_S) * (1 + random.random() * 0.25)
    return wait + 0.5  # small margin past the server's window


def _max_retries() -> int:
    return int(os.environ.get("LLM_MAX_RETRIES") or MAX_RETRIES)


# --- the calls -----------------------------------------------------------------------------------------


@dataclass
class _Prepared:
    model: str
    purpose: str
    run_id: str
    messages: Messages
    params: dict[str, Any]
    client: dict[str, Any]
    key: str
    estimate: float


def _prepare(
    prompt: str | Sequence[Mapping[str, Any]],
    *,
    model: str | None,
    purpose: str,
    system: str | None,
    run_id: str | None,
    params: Mapping[str, Any],
) -> _Prepared:
    name = resolve_model(model, purpose)
    compute_cost(name, 0, 0)  # fail fast on an unpriced model, even before a cache lookup
    msgs = _messages(prompt, system)
    model_params, client = _split(params)
    sent = _supported_params(name, model_params)
    key = cache_key(name, msgs, sent)
    return _Prepared(name, purpose, current_run_id(run_id), msgs, sent, client, key, 0.0)


def _cached_result(p: _Prepared) -> LLMResult | None:
    hit = _cache_get(p.key)
    if hit is None:
        return None
    result = LLMResult(
        text=hit["text"],
        model=p.model,
        input_tokens=int(hit.get("input_tokens", 0)),
        output_tokens=int(hit.get("output_tokens", 0)),
        cost_usd=0.0,
        list_cost_usd=0.0 if _has_list_price(p.model) else None,
        latency_s=0.0,
        cached=True,
        cache_key=p.key,
    )
    _log(p.run_id, p.purpose, result)
    return result


def _has_list_price(model: str) -> bool:
    entry = _load_pricing(pricing_path()).get(model) or {}
    return bool(entry.get("list_price"))


def _check_budget(p: _Prepared) -> None:
    """Price the call before sending it: raises MissingPricingError or SpendCapExceeded."""
    try:
        input_tokens = litellm.token_counter(model=p.model, messages=p.messages)
    except Exception:
        input_tokens = sum(len(str(m.get("content", ""))) for m in p.messages) // 3 + 16
    out = p.params.get("max_tokens") or p.params.get("max_completion_tokens") or DEFAULT_OUTPUT_TOKENS
    p.estimate, _ = compute_cost(p.model, int(input_tokens), int(out))
    _reserve(p.model, p.estimate)


def _finish(p: _Prepared, response: Any, latency: float) -> LLMResult:
    usage = getattr(response, "usage", None)
    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    text = response.choices[0].message.content or ""
    cost, list_cost = compute_cost(p.model, input_tokens, output_tokens)
    _settle(p.estimate, cost)
    _cache_put(p.key, {"text": text, "input_tokens": input_tokens, "output_tokens": output_tokens})
    result = LLMResult(text, p.model, input_tokens, output_tokens, cost, list_cost, latency, False, p.key)
    _log(p.run_id, p.purpose, result)
    return result


def complete(
    prompt: str | Sequence[Mapping[str, Any]],
    *,
    purpose: str,
    model: str | None = None,
    system: str | None = None,
    run_id: str | None = None,
    **params: Any,
) -> LLMResult:
    """Run one chat completion (sync). `prompt` is a user string or a list of chat messages."""
    p = _prepare(prompt, model=model, purpose=purpose, system=system, run_id=run_id, params=params)
    if (hit := _cached_result(p)) is not None:
        return hit
    _check_budget(p)
    try:
        attempt = 0
        while True:
            if wait := _throttle_wait():
                time.sleep(wait)
            start = time.perf_counter()
            try:
                response = litellm.completion(model=p.model, messages=p.messages, **p.params, **p.client)
            except Exception as exc:
                delay = _backoff(exc, attempt)
                if delay is None or attempt >= _max_retries():
                    raise
                attempt += 1
                time.sleep(delay)
                continue
            return _finish(p, response, time.perf_counter() - start)
    except BaseException:
        _settle(p.estimate, 0.0)
        raise


async def acomplete(
    prompt: str | Sequence[Mapping[str, Any]],
    *,
    purpose: str,
    model: str | None = None,
    system: str | None = None,
    run_id: str | None = None,
    **params: Any,
) -> LLMResult:
    """Async twin of `complete`."""
    p = _prepare(prompt, model=model, purpose=purpose, system=system, run_id=run_id, params=params)
    if (hit := _cached_result(p)) is not None:
        return hit
    _check_budget(p)
    try:
        attempt = 0
        while True:
            if wait := _throttle_wait():
                await asyncio.sleep(wait)
            start = time.perf_counter()
            try:
                response = await litellm.acompletion(
                    model=p.model, messages=p.messages, **p.params, **p.client
                )
            except Exception as exc:
                delay = _backoff(exc, attempt)
                if delay is None or attempt >= _max_retries():
                    raise
                attempt += 1
                await asyncio.sleep(delay)
                continue
            return _finish(p, response, time.perf_counter() - start)
    except BaseException:
        _settle(p.estimate, 0.0)
        raise


# --- structured output -----------------------------------------------------------------------------------


def _json_system(system: str | None, output: type[BaseModel]) -> str:
    schema = json.dumps(output.model_json_schema(), separators=(",", ":"))
    rule = f"Reply with one JSON object only, valid against this JSON schema:\n{schema}"
    return f"{system}\n\n{rule}" if system else rule


def _parse(text: str, output: type[T]) -> T:
    body = text.strip()
    if body.startswith("```"):
        body = body.split("\n", 1)[1] if "\n" in body else ""
        body = body.rsplit("```", 1)[0]
    return output.model_validate_json(body)


def _json_args(system: str | None, output: type[BaseModel], params: dict[str, Any]) -> dict[str, Any]:
    params.setdefault("response_format", {"type": "json_object"})
    return {"system": _json_system(system, output), **params}


def complete_json_usage(
    prompt: str | Sequence[Mapping[str, Any]],
    output: type[T],
    *,
    purpose: str,
    model: str | None = None,
    system: str | None = None,
    run_id: str | None = None,
    json_retries: int = 1,
    **params: Any,
) -> tuple[T, list[LLMResult]]:
    """`complete_json`, also returning the :class:`LLMResult` of every attempt (for token accounting).

    An invalid reply is evicted from the cache (so it is never replayed) and asked again up to
    `json_retries` times, then StructuredOutputError (carrying the attempts' results) is raised.
    """
    args = _json_args(system, output, params)
    results: list[LLMResult] = []
    for attempt in range(json_retries + 1):
        result = complete(prompt, purpose=purpose, model=model, run_id=run_id, **args)
        results.append(result)
        try:
            return _parse(result.text, output), results
        except ValidationError as exc:
            evict(result.cache_key)
            if attempt == json_retries:
                message = f"{result.model} reply is not a valid {output.__name__}"
                raise StructuredOutputError(message, results) from exc
    raise AssertionError("unreachable")


def complete_json(
    prompt: str | Sequence[Mapping[str, Any]],
    output: type[T],
    *,
    purpose: str,
    model: str | None = None,
    system: str | None = None,
    run_id: str | None = None,
    json_retries: int = 1,
    **params: Any,
) -> T:
    """Run a JSON-mode completion and return it validated as `output`.

    An invalid reply is evicted from the cache (so it is never replayed) and asked again up to
    `json_retries` times, then StructuredOutputError is raised.
    """
    value, _ = complete_json_usage(
        prompt, output, purpose=purpose, model=model, system=system, run_id=run_id,
        json_retries=json_retries, **params,
    )  # fmt: skip
    return value


async def acomplete_json(
    prompt: str | Sequence[Mapping[str, Any]],
    output: type[T],
    *,
    purpose: str,
    model: str | None = None,
    system: str | None = None,
    run_id: str | None = None,
    json_retries: int = 1,
    **params: Any,
) -> T:
    """Async twin of `complete_json`."""
    args = _json_args(system, output, params)
    for attempt in range(json_retries + 1):
        result = await acomplete(prompt, purpose=purpose, model=model, run_id=run_id, **args)
        try:
            return _parse(result.text, output)
        except ValidationError as exc:
            evict(result.cache_key)
            if attempt == json_retries:
                raise StructuredOutputError(f"{result.model} reply is not a valid {output.__name__}") from exc
    raise AssertionError("unreachable")


# --- SelfGraph adapter -----------------------------------------------------------------------------------


class SelfGraphLLM:
    """selfgraph `LLMClient` over this module, so extraction is cached, logged and capped.

    Pass as `llm=SelfGraphLLM()` (see NOTES_APIS.md "LLM client injection").
    """

    def __init__(
        self, *, model: str | None = None, purpose: str = "extract", run_id: str | None = None, **params: Any
    ) -> None:
        self.model = model
        self.purpose = purpose
        self.run_id = run_id
        self.params = params

    async def generate(self, *, system: str, user: str, output: type[T]) -> T:
        return await acomplete_json(
            user,
            output,
            purpose=self.purpose,
            model=self.model,
            system=system,
            run_id=self.run_id,
            **self.params,
        )


# --- embeddings ------------------------------------------------------------------------------------------

EMBED_BATCH = 100  # Gemini's batchEmbedContents takes at most 100 texts per request


def embed_cache_key(model: str, text: str, params: Mapping[str, Any]) -> str:
    blob = json.dumps({"embed": model, "input": text, "params": params}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _embed_cache_path(key: str) -> Path:
    return data_dir() / "embed_cache" / "llm" / key[:2] / f"{key}.json"


def _embed_cache_get(key: str) -> list[float] | None:
    try:
        return [float(x) for x in json.loads(_embed_cache_path(key).read_text())["embedding"]]
    except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError):
        return None


def _embed_cache_put(key: str, vector: Sequence[float]) -> None:
    path = _embed_cache_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump({"embedding": list(vector)}, f)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _embedding_vectors(response: Any, n: int) -> list[list[float]]:
    data = list(getattr(response, "data", None) or [])
    if len(data) != n:
        raise ValueError(f"embedding response has {len(data)} vectors for {n} inputs")

    def field(item: Any, name: str) -> Any:
        return item[name] if isinstance(item, Mapping) else getattr(item, name)

    data.sort(key=lambda item: int(field(item, "index") or 0))
    return [[float(x) for x in field(item, "embedding")] for item in data]


def _embed_batch(
    model: str, texts: list[str], params: dict[str, Any], client: dict[str, Any], run: str
) -> Any:
    estimate, _ = compute_cost(model, sum(len(t) // 3 + 1 for t in texts), 0)
    _reserve(model, estimate)
    try:
        attempt = 0
        while True:
            if wait := _throttle_wait():
                time.sleep(wait)
            start = time.perf_counter()
            try:
                response = litellm.embedding(model=model, input=texts, **params, **client)
            except Exception as exc:
                delay = _backoff(exc, attempt)
                if delay is None or attempt >= _max_retries():
                    raise
                attempt += 1
                time.sleep(delay)
                continue
            latency = time.perf_counter() - start
            break
    except BaseException:
        _settle(estimate, 0.0)
        raise
    usage = getattr(response, "usage", None)
    tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    cost, list_cost = compute_cost(model, tokens, 0)
    _settle(estimate, cost)
    key = hashlib.sha256("".join(embed_cache_key(model, t, params) for t in texts).encode()).hexdigest()
    _log(run, "embed", LLMResult("", model, tokens, 0, cost, list_cost, latency, False, key))
    return response


def embed(
    texts: Sequence[str],
    *,
    model: str,
    run_id: str | None = None,
    batch_size: int = EMBED_BATCH,
    **params: Any,
) -> list[list[float]]:
    """Embed `texts` with a litellm embedding model (e.g. ``gemini/gemini-embedding-2``).

    Each text is cached on disk under ``data/embed_cache/llm/`` keyed by (model, text, params), so only
    misses are sent, in batches of `batch_size`. Pricing, spend cap, throttle, 429 backoff and the call
    log work as for `complete`; each sent batch logs one line with purpose ``embed``.
    """
    compute_cost(model, 0, 0)  # fail fast on an unpriced model
    model_params, client = _split(params)
    keys = [embed_cache_key(model, t, model_params) for t in texts]
    out: list[list[float] | None] = [_embed_cache_get(k) for k in keys]
    run = current_run_id(run_id)
    if any(v is not None for v in out):
        key = hashlib.sha256("".join(k for k, v in zip(keys, out, strict=True) if v).encode()).hexdigest()
        _log(run, "embed", LLMResult("", model, 0, 0, 0.0, None, 0.0, True, key))
    missing = [i for i, v in enumerate(out) if v is None]
    for b in range(0, len(missing), max(1, batch_size)):
        idx = missing[b : b + max(1, batch_size)]
        batch = [texts[i] for i in idx]
        response = _embed_batch(model, batch, model_params, client, run)
        for i, vector in zip(idx, _embedding_vectors(response, len(batch)), strict=True):
            _embed_cache_put(keys[i], vector)
            out[i] = vector
    vectors = [v for v in out if v is not None]
    if len(vectors) != len(texts):
        raise RuntimeError(f"{len(texts) - len(vectors)} embeddings missing after the call")
    return vectors
