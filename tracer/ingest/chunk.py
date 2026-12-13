"""Paragraph chunker shared by the graph system and the vector baseline.

Both systems must see the same text, so both call :func:`chunk_text` (or :func:`chunk_article`).

Rules:

- Paragraphs are separated by one or more blank lines (``\\n``, ``\\r\\n`` and whitespace-only lines all
  count). Leading and trailing whitespace is cut off by moving ``start``/``end``, never by editing text,
  so ``body[chunk.start:chunk.end] == chunk.text`` always holds.
- A paragraph over ``max_tokens`` is split at sentence boundaries and its sentences are packed greedily
  into pieces under the cap. A single sentence over the cap is split at whitespace, and a single
  whitespace-free run over the cap is cut at character positions, so every chunk fits the cap.
- A piece under ``min_tokens`` merges with the pieces after it (and the last one with the piece before
  it) as long as the merged chunk still fits the cap. A merged chunk is the contiguous slice of the body
  from the first piece's start to the last piece's end, blank lines included.
- ``chunk_id`` is ``f"{article_id}#{ordinal}"`` with a 0-based ordinal, so the same body and settings
  always give the same ids.

Token counting is :func:`estimate_tokens`: ``ceil(n / 4)`` where ``n`` is the length of the text with
each whitespace run counted as one character. It is pure and needs no network. We do not use tiktoken or
``selfgraph.extraction.chunking.count_tokens``: the latter uses tiktoken's cl100k_base when the encoding
is cached on the machine and a ``len // 4`` estimate when it is not, so chunks would differ between
machines. On the MultiHop-RAG corpus the estimate is close to cl100k_base on average (see the TRA-5 PR).
"""

from __future__ import annotations

import re
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict

from tracer.ingest.articles import Article

DEFAULT_MAX_TOKENS = 300
DEFAULT_MIN_TOKENS = 50

# A newline followed by at least one whitespace-only line: a blank-line paragraph break.
_PARA_BREAK = re.compile(r"\n(?:[^\S\n]*\n)+")
# Sentence end: terminal punctuation, optional closing quotes/brackets, then whitespace.
_SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]]*(?=\s)")
_WHITESPACE = re.compile(r"\s+")
_NON_SPACE = re.compile(r"\S+")

Span = tuple[int, int]


class Chunk(BaseModel):
    """A contiguous slice of an article body: ``body[start:end] == text``."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    article_id: str
    ordinal: int
    start: int
    end: int
    text: str


def estimate_tokens(text: str) -> int:
    """Deterministic token estimate: ceil(len / 4) with whitespace runs counted as one character."""
    n = len(_WHITESPACE.sub(" ", text.strip()))
    return (n + 3) // 4


def chunk_id(article_id: str, ordinal: int) -> str:
    """Stable chunk id from the article id and the chunk's 0-based position."""
    return f"{article_id}#{ordinal}"


def chunk_text(
    article_id: str,
    body: str,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    min_tokens: int = DEFAULT_MIN_TOKENS,
) -> list[Chunk]:
    """Split ``body`` into paragraph chunks with character offsets. Pure and deterministic."""
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    if not 0 <= min_tokens <= max_tokens:
        raise ValueError(f"min_tokens must be in [0, max_tokens={max_tokens}], got {min_tokens}")

    def tokens(span: Span) -> int:
        return estimate_tokens(body[span[0] : span[1]])

    pieces: list[Span] = []
    for para in _paragraphs(body):
        if tokens(para) <= max_tokens:
            pieces.append(para)
        else:
            pieces.extend(_split_long(body, para, max_tokens, tokens))

    spans = _merge_short(pieces, min_tokens, max_tokens, tokens)
    return [
        Chunk(
            chunk_id=chunk_id(article_id, i),
            article_id=article_id,
            ordinal=i,
            start=s,
            end=e,
            text=body[s:e],
        )
        for i, (s, e) in enumerate(spans)
    ]


def chunk_article(
    article: Article, *, max_tokens: int = DEFAULT_MAX_TOKENS, min_tokens: int = DEFAULT_MIN_TOKENS
) -> list[Chunk]:
    """Chunk an :class:`Article` body."""
    return chunk_text(article.id, article.body, max_tokens=max_tokens, min_tokens=min_tokens)


def _trim(text: str, start: int, end: int) -> Span | None:
    """Shrink [start, end) past leading and trailing whitespace; None if nothing is left."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _paragraphs(body: str) -> list[Span]:
    spans: list[Span] = []
    pos = 0
    for m in _PARA_BREAK.finditer(body):
        if (span := _trim(body, pos, m.start())) is not None:
            spans.append(span)
        pos = m.end()
    if (span := _trim(body, pos, len(body))) is not None:
        spans.append(span)
    return spans


def _sub_spans(body: str, span: Span, pattern: re.Pattern[str], *, ends: bool) -> list[Span]:
    """Trimmed sub-spans of ``span``: cut after each match (``ends``) or take each match as a span."""
    start, end = span
    out: list[Span] = []
    if ends:
        pos = start
        for m in pattern.finditer(body, start, end):
            if (s := _trim(body, pos, m.end())) is not None:
                out.append(s)
            pos = m.end()
        if (s := _trim(body, pos, end)) is not None:
            out.append(s)
    else:
        out = [(m.start(), m.end()) for m in pattern.finditer(body, start, end)]
    return out


def _pack(units: list[Span], max_tokens: int, tokens: Callable[[Span], int]) -> list[Span]:
    """Greedily join consecutive units into spans that fit ``max_tokens``. Each unit must fit alone."""
    out: list[Span] = []
    cur: Span | None = None
    for unit in units:
        if cur is not None and tokens((cur[0], unit[1])) <= max_tokens:
            cur = (cur[0], unit[1])
        else:
            if cur is not None:
                out.append(cur)
            cur = unit
    if cur is not None:
        out.append(cur)
    return out


def _hard_split(span: Span, max_tokens: int, tokens: Callable[[Span], int]) -> list[Span]:
    """Cut a whitespace-free run into the longest pieces that fit ``max_tokens``."""
    start, end = span
    out: list[Span] = []
    while start < end:
        cut = min(end, start + 4 * max_tokens)
        while cut > start + 1 and tokens((start, cut)) > max_tokens:
            cut -= 1
        out.append((start, cut))
        start = cut
    return out


def _split_long(body: str, para: Span, max_tokens: int, tokens: Callable[[Span], int]) -> list[Span]:
    """Split an over-cap paragraph at sentence, then whitespace, then character boundaries."""
    units: list[Span] = []
    for sentence in _sub_spans(body, para, _SENTENCE_END, ends=True):
        if tokens(sentence) <= max_tokens:
            units.append(sentence)
            continue
        words: list[Span] = []
        for word in _sub_spans(body, sentence, _NON_SPACE, ends=False):
            if tokens(word) <= max_tokens:
                words.append(word)
            else:
                words.extend(_hard_split(word, max_tokens, tokens))
        units.extend(_pack(words, max_tokens, tokens))
    return _pack(units, max_tokens, tokens)


def _merge_short(
    pieces: list[Span], min_tokens: int, max_tokens: int, tokens: Callable[[Span], int]
) -> list[Span]:
    """Merge pieces under ``min_tokens`` into the following pieces, and a short tail into its predecessor."""
    out: list[Span] = []
    i = 0
    while i < len(pieces):
        cur = pieces[i]
        i += 1
        while tokens(cur) < min_tokens and i < len(pieces) and tokens((cur[0], pieces[i][1])) <= max_tokens:
            cur = (cur[0], pieces[i][1])
            i += 1
        out.append(cur)
    if len(out) >= 2 and tokens(out[-1]) < min_tokens and tokens((out[-2][0], out[-1][1])) <= max_tokens:
        out[-2:] = [(out[-2][0], out[-1][1])]
    return out
