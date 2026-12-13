import pydantic
import pytest

from tests.test_articles import FIXTURE
from tracer.ingest.articles import load_articles
from tracer.ingest.chunk import Chunk, chunk_article, chunk_id, chunk_text, estimate_tokens

AID = "a_0123456789abcdef"


def _sentence(i: int, words: int = 12) -> str:
    return " ".join(f"word{i}x{j}" for j in range(words)) + "."


def _check_invariants(body: str, chunks: list[Chunk], max_tokens: int) -> None:
    prev_end = 0
    for i, c in enumerate(chunks):
        assert body[c.start : c.end] == c.text
        assert c.text == c.text.strip() and c.text
        assert c.start >= prev_end
        assert c.chunk_id == chunk_id(AID, i) and c.ordinal == i and c.article_id == AID
        assert estimate_tokens(c.text) <= max_tokens
        prev_end = c.end
    # nothing but whitespace is dropped
    covered = "".join(body[a.end : b.start] for a, b in zip(chunks, chunks[1:], strict=False))
    assert covered.strip() == ""


def test_offsets_and_paragraph_split() -> None:
    paras = [" ".join(_sentence(p * 10 + k) for k in range(5)) for p in range(3)]
    body = "\n\n  " + "\n\n".join(paras) + "  \n"
    chunks = chunk_text(AID, body)
    assert [c.text for c in chunks] == paras
    _check_invariants(body, chunks, 300)
    assert chunks[0].start == 4  # leading whitespace trimmed by moving start


def test_short_paragraphs_merge_into_next() -> None:
    long_para = " ".join(_sentence(k) for k in range(5))
    body = f"Short title\n\nByline here\n\n{long_para}\n\nThe end."
    chunks = chunk_text(AID, body, min_tokens=20)
    assert len(chunks) == 1
    assert chunks[0].text == body  # merged chunk is the contiguous slice, blank lines included
    _check_invariants(body, chunks, 300)


def test_short_tail_merges_into_previous_only_under_cap() -> None:
    body = "A" * 100 + " " + "b" * 100 + "\n\nTail."
    assert [c.text for c in chunk_text(AID, body, max_tokens=100, min_tokens=10)] == [body]
    small_cap = chunk_text(AID, body, max_tokens=51, min_tokens=10)
    assert small_cap[-1].text == "Tail."
    _check_invariants(body, small_cap, 51)


def test_ids_stable_and_deterministic() -> None:
    body = "\n\n".join(" ".join(_sentence(p * 10 + k) for k in range(30)) for p in range(4))
    first = chunk_text(AID, body)
    assert first == chunk_text(AID, body)
    assert [c.chunk_id for c in first] == [f"{AID}#{i}" for i in range(len(first))]
    assert len({c.chunk_id for c in first}) == len(first)
    other = chunk_text("a_other", body)
    assert [c.text for c in other] == [c.text for c in first]
    assert not {c.chunk_id for c in other} & {c.chunk_id for c in first}


@pytest.mark.parametrize("body", ["", " ", "\n\n\n", " \t\r\n \r\n 　 "])
def test_empty_and_whitespace_bodies(body: str) -> None:
    assert chunk_text(AID, body) == []


def test_crlf_line_endings() -> None:
    paras = [" ".join(_sentence(p * 10 + k) for k in range(5)) for p in range(3)]
    body = "\r\n\r\n".join(paras) + "\r\n"
    chunks = chunk_text(AID, body)
    assert [c.text for c in chunks] == paras
    assert not any("\r" in c.text for c in chunks)
    _check_invariants(body, chunks, 300)
    # a whitespace-only line with CRLF still breaks paragraphs
    body2 = paras[0] + "\r\n \t\r\n" + paras[1]
    assert [c.text for c in chunk_text(AID, body2)] == paras[:2]


def test_single_giant_paragraph_splits_at_sentences() -> None:
    sentences = [_sentence(k) for k in range(200)]
    body = " ".join(sentences)
    chunks = chunk_text(AID, body, max_tokens=120)
    assert len(chunks) > 1
    _check_invariants(body, chunks, 120)
    for c in chunks:
        assert c.text.endswith(".")  # every cut is at a sentence boundary
        assert c.text.split(" ")[0].endswith("x0")


def test_sentence_over_cap_splits_on_whitespace() -> None:
    body = " ".join(f"w{j}" for j in range(2000)) + "."
    chunks = chunk_text(AID, body, max_tokens=50, min_tokens=0)
    assert len(chunks) > 1
    _check_invariants(body, chunks, 50)
    assert all(not c.text.startswith(" ") and body[c.start - 1 : c.start] in ("", " ") for c in chunks)


def test_unbroken_run_over_cap_is_cut() -> None:
    body = "x" * 1000
    chunks = chunk_text(AID, body, max_tokens=60, min_tokens=0)
    _check_invariants(body, chunks, 60)
    assert "".join(c.text for c in chunks) == body


def test_unicode() -> None:
    paras = [
        "Ünïcödé façade — naïve café in São Paulo. " * 3,
        "東京の株式市場は上昇した。日経平均は２％上げた。" * 4,
        "Emoji deals 🔥✨📨 and flags 🇺🇸 for everyone! " * 3,
    ]
    paras = [p.strip() for p in paras]
    body = " " + "\n\n".join(paras) + " \n"
    chunks = chunk_text(AID, body, min_tokens=0)
    assert [c.text for c in chunks] == paras
    _check_invariants(body, chunks, 300)
    small = chunk_text(AID, body, max_tokens=12, min_tokens=0)
    _check_invariants(body, small, 12)


def test_chunk_is_frozen() -> None:
    (c,) = chunk_text(AID, "Hello world.")
    with pytest.raises(pydantic.ValidationError):
        c.start = 3  # type: ignore[misc]


@pytest.mark.parametrize(("max_tokens", "min_tokens"), [(0, 0), (-5, 0), (100, 101), (100, -1)])
def test_bad_settings_rejected(max_tokens: int, min_tokens: int) -> None:
    with pytest.raises(ValueError):
        chunk_text(AID, "Some text.", max_tokens=max_tokens, min_tokens=min_tokens)


def test_chunk_article_uses_article_id() -> None:
    for article in load_articles(FIXTURE):
        chunks = chunk_article(article)
        assert chunks and all(c.article_id == article.id for c in chunks)
        assert all(article.body[c.start : c.end] == c.text for c in chunks)
