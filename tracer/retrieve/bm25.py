"""Okapi BM25 over chunk texts. Pure numpy, no network, deterministic.

Used by the vector RAG baseline (fused with dense retrieval) and on its own as a keyword fallback.

Tokenisation (:func:`tokenize`): NFKC-normalise and lowercase, split on runs of letters and digits
(``[^\\W_]+``, so ``"U.S."`` -> ``u``, ``s`` and ``"GPT-4"`` -> ``gpt``, ``4``), drop English stopwords
and single letters (single digits are kept), then Snowball-stem each token (``py_rust_stemmers``).

Scoring: Lucene's BM25 with ``k1=1.2``, ``b=0.75`` and ``idf = ln(1 + (N - df + 0.5) / (df + 0.5))``
(never negative). Each distinct query term counts once. Ties are broken by corpus order, so the same
index and query always give the same ranking.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from py_rust_stemmers import SnowballStemmer

DEFAULT_K1 = 1.2
DEFAULT_B = 0.75

_WORD = re.compile(r"[^\W_]+")
STOPWORDS = frozenset(
    """a about above after again against all also am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further had has
    have having he her here hers herself him himself his how i if in into is it its itself just me more
    most my myself no nor not now of off on once only or other our ours ourselves out over own same she
    should so some such than that the their theirs them themselves then there these they this those
    through to too under until up very was we were what when where which while who whom why will with
    would you your yours yourself yourselves""".split()
)


@lru_cache(maxsize=1)
def _stemmer() -> SnowballStemmer:
    return SnowballStemmer("english")


def tokenize(text: str) -> list[str]:
    """Lowercased, stopword-free, Snowball-stemmed word tokens of `text` (see the module docstring)."""
    words = _WORD.findall(unicodedata.normalize("NFKC", text).lower())
    kept = [w for w in words if w not in STOPWORDS and (len(w) > 1 or w.isdigit())]
    return list(_stemmer().stem_words(kept)) if kept else []


class BM25Index:
    """An in-memory BM25 index over `(id, text)` pairs."""

    def __init__(
        self, ids: Sequence[str], texts: Sequence[str], *, k1: float = DEFAULT_K1, b: float = DEFAULT_B
    ) -> None:
        if len(ids) != len(texts):
            raise ValueError(f"{len(ids)} ids for {len(texts)} texts")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate ids in BM25 index")
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError(f"need k1 >= 0 and 0 <= b <= 1, got k1={k1}, b={b}")
        self.ids = list(ids)
        self.k1 = k1
        self.b = b
        n = len(self.ids)
        postings: dict[str, tuple[list[int], list[int]]] = {}
        lengths = np.zeros(n, dtype=np.float32)
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            lengths[i] = sum(counts.values())
            for term, tf in counts.items():
                docs, tfs = postings.setdefault(term, ([], []))
                docs.append(i)
                tfs.append(tf)
        avgdl = float(lengths.mean()) if n and lengths.sum() else 1.0
        self._norm = (k1 * (1 - b + b * lengths / avgdl)).astype(np.float32)  # per-doc length term
        self._postings = {
            t: (np.asarray(d, dtype=np.int32), np.asarray(f, dtype=np.float32))
            for t, (d, f) in postings.items()
        }
        self._idf = {t: math.log(1 + (n - len(d) + 0.5) / (len(d) + 0.5)) for t, (d, _) in postings.items()}

    def __len__(self) -> int:
        return len(self.ids)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document for `query`, in index order."""
        out = np.zeros(len(self.ids), dtype=np.float32)
        for term in dict.fromkeys(tokenize(query)):
            if (posting := self._postings.get(term)) is None:
                continue
            docs, tf = posting
            out[docs] += self._idf[term] * tf * (self.k1 + 1) / (tf + self._norm[docs])
        return out

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Top `k` `(id, score)` pairs with score > 0, best first; ties keep corpus order."""
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        scores = self.scores(query)
        order = np.lexsort((np.arange(len(scores)), -scores))  # by -score, then index
        return [(self.ids[i], float(scores[i])) for i in order[:k] if scores[i] > 0]
