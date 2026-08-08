"""Okapi BM25 over the chunk collection.

Implemented here rather than pulled in as a dependency for two reasons: the
index has to serialise to plain JSON so it can be committed and loaded at
startup without a build step, and every extra package costs resident memory on
the free tier. The maths is standard Okapi BM25 with the usual ``k1=1.5``,
``b=0.75``.

Sparse retrieval earns its place in a regulatory corpus: users type exact
tokens - "NDPA", "Tier 1", "N50,000", "s.40" - and a 384-dimensional dense
vector is often indifferent to precisely the token that matters.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")

# Extremely common English words carry no discriminative signal and inflate the
# posting lists. Deliberately short: legal text uses "shall", "may", "not" with
# real meaning, so they stay.
_STOPWORDS = frozenset(
    """a an the of to in for on at by with and or as is are was were be been
    it its this that these those from which who whom what when where how""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase and tokenise text for sparse matching.

    Keeps intra-token dots so that ``s.40`` and ``4.2`` survive as single
    tokens, which matters when users cite clause numbers.

    Args:
        text: Raw text.

    Returns:
        Token list with stopwords removed.
    """
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class BM25Index:
    """Serialisable BM25 index over a fixed document collection.

    Attributes:
        k1: Term-frequency saturation parameter.
        b: Length-normalisation parameter.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        """Initialise an empty index.

        Args:
            k1: Term-frequency saturation parameter.
            b: Length-normalisation parameter.
        """
        self.k1 = k1
        self.b = b
        self._postings: dict[str, dict[int, int]] = {}
        self._doc_lengths: list[int] = []
        self._avg_length: float = 0.0
        self._n_docs: int = 0

    @property
    def n_docs(self) -> int:
        """Number of indexed documents."""
        return self._n_docs

    def fit(self, documents: list[str]) -> BM25Index:
        """Build the index from raw document texts.

        Args:
            documents: Text of each chunk, in index order.

        Returns:
            ``self``, for chaining.
        """
        self._postings = {}
        self._doc_lengths = []
        for doc_id, text in enumerate(documents):
            tokens = tokenize(text)
            self._doc_lengths.append(len(tokens))
            for term, count in Counter(tokens).items():
                self._postings.setdefault(term, {})[doc_id] = count
        self._n_docs = len(documents)
        self._avg_length = sum(self._doc_lengths) / self._n_docs if self._n_docs else 0.0
        return self

    def _idf(self, term: str) -> float:
        """Robertson/Sparck-Jones IDF with the usual +0.5 smoothing."""
        df = len(self._postings.get(term, {}))
        if df == 0:
            return 0.0
        return math.log(1.0 + (self._n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 30) -> list[tuple[int, float]]:
        """Score the collection against a query.

        Args:
            query: Natural-language query.
            top_k: Maximum number of results.

        Returns:
            ``(doc_index, score)`` pairs sorted by descending score. Documents
            with a zero score are omitted.
        """
        if self._n_docs == 0:
            return []
        scores: dict[int, float] = {}
        for term in tokenize(query):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf(term)
            for doc_id, freq in postings.items():
                length_norm = (
                    1 - self.b + self.b * (self._doc_lengths[doc_id] / (self._avg_length or 1.0))
                )
                contribution = idf * (freq * (self.k1 + 1)) / (freq + self.k1 * length_norm)
                scores[doc_id] = scores.get(doc_id, 0.0) + contribution
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:top_k]

    def to_dict(self) -> dict[str, Any]:
        """Serialise the index to JSON-compatible primitives."""
        return {
            "k1": self.k1,
            "b": self.b,
            "n_docs": self._n_docs,
            "avg_length": self._avg_length,
            "doc_lengths": self._doc_lengths,
            # JSON object keys must be strings; doc ids are restored on load.
            "postings": {
                term: {str(doc_id): freq for doc_id, freq in postings.items()}
                for term, postings in self._postings.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BM25Index:
        """Rebuild an index from :meth:`to_dict` output.

        Args:
            payload: Serialised index.

        Returns:
            The reconstructed index.
        """
        index = cls(k1=float(payload.get("k1", 1.5)), b=float(payload.get("b", 0.75)))
        index._n_docs = int(payload["n_docs"])
        index._avg_length = float(payload["avg_length"])
        index._doc_lengths = list(payload["doc_lengths"])
        index._postings = {
            term: {int(doc_id): int(freq) for doc_id, freq in postings.items()}
            for term, postings in payload["postings"].items()
        }
        return index
