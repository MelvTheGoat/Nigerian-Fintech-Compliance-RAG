"""Retrieval and generation metrics.

Retrieval and generation are scored **separately and on purpose**. They fail for
different reasons and are fixed by different work: a bad answer over a correct
passage is a prompt or model problem, while a good-looking answer over the wrong
passage is a chunking or ranking problem. Reporting one blended number hides
which one you have.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.ingest.schema import Chunk


@dataclass(frozen=True)
class RelevanceLabel:
    """One labelled relevant location in the corpus.

    Attributes:
        doc: Document id, e.g. ``ndpa-2023``.
        section: Parsed section number, e.g. ``"40"``. Empty matches any
            section in the document.
    """

    doc: str
    section: str = ""

    def matches(self, chunk: Chunk) -> bool:
        """True when ``chunk`` is the labelled location.

        Args:
            chunk: A retrieved chunk.

        Returns:
            Whether the chunk satisfies this label.
        """
        if chunk.doc_id != self.doc:
            return False
        return not self.section or chunk.section_number == self.section


def first_relevant_rank(chunks: list[Chunk], labels: list[RelevanceLabel]) -> int | None:
    """Return the 1-indexed rank of the first relevant chunk.

    Args:
        chunks: Retrieved chunks in rank order.
        labels: Relevance labels for the question.

    Returns:
        The rank, or ``None`` when no retrieved chunk is relevant.
    """
    for rank, chunk in enumerate(chunks, start=1):
        if any(label.matches(chunk) for label in labels):
            return rank
    return None


def recall_at_k(chunks: list[Chunk], labels: list[RelevanceLabel], k: int) -> float:
    """Fraction of labelled locations found within the top ``k`` results.

    This is recall over *labelled locations*, not the binary "did we find
    anything" variant: a question labelled with two relevant sections scores 0.5
    when only one is retrieved. That is the stricter and more honest reading for
    a corpus where an answer often needs a statute and its implementing guidance
    together.

    Args:
        chunks: Retrieved chunks in rank order.
        labels: Relevance labels for the question.
        k: Cutoff.

    Returns:
        A value in ``[0, 1]``. Returns 0.0 when there are no labels.
    """
    if not labels:
        return 0.0
    top = chunks[:k]
    found = sum(1 for label in labels if any(label.matches(c) for c in top))
    return found / len(labels)


def hit_at_k(chunks: list[Chunk], labels: list[RelevanceLabel], k: int) -> float:
    """1.0 when at least one relevant chunk appears in the top ``k``.

    Args:
        chunks: Retrieved chunks in rank order.
        labels: Relevance labels for the question.
        k: Cutoff.

    Returns:
        1.0 or 0.0.
    """
    if not labels:
        return 0.0
    rank = first_relevant_rank(chunks[:k], labels)
    return 1.0 if rank is not None else 0.0


def reciprocal_rank(chunks: list[Chunk], labels: list[RelevanceLabel]) -> float:
    """Reciprocal of the rank of the first relevant chunk.

    Args:
        chunks: Retrieved chunks in rank order.
        labels: Relevance labels for the question.

    Returns:
        ``1/rank``, or 0.0 when nothing relevant was retrieved.
    """
    rank = first_relevant_rank(chunks, labels)
    return 1.0 / rank if rank else 0.0


def _normalise(text: str) -> str:
    """Lowercase and strip punctuation that varies between renderings."""
    return re.sub(r"[^a-z0-9%.,/-]+", " ", text.lower())


def key_facts_found(answer: str, expected: list[str]) -> tuple[int, int]:
    """Count how many expected substrings appear in an answer.

    Deliberately literal. Deadlines, thresholds and monetary amounts are exactly
    the things a compliance user copies out, and "72 hours" either appears or it
    does not. This is not a semantic similarity score and does not pretend to be.

    Args:
        answer: The generated answer text.
        expected: Substrings a correct answer must contain.

    Returns:
        ``(found, total)``.
    """
    if not expected:
        return 0, 0
    haystack = _normalise(answer)
    found = sum(1 for needle in expected if _normalise(needle).strip() in haystack)
    return found, len(expected)


@dataclass
class RetrievalScores:
    """Aggregated retrieval metrics.

    Attributes:
        n: Number of scored questions.
        recall_at: Mean recall at each cutoff.
        hit_at: Mean hit-rate at each cutoff.
        mrr: Mean reciprocal rank over the full result list.
        misses: Question ids where nothing relevant was retrieved.
    """

    n: int
    recall_at: dict[int, float]
    hit_at: dict[int, float]
    mrr: float
    misses: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialise for the JSON report."""
        return {
            "n": self.n,
            "recall_at": {str(k): round(v, 4) for k, v in self.recall_at.items()},
            "hit_at": {str(k): round(v, 4) for k, v in self.hit_at.items()},
            "mrr": round(self.mrr, 4),
            "misses": self.misses,
        }


@dataclass
class GenerationScores:
    """Aggregated generation metrics.

    Attributes:
        n_in_scope: Number of in-scope questions scored.
        n_out_of_scope: Number of out-of-scope questions scored.
        groundedness: Fraction of in-scope answers whose every citation is valid
            and whose cited claims overlap the cited passage.
        citation_validity: Fraction of in-scope answers with no invented marker.
        key_fact_recall: Fraction of expected key facts present in answers.
        refusal_correct_out_of_scope: Fraction of out-of-scope questions refused.
        false_refusal_in_scope: Fraction of in-scope questions wrongly refused.
        failures: Per-question failure notes.
    """

    n_in_scope: int
    n_out_of_scope: int
    groundedness: float
    citation_validity: float
    key_fact_recall: float
    refusal_correct_out_of_scope: float
    false_refusal_in_scope: float
    failures: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialise for the JSON report."""
        return {
            "n_in_scope": self.n_in_scope,
            "n_out_of_scope": self.n_out_of_scope,
            "groundedness": round(self.groundedness, 4),
            "citation_validity": round(self.citation_validity, 4),
            "key_fact_recall": round(self.key_fact_recall, 4),
            "refusal_correct_out_of_scope": round(self.refusal_correct_out_of_scope, 4),
            "false_refusal_in_scope": round(self.false_refusal_in_scope, 4),
            "failures": self.failures,
        }
