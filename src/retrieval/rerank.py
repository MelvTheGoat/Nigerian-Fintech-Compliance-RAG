"""Cross-encoder reranking.

A cross-encoder reads the question and a passage together and scores how well
the passage answers it. It is far better at ordering a short list than the
bi-encoder or BM25, which compare independently computed representations, so
the search engine uses the cheaper retrievers to find candidates and this model
to put them in order.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    """Anything that scores (query, passage) pairs, higher meaning better."""

    model_name: str

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Score every passage against the query."""
        ...


class FastEmbedReranker:
    """A fastembed cross-encoder (``BAAI/bge-reranker-base`` by default)."""

    def __init__(
        self,
        model_name: str,
        cache_dir: Path | None = None,
        threads: int | None = None,
        batch_size: int = 4,
    ) -> None:
        """Load (and on first use, download) the cross-encoder.

        Args:
            model_name: fastembed cross-encoder id.
            cache_dir: Where weights are cached.
            threads: onnxruntime threads; ``None`` uses every core.
            batch_size: Pairs per forward pass.
        """
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = TextCrossEncoder(
            model_name=model_name,
            cache_dir=str(cache_dir) if cache_dir else None,
            threads=threads or None,
        )

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Score every passage against the query.

        Args:
            query: The user's question.
            passages: Candidate passages.

        Returns:
            One score per passage, in input order.
        """
        if not passages:
            return []
        # Every pair in a batch is padded to the longest one, so passages of
        # similar length go together: the same scores for less work.
        order = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        ranked = self._model.rerank(query, [passages[i] for i in order], batch_size=self.batch_size)
        scores = [0.0] * len(passages)
        for i, score in zip(order, ranked, strict=True):
            scores[i] = float(score)
        return scores


def build_reranker(
    enabled: bool,
    model_name: str,
    cache_dir: Path | None = None,
    threads: int = 0,
) -> Reranker | None:
    """Build the configured reranker, or ``None`` when disabled or unavailable.

    A missing reranker is not fatal: search falls back to fused ranking.
    """
    if not enabled:
        return None
    try:
        return FastEmbedReranker(model_name, cache_dir=cache_dir, threads=threads or None)
    except Exception as exc:
        logger.warning("reranker %s could not be loaded (%s); using fused ranking", model_name, exc)
        return None
