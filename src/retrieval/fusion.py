"""Rank fusion for hybrid retrieval."""

from __future__ import annotations

from collections.abc import Sequence


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[int]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[int, float]]:
    """Fuse ranked ID lists with Reciprocal Rank Fusion.

    Why RRF instead of adding the two retrievers' scores together:

    BM25 scores and cosine similarities are not on the same scale and, worse,
    they are not on a *stable* scale. Cosine similarity from a normalised
    bi-encoder is bounded in ``[-1, 1]`` and, in practice, clusters tightly
    around 0.3-0.7 for a corpus of related documents. BM25 is unbounded, grows
    with query length and with corpus IDF, and can easily reach 15 for a rare
    term like "N50,000". Adding them means BM25 silently dominates; min-max
    normalising them per query means one outlier result rescales everything
    else, and a query where BM25 legitimately finds nothing gets its noise
    stretched to fill ``[0, 1]``.

    RRF throws the scores away and keeps only the ranks, which is the part both
    retrievers agree on the meaning of. A document at rank ``r`` contributes
    ``1 / (k + r)``, so agreement between the two retrievers is what promotes a
    result, and a single retriever's confident-but-wrong top hit cannot swamp
    the fused list. ``k=60`` is the value from Cormack et al. (2009); it
    flattens the contribution curve so that ranks 1 and 2 are not wildly
    further apart than ranks 9 and 10.

    Args:
        ranked_lists: One sequence of document IDs per retriever, best first.
        k: Rank damping constant.
        weights: Optional per-retriever weights, defaulting to equal weight.

    Returns:
        ``(doc_id, fused_score)`` pairs sorted by descending score, ties broken
        by document ID so the output is deterministic.

    Raises:
        ValueError: If ``weights`` is provided with the wrong length.
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights must have one entry per ranked list")

    scores: dict[int, float] = {}
    for ranked, weight in zip(ranked_lists, weights, strict=True):
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
