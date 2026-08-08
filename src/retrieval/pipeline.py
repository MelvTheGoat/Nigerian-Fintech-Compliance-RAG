"""The hybrid retrieval pipeline.

Query -> (dense search, BM25 search) -> reciprocal rank fusion -> optional
cross-encoder rerank -> top-k chunks with citation metadata.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from src.ingest.schema import Chunk
from src.retrieval.embedder import Embedder
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.rerank import CrossEncoderReranker
from src.retrieval.store import SearchIndex

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """One retrieved chunk plus why it was retrieved.

    The per-retriever ranks are kept because they are genuinely useful when
    debugging a bad answer: "dense found it at rank 1, BM25 never saw it" is a
    different problem from "neither retriever found it".

    Attributes:
        chunk: The retrieved chunk.
        score: Final ranking score (fused, or reranker score when reranking).
        dense_rank: 1-indexed rank in the dense list, ``None`` if absent.
        sparse_rank: 1-indexed rank in the BM25 list, ``None`` if absent.
        rerank_score: Cross-encoder score when reranking ran.
        extras: Free-form diagnostics.
    """

    chunk: Chunk
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rerank_score: float | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def retrievers(self) -> str:
        """Human-readable summary of which retrievers found this chunk."""
        found = []
        if self.dense_rank is not None:
            found.append(f"dense #{self.dense_rank}")
        if self.sparse_rank is not None:
            found.append(f"bm25 #{self.sparse_rank}")
        return " + ".join(found) if found else "unranked"


class HybridRetriever:
    """Dense + sparse retrieval fused with RRF, with optional reranking.

    Attributes:
        index: The loaded search index.
        embedder: Embedder used for the query. Must match the one that built
            the index or scores are meaningless.
        top_k: Number of chunks returned to the generator.
        candidates: Size of each retriever's candidate list before fusion.
        rrf_k: RRF damping constant.
        reranker: Optional cross-encoder.
    """

    def __init__(
        self,
        index: SearchIndex,
        embedder: Embedder,
        top_k: int = 6,
        candidates: int = 30,
        rrf_k: int = 60,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        """Wire the retriever together.

        Args:
            index: Loaded search index.
            embedder: Query embedder.
            top_k: Chunks to return.
            candidates: Candidates per retriever before fusion.
            rrf_k: RRF damping constant.
            reranker: Optional cross-encoder reranker.
        """
        self.index = index
        self.embedder = embedder
        self.top_k = top_k
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.reranker = reranker

        if index.manifest.embedder_id != getattr(embedder, "embedder_id", ""):
            logger.warning(
                "index was built with embedder %r but %r is loaded; "
                "dense retrieval will be unreliable",
                index.manifest.embedder_id,
                getattr(embedder, "embedder_id", "?"),
            )

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievalResult]:
        """Retrieve the most relevant chunks for a query.

        Args:
            query: Natural-language question.
            top_k: Override the configured number of results.

        Returns:
            Ranked results, best first. Empty when the query is blank or the
            index holds no chunks.
        """
        query = query.strip()
        limit = top_k or self.top_k
        if not query or len(self.index) == 0:
            return []

        query_vector = self.embedder.encode([query])[0]
        dense_hits = self.index.dense_search(query_vector, top_k=self.candidates)
        sparse_hits = self.index.bm25.search(query, top_k=self.candidates)

        dense_rank = {doc_id: rank for rank, (doc_id, _) in enumerate(dense_hits, start=1)}
        sparse_rank = {doc_id: rank for rank, (doc_id, _) in enumerate(sparse_hits, start=1)}

        fused = reciprocal_rank_fusion(
            [[doc_id for doc_id, _ in dense_hits], [doc_id for doc_id, _ in sparse_hits]],
            k=self.rrf_k,
        )

        # Rerank a wider slice than we return, so the cross-encoder has room to
        # promote something RRF put at rank 8 into the final answer.
        shortlist = fused[: max(limit * 3, limit)] if self.reranker else fused[:limit]

        results = [
            RetrievalResult(
                chunk=self.index.chunks[doc_id],
                score=score,
                dense_rank=dense_rank.get(doc_id),
                sparse_rank=sparse_rank.get(doc_id),
            )
            for doc_id, score in shortlist
        ]

        if self.reranker and results:
            try:
                scores = self.reranker.score(query, [r.chunk.embedding_text for r in results])
                for result, score in zip(results, scores, strict=True):
                    result.rerank_score = score
                    result.score = score
                results.sort(key=lambda r: -(r.rerank_score or 0.0))
            except Exception as exc:  # a reranker failure must not lose the answer
                logger.warning("reranking failed, falling back to RRF order: %s", exc)

        return results[:limit]
