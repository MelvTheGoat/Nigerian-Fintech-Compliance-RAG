"""Hybrid retrieval: sparse BM25 + dense vectors fused with RRF."""

from src.retrieval.embedder import Embedder, HashingEmbedder, OnnxEmbedder, get_embedder
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.pipeline import HybridRetriever, RetrievalResult
from src.retrieval.store import SearchIndex

__all__ = [
    "Embedder",
    "HashingEmbedder",
    "HybridRetriever",
    "OnnxEmbedder",
    "RetrievalResult",
    "SearchIndex",
    "get_embedder",
    "reciprocal_rank_fusion",
]
