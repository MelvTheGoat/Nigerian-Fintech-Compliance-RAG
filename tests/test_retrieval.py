"""Tests for BM25, fusion, the vector store and the hybrid pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.ingest.schema import Chunk
from src.retrieval.bm25 import BM25Index, tokenize
from src.retrieval.embedder import HashingEmbedder
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.pipeline import HybridRetriever
from src.retrieval.rerank import load_reranker
from src.retrieval.store import SearchIndex


# --------------------------------------------------------------------- BM25
def test_tokenize_preserves_clause_numbers() -> None:
    """Clause numbers must survive tokenisation as single tokens."""
    tokens = tokenize("Under s.40 and rule 4.2 the limit is N50,000")
    assert "s.40" in tokens
    assert "4.2" in tokens
    # Stopwords are dropped.
    assert "the" not in tokens


def test_bm25_ranks_the_matching_document_first() -> None:
    """An exact term match must outrank unrelated documents."""
    docs = [
        "Tier 1 accounts have a maximum cumulative balance of N100,000.",
        "The Regulator shall publish an annual report on enforcement.",
        "Penalties for contravention include a fine and licence suspension.",
    ]
    index = BM25Index().fit(docs)
    results = index.search("maximum cumulative balance tier 1", top_k=3)
    assert results
    assert results[0][0] == 0


def test_bm25_returns_nothing_for_unseen_terms() -> None:
    """A query sharing no terms with the corpus scores nothing."""
    index = BM25Index().fit(["alpha beta gamma"])
    assert index.search("zebra quokka") == []


def test_bm25_round_trips_through_json() -> None:
    """Serialisation must preserve ranking behaviour."""
    docs = ["breach notification within 48 hours", "penalties and fines", "tier 1 limits"]
    original = BM25Index().fit(docs)
    restored = BM25Index.from_dict(original.to_dict())
    assert restored.n_docs == original.n_docs
    assert restored.search("breach notification", top_k=3) == original.search(
        "breach notification", top_k=3
    )


def test_bm25_handles_empty_collection() -> None:
    """An empty index must not raise."""
    assert BM25Index().fit([]).search("anything") == []


# ---------------------------------------------------------------------- RRF
def test_rrf_rewards_agreement_between_retrievers() -> None:
    """A document both retrievers rank highly must win."""
    dense = [10, 20, 30]
    sparse = [20, 10, 40]
    fused = reciprocal_rank_fusion([dense, sparse])
    # 20 is ranked 2nd and 1st; 10 is 1st and 2nd - they tie, and the tie breaks
    # on document id for determinism.
    top_ids = [doc for doc, _ in fused[:2]]
    assert set(top_ids) == {10, 20}


def test_rrf_ignores_score_magnitude() -> None:
    """Fusion depends only on rank order, which is the point of RRF."""
    first = reciprocal_rank_fusion([[1, 2, 3], [3, 2, 1]])
    second = reciprocal_rank_fusion([[1, 2, 3], [3, 2, 1]])
    assert first == second
    assert [doc for doc, _ in first][0] in {1, 3}


def test_rrf_is_deterministic_on_ties() -> None:
    """Equal scores must break on document id, not dict ordering."""
    fused = reciprocal_rank_fusion([[5, 3], [3, 5]])
    assert [doc for doc, _ in fused] == [3, 5]


def test_rrf_rejects_mismatched_weights() -> None:
    """A weights/list length mismatch is a programming error."""
    with pytest.raises(ValueError, match="one entry per ranked list"):
        reciprocal_rank_fusion([[1], [2]], weights=[1.0])


def test_rrf_k_flattens_the_curve() -> None:
    """A larger k reduces the gap between adjacent ranks."""
    small = reciprocal_rank_fusion([[1, 2]], k=1)
    large = reciprocal_rank_fusion([[1, 2]], k=1000)
    gap_small = small[0][1] - small[1][1]
    gap_large = large[0][1] - large[1][1]
    assert gap_large < gap_small


# ------------------------------------------------------------------ store
def test_index_save_and_load_round_trip(search_index: SearchIndex, tmp_path: Path) -> None:
    """A saved index must load back identically."""
    destination = tmp_path / "index"
    search_index.save(destination)
    loaded = SearchIndex.load(destination)

    assert len(loaded) == len(search_index)
    assert loaded.manifest.embedder_id == search_index.manifest.embedder_id
    assert loaded.chunks[0].chunk_id == search_index.chunks[0].chunk_id
    assert loaded.chunks[0].text == search_index.chunks[0].text
    np.testing.assert_allclose(loaded.vectors, search_index.vectors, rtol=1e-6)


def test_load_missing_index_names_the_fix(tmp_path: Path) -> None:
    """The error must tell the user to run build_index.py."""
    with pytest.raises(FileNotFoundError, match="build_index.py"):
        SearchIndex.load(tmp_path / "nope")


def test_index_rejects_mismatched_components(search_index: SearchIndex) -> None:
    """Chunks and vectors must agree in length."""
    with pytest.raises(ValueError, match="inconsistent"):
        SearchIndex(
            chunks=search_index.chunks[:-1],
            vectors=search_index.vectors,
            bm25=search_index.bm25,
            manifest=search_index.manifest,
        )


def test_dense_search_returns_sorted_scores(
    search_index: SearchIndex, embedder: HashingEmbedder
) -> None:
    """Dense results must come back in descending similarity order."""
    query = embedder.encode(["breach notification deadline"])[0]
    results = search_index.dense_search(query, top_k=5)
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


# --------------------------------------------------------------- pipeline
def test_retriever_finds_the_right_clause(retriever: HybridRetriever) -> None:
    """A question must retrieve the section that answers it."""
    results = retriever.retrieve("How quickly must a breach be notified?")
    assert results
    assert results[0].chunk.section_number == "12"
    assert "48 hours" in results[0].chunk.text


def test_retriever_finds_tier_limits(retriever: HybridRetriever) -> None:
    """Numeric threshold questions must reach the right tier section."""
    results = retriever.retrieve("maximum cumulative balance for a Tier 1 account")
    assert results[0].chunk.doc_id == "test-circular"
    assert results[0].chunk.section_number == "3"


def test_retriever_reports_which_retrievers_fired(retriever: HybridRetriever) -> None:
    """Diagnostics must record per-retriever ranks."""
    results = retriever.retrieve("breach notification")
    top = results[0]
    assert top.dense_rank is not None or top.sparse_rank is not None
    assert "dense" in top.retrievers or "bm25" in top.retrievers


def test_retriever_respects_top_k(retriever: HybridRetriever) -> None:
    """top_k must cap the number of results."""
    assert len(retriever.retrieve("account", top_k=2)) <= 2


def test_retriever_handles_blank_query(retriever: HybridRetriever) -> None:
    """A blank query returns nothing rather than raising."""
    assert retriever.retrieve("   ") == []


def test_retriever_survives_a_broken_reranker(
    search_index: SearchIndex, embedder: HashingEmbedder
) -> None:
    """A reranker failure must degrade to RRF order, not lose the answer."""

    class ExplodingReranker:
        def score(self, query: str, passages: list[str], batch_size: int = 8) -> list[float]:
            raise RuntimeError("cross-encoder unavailable")

    retriever = HybridRetriever(
        index=search_index,
        embedder=embedder,
        top_k=3,
        reranker=ExplodingReranker(),  # type: ignore[arg-type]
    )
    results = retriever.retrieve("breach notification deadline")
    assert results
    assert results[0].chunk.section_number == "12"


def test_load_reranker_returns_none_when_disabled(tmp_path: Path) -> None:
    """The flag off means no reranker, with no attempt to load one."""
    assert load_reranker(enabled=False, model_name="whatever", cache_dir=tmp_path) is None


def test_load_reranker_returns_none_when_weights_absent(tmp_path: Path) -> None:
    """Enabled but unavailable must degrade gracefully, not crash the app."""
    assert load_reranker(enabled=True, model_name="missing/model", cache_dir=tmp_path) is None


# -------------------------------------------------------------- embedder
def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    """The offline embedder must be stable across instances and unit-norm."""
    first = HashingEmbedder().encode(["breach notification"])
    second = HashingEmbedder().encode(["breach notification"])
    np.testing.assert_allclose(first, second)
    np.testing.assert_allclose(np.linalg.norm(first, axis=1), [1.0], rtol=1e-5)


def test_hashing_embedder_handles_empty_input() -> None:
    """Encoding nothing returns an empty matrix of the right shape."""
    out = HashingEmbedder().encode([])
    assert out.shape == (0, 384)


def test_embedding_text_prefixes_title_and_section() -> None:
    """The enriched text must supply topical words the clause itself lacks."""
    chunk = Chunk(
        chunk_id="d::0",
        doc_id="d",
        text="shall not exceed N50,000.",
        title="Tiered KYC",
        section="3. Tier 1 accounts",
    )
    assert chunk.embedding_text.startswith("Tiered KYC — 3. Tier 1 accounts")
    assert "N50,000" in chunk.embedding_text
