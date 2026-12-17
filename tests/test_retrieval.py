"""Search: tokenisation, hybrid ranking, filters, status handling, hot reload."""

from __future__ import annotations

from datetime import date

from sqlalchemy import update

from src.config import Settings
from src.db.models import Document
from src.retrieval.embedder import HashingEmbedder
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.index import SearchFilters
from src.retrieval.manager import IndexManager
from src.retrieval.text import tokenize


def test_tokenize_keeps_references_and_normalises_amounts() -> None:
    tokens = tokenize("Circular PSP/DIR/PUB/CIR/001/004 sets ₦50,000 and N50,000 limits")
    assert "psp/dir/pub/cir/001/004" in tokens
    assert "001" in tokens and "psp" in tokens
    assert tokens.count("50000") == 2


def test_tokenize_stems_and_drops_stopwords() -> None:
    tokens = tokenize("The regulations shall apply to reporting institutions")
    assert "the" not in tokens and "shall" not in tokens
    assert "regul" in tokens and "report" in tokens


def test_rrf_rewards_agreement() -> None:
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    assert fused[0][0] == 1
    assert {doc for doc, _ in fused} == {1, 2, 3, 4}


def test_search_finds_the_right_clause(index_manager: IndexManager) -> None:
    results = index_manager.search(
        "deadline for a data controller to notify the Commission after becoming aware of a breach"
    )
    assert results
    top = results[0]
    assert "72 hours" in top.chunk.text
    assert top.chunk.issuer == "NDPC"
    assert top.chunk.page_start == 2
    assert top.document.doc_type == "act"


def test_exact_reference_number_matches(index_manager: IndexManager) -> None:
    results = index_manager.search("FPR/DIR/GEN/CIR/07/099")
    assert results[0].chunk.reference == "FPR/DIR/GEN/CIR/07/099"


def test_superseded_edition_ranks_below_current(index_manager: IndexManager) -> None:
    results = index_manager.search("Tier 1 account maximum single deposit")
    titles = [r.chunk.title for r in results]
    current = titles.index("Revised Three-Tiered KYC Requirements")
    old = titles.index("Three-Tiered KYC Requirements (2014)")
    assert current < old
    assert results[old].chunk.status == "superseded"


def test_filters_restrict_issuer_status_and_dates(index_manager: IndexManager) -> None:
    only_cbn = index_manager.search("data breach fine", filters=SearchFilters(issuers=["CBN"]))
    assert all(r.chunk.issuer == "CBN" for r in only_cbn)

    current_only = index_manager.search(
        "Tier 1 account deposit", filters=SearchFilters(include_superseded=False)
    )
    assert all(r.chunk.status != "superseded" for r in current_only)

    recent = index_manager.search(
        "Tier 1 account deposit", filters=SearchFilters(date_from=date(2020, 1, 1))
    )
    assert recent and all(r.chunk.published_date >= "2020-01-01" for r in recent)


def test_per_document_cap(index_manager: IndexManager, settings: Settings) -> None:
    results = index_manager.index.search(
        "account data breach tier deposit commission",
        index_manager.embedder,
        top_k=20,
        max_per_document=1,
    )
    doc_ids = [r.chunk.doc_id for r in results]
    assert len(doc_ids) == len(set(doc_ids))


def test_keyword_only_search_works_without_vectors(index_manager: IndexManager) -> None:
    results = index_manager.index.search("72 hours breach", None, top_k=3)
    assert results and "72 hours" in results[0].chunk.text


def test_index_reloads_when_corpus_changes(
    index_manager: IndexManager, settings: Settings, embedder: HashingEmbedder
) -> None:
    before = index_manager.index
    assert index_manager.reload() is False  # nothing changed
    with index_manager.db.session() as session:
        session.execute(
            update(Document)
            .where(Document.title == "Three-Tiered KYC Requirements (2014)")
            .values(title="Renamed circular")
        )
    index_manager.db.bump_corpus_version()
    assert index_manager.reload() is True
    assert index_manager.index is not before
    assert any(d.title == "Renamed circular" for d in index_manager.index.documents)


def test_empty_query_returns_nothing(index_manager: IndexManager) -> None:
    assert index_manager.search("   ") == []
