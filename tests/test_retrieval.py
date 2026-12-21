"""Search: tokenisation, hybrid ranking, filters, status handling, hot reload."""

from __future__ import annotations

from datetime import date

import numpy as np
from sqlalchemy import update

from src.config import Settings
from src.db.models import Document
from src.retrieval.embedder import HashingEmbedder
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.index import CorpusIndex, DocumentInfo, RetrievedPassage, SearchFilters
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


def _index_of(*documents: list[str]) -> CorpusIndex:
    """A keyword-only index over the given documents' passages."""
    infos = [
        DocumentInfo(
            id=f"doc{n}",
            source="cbn",
            issuer="CBN",
            title=f"Regulations {n}",
            url=f"https://example.test/{n}.pdf",
            reference="",
            category="",
            doc_type="regulation",
            published_date=None,
            status="in_force",
            status_note="",
            listed=True,
            n_chunks=len(texts),
        )
        for n, texts in enumerate(documents)
    ]
    texts = [text for document in documents for text in document]
    owner = [n for n, document in enumerate(documents) for _ in document]
    ordinals = [i for document in documents for i in range(len(document))]
    size = len(texts)
    return CorpusIndex(
        version=1,
        embedder_id="none",
        documents=infos,
        chunk_ids=[f"doc{n}::{i:04d}" for n, i in zip(owner, ordinals, strict=True)],
        doc_index=np.array(owner, dtype=np.int32),
        ordinals=np.array(ordinals, dtype=np.int32),
        sections=[""] * size,
        section_numbers=[""] * size,
        page_starts=np.array([i + 1 for i in ordinals], dtype=np.int32),
        page_ends=np.array([i + 1 for i in ordinals], dtype=np.int32),
        texts=texts,
        vectors=np.zeros((size, 0), dtype=np.float32),
        has_vector=np.zeros(size, dtype=bool),
    )


def _ids(results: list[RetrievedPassage]) -> list[str]:
    return [r.chunk.chunk_id for r in results]


def test_one_document_does_not_crowd_out_others() -> None:
    index = _index_of(
        [f"Stablecoin reserve rule number {word}." for word in ("one", "two", "three", "four")],
        ["A circular that mentions a stablecoin reserve once, among many other matters."],
    )
    results = index.search("stablecoin reserve rule", None, top_k=3, max_per_document=2)
    assert len(results) == 3
    assert [r.chunk.doc_id for r in results].count("doc0") == 2
    assert "doc1::0000" in _ids(results)


def test_unused_slots_go_to_the_document_that_has_the_answer() -> None:
    index = _index_of(
        [f"Stablecoin reserve rule number {word}." for word in ("one", "two", "three", "four")],
        ["Agents must display their fees."],
    )
    results = index.search("stablecoin reserve rule", None, top_k=4, max_per_document=2)
    assert sorted(_ids(results)) == [f"doc0::{i:04d}" for i in range(4)]
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


class _FixedReranker:
    """Scores a passage by the number written in it."""

    model_name = "fixed"

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [float(p.rsplit("score ", 1)[1]) for p in passages]


def test_a_relevant_clause_beats_filler_from_other_documents() -> None:
    index = _index_of(
        [f"Systemic stablecoin rule score {n}" for n in (6, 5, 4, 3)],
        ["Systemic risk in stablecoin markets score 2.5"],
        ["A stablecoin mentioned in passing, systemic score -7"],
    )
    results = index.search(
        "systemic stablecoin",
        None,
        top_k=5,
        max_per_document=2,
        reranker=_FixedReranker(),
    )
    assert _ids(results) == ["doc0::0000", "doc0::0001", "doc0::0002", "doc0::0003", "doc1::0000"]
    three = index.search(
        "systemic stablecoin", None, top_k=3, max_per_document=2, reranker=_FixedReranker()
    )
    assert _ids(three) == ["doc0::0000", "doc0::0001", "doc1::0000"]  # a close rival still gets in


def test_asking_within_one_document_uses_all_of_it() -> None:
    index = _index_of([f"Stablecoin rule number {n}." for n in range(20)], ["Stablecoin news."])
    within = SearchFilters(document_ids=["doc0"])
    results = index.search("stablecoin rule", None, top_k=15, max_per_document=1, filters=within)
    assert len(results) == 15


def test_a_clause_cut_before_its_list_is_completed() -> None:
    index = _index_of(
        [
            "Licence categories are set out in Section 6.",
            "A stablecoin shall be designated as systemic where:",
            "a) its circulating supply exceeds N500 billion; or",
            "b) more than five million persons hold it.",
            "Issuers shall publish their fees.",
        ],
        ["a) an unrelated list in the next document."],
    )
    query = "when is a stablecoin designated systemic"
    assert _ids(index.search(query, None, top_k=1)) == ["doc0::0001"]
    completed = index.search(query, None, top_k=1, complete_clauses=True)
    assert _ids(completed) == ["doc0::0001", "doc0::0002", "doc0::0003"]
    assert completed[1].chunk.page_start == 3  # cited to its own page


def test_continuation_stays_inside_the_document_and_is_not_repeated() -> None:
    index = _index_of(
        ["Stablecoin issuers shall comply with the following:"],
        ["Stablecoin issuers shall keep:", "a) stablecoin reserves for all issuers."],
    )
    results = index.search("stablecoin issuers", None, top_k=5, complete_clauses=True)
    assert sorted(_ids(results)) == ["doc0::0000", "doc1::0000", "doc1::0001"]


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
