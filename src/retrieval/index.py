"""The in-memory search index, loaded from the database.

The database is the source of truth; this is a read-optimised copy of it:

* a matrix of unit-norm passage vectors for semantic search,
* a BM25 index over the same passages for exact terms, figures and reference
  numbers,
* per-document metadata used for filters and citations.

A search fuses the two candidate lists with Reciprocal Rank Fusion, removes
duplicate passages (the CBN often posts one circular under several links),
lets a cross-encoder put the shortlist in order, demotes superseded documents
and exposure drafts, and marks down a document's further passages once it has
contributed a few, so an answer can draw on several instruments.

At roughly 60,000 passages the whole index is a few hundred megabytes and a
search takes tens of milliseconds before reranking; the cross-encoder
dominates latency.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import bm25s
import numpy as np
from sqlalchemy import select

from src.db.models import Chunk as ChunkRow
from src.db.models import Document, effective_status
from src.db.session import Database
from src.ingest.schema import Chunk
from src.retrieval.embedder import Embedder
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.rerank import Reranker
from src.retrieval.text import tokenize
from src.retrieval.wording import WORDING_WEIGHT, regulator_wording

logger = logging.getLogger(__name__)

#: Rank penalties applied after relevance scoring. A superseded instrument is
#: still returned (people ask about the old rules) but loses ties to the one
#: in force; an exposure draft is not yet binding.
STATUS_PENALTY = {"superseded": 2.0, "exposure_draft": 1.0, "delisted": 0.5}
#: The same penalties as multipliers, for fused scores when no reranker runs.
STATUS_FACTOR = {"superseded": 0.75, "exposure_draft": 0.85, "delisted": 0.95}

#: Mark-down for each passage a document has beyond the preferred number: off
#: the reranker's score, or as a multiplier of the fused score without one.
_CROWDING_PENALTY = 2.0
_CROWDING_FACTOR = 0.8
#: Passages an answer is written from when the reranker failed: the right one
#: is then less often near the top.
_UNRANKED_TOP_K = 24

#: A passage ending like this was cut in the middle of a list or a sentence
#: whose substance is in the next one.
_UNFINISHED_CLAUSE = re.compile(r"(?::|;(?:\s*(?:and|or))?)\s*$", re.IGNORECASE)
#: Passages followed on from one result, and added to one search in total.
_MAX_CONTINUATION_HOPS = 2
_MAX_CONTINUATIONS = 4


@dataclass(frozen=True)
class DocumentInfo:
    """Citation and filter metadata for one indexed document."""

    id: str
    source: str
    issuer: str
    title: str
    url: str
    reference: str
    category: str
    doc_type: str
    published_date: date | None
    status: str
    status_note: str
    listed: bool
    n_chunks: int
    superseded_by: str = ""

    @property
    def effective_status(self) -> str:
        """Status used for ranking and shown with citations."""
        return effective_status(self.status, self.doc_type, self.listed, self.superseded_by)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready summary."""
        return {
            "id": self.id,
            "source": self.source,
            "issuer": self.issuer,
            "title": self.title,
            "url": self.url,
            "reference": self.reference,
            "category": self.category,
            "doc_type": self.doc_type,
            "published_date": self.published_date.isoformat() if self.published_date else None,
            "status": self.effective_status,
            "status_note": self.status_note,
            "superseded_by": self.superseded_by or None,
        }


@dataclass
class SearchFilters:
    """Restrictions applied before ranking.

    Attributes:
        issuers: Only these regulators (``CBN``, ``NDPC``).
        doc_types: Only these instrument types.
        categories: Only these subject areas.
        document_ids: Only these documents.
        date_from: Published on or after this date.
        date_to: Published on or before this date.
        include_superseded: Return superseded instruments at all.
        include_drafts: Return exposure drafts at all.
    """

    issuers: list[str] = field(default_factory=list)
    doc_types: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    document_ids: list[str] = field(default_factory=list)
    date_from: date | None = None
    date_to: date | None = None
    include_superseded: bool = True
    include_drafts: bool = True

    def is_empty(self) -> bool:
        """True when nothing is filtered out."""
        return not (
            self.issuers
            or self.doc_types
            or self.categories
            or self.document_ids
            or self.date_from
            or self.date_to
            or not self.include_superseded
            or not self.include_drafts
        )


@dataclass
class RetrievedPassage:
    """One search result.

    Attributes:
        chunk: The passage and its citation metadata.
        score: Final ranking score.
        dense_rank: Rank in the semantic list, ``None`` if absent.
        sparse_rank: Rank in the keyword list, ``None`` if absent.
        rerank_score: Cross-encoder score, when reranking ran.
        document: The owning document.
    """

    chunk: Chunk
    score: float
    document: DocumentInfo
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rerank_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready result."""
        return {
            "chunk_id": self.chunk.chunk_id,
            "text": self.chunk.text,
            "section": self.chunk.section,
            "section_number": self.chunk.section_number,
            "page_start": self.chunk.page_start,
            "page_end": self.chunk.page_end,
            "pages": self.chunk.pages_label,
            "score": round(self.score, 4),
            "document": self.document.to_dict(),
        }


def _text_key(text: str) -> int:
    normalised = " ".join(text.lower().split())
    return int.from_bytes(hashlib.blake2b(normalised.encode(), digest_size=8).digest(), "big")


class CorpusIndex:
    """A searchable snapshot of the corpus."""

    def __init__(
        self,
        version: int,
        embedder_id: str,
        documents: list[DocumentInfo],
        chunk_ids: Sequence[str],
        doc_index: np.ndarray,
        ordinals: np.ndarray,
        sections: Sequence[str],
        section_numbers: Sequence[str],
        page_starts: np.ndarray,
        page_ends: np.ndarray,
        texts: Sequence[str],
        vectors: np.ndarray,
        has_vector: np.ndarray,
        text_keys: np.ndarray | None = None,
        bm25: bm25s.BM25 | None = None,
    ) -> None:
        """Build the keyword index over already-loaded passages.

        Use :meth:`load` to build one from the database, or
        :func:`src.retrieval.storage.open_index` to open a saved one, which
        passes ``text_keys`` and ``bm25`` so that nothing is computed again.
        """
        self.version = version
        self.embedder_id = embedder_id
        self.documents = documents
        self.chunk_ids = chunk_ids
        self.doc_index = doc_index
        self.ordinals = ordinals
        self.sections = sections
        self.section_numbers = section_numbers
        self.page_starts = page_starts
        self.page_ends = page_ends
        self.texts = texts
        self.vectors = vectors
        self.has_vector = has_vector
        self.loaded_at = time.time()

        self._doc_position = {doc.id: i for i, doc in enumerate(documents)}
        if text_keys is None:
            text_keys = np.array([_text_key(t) for t in texts], dtype=np.uint64)
        self.text_keys = text_keys
        if bm25 is None:
            bm25 = bm25s.BM25()
            if texts:
                bm25.index(
                    [tokenize(self.embedding_text(i)) for i in range(len(texts))],
                    show_progress=False,
                )
        self.bm25 = bm25
        self._vocab: dict[str, int] = bm25.vocab_dict if texts else {}

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, db: Database, embedder_id: str) -> CorpusIndex:
        """Load every indexed passage from the database.

        Passages without a vector from ``embedder_id`` (still being embedded,
        or embedded by a different model) are searchable by keyword only.
        """
        started = time.perf_counter()
        version = db.corpus_version()
        with db.session() as session:
            doc_rows = session.execute(
                select(Document).where(Document.n_chunks > 0).order_by(Document.id)
            ).scalars()
            documents = [
                DocumentInfo(
                    id=d.id,
                    source=d.source,
                    issuer=d.issuer,
                    title=d.title,
                    url=d.url,
                    reference=d.reference,
                    category=d.category,
                    doc_type=d.doc_type,
                    published_date=d.published_date,
                    status=d.status,
                    status_note=d.effective_note,
                    listed=bool(d.listed),
                    superseded_by=d.superseded_by,
                    n_chunks=d.n_chunks,
                )
                for d in doc_rows
            ]
            position = {doc.id: i for i, doc in enumerate(documents)}

            chunk_ids: list[str] = []
            doc_index: list[int] = []
            ordinals: list[int] = []
            sections: list[str] = []
            numbers: list[str] = []
            starts: list[int] = []
            ends: list[int] = []
            texts: list[str] = []
            blobs: list[bytes | None] = []
            stmt = select(
                ChunkRow.id,
                ChunkRow.document_id,
                ChunkRow.ordinal,
                ChunkRow.section,
                ChunkRow.section_number,
                ChunkRow.page_start,
                ChunkRow.page_end,
                ChunkRow.text,
                ChunkRow.embedding,
                ChunkRow.embedder_id,
            ).order_by(ChunkRow.document_id, ChunkRow.ordinal)
            for row in session.execute(stmt).yield_per(5000):
                pos = position.get(row.document_id)
                if pos is None:
                    continue
                chunk_ids.append(row.id)
                doc_index.append(pos)
                ordinals.append(row.ordinal)
                sections.append(row.section)
                numbers.append(row.section_number)
                starts.append(row.page_start)
                ends.append(row.page_end)
                texts.append(row.text)
                blobs.append(row.embedding if row.embedder_id == embedder_id else None)

        dim = next((len(b) // 4 for b in blobs if b), 0)
        vectors = np.zeros((len(blobs), dim), dtype=np.float32)
        has_vector = np.zeros(len(blobs), dtype=bool)
        for i, blob in enumerate(blobs):
            if blob and len(blob) == dim * 4:
                vectors[i] = np.frombuffer(blob, dtype=np.float32)
                has_vector[i] = True

        index = cls(
            version=version,
            embedder_id=embedder_id,
            documents=documents,
            chunk_ids=chunk_ids,
            doc_index=np.array(doc_index, dtype=np.int32),
            ordinals=np.array(ordinals, dtype=np.int32),
            sections=sections,
            section_numbers=numbers,
            page_starts=np.array(starts, dtype=np.int32),
            page_ends=np.array(ends, dtype=np.int32),
            texts=texts,
            vectors=vectors,
            has_vector=has_vector,
        )
        logger.info(
            "index v%d loaded: %d documents, %d passages (%d with vectors) in %.1fs",
            version,
            len(documents),
            len(texts),
            int(has_vector.sum()),
            time.perf_counter() - started,
        )
        return index

    # ------------------------------------------------------------- accessors
    def __len__(self) -> int:
        return len(self.texts)

    @property
    def n_vectors(self) -> int:
        """Passages searchable semantically."""
        return int(self.has_vector.sum())

    def document(self, doc_id: str) -> DocumentInfo | None:
        """Metadata for one document."""
        pos = self._doc_position.get(doc_id)
        return self.documents[pos] if pos is not None else None

    def embedding_text(self, i: int) -> str:
        """The text the retrievers and reranker see for passage ``i``."""
        doc = self.documents[self.doc_index[i]]
        head = " — ".join(p for p in (doc.issuer, doc.title, self.sections[i]) if p)
        return f"{head}\n{self.texts[i]}"

    def chunk(self, i: int) -> Chunk:
        """Passage ``i`` as a :class:`Chunk` with its document's metadata."""
        doc = self.documents[self.doc_index[i]]
        return Chunk(
            chunk_id=self.chunk_ids[i],
            doc_id=doc.id,
            text=self.texts[i],
            title=doc.title,
            section=self.sections[i],
            section_number=self.section_numbers[i],
            page_start=int(self.page_starts[i]),
            page_end=int(self.page_ends[i]),
            issuer=doc.issuer,
            published_date=doc.published_date.isoformat() if doc.published_date else "",
            reference=doc.reference,
            source_url=doc.url,
            doc_type=doc.doc_type,
            category=doc.category,
            status=doc.effective_status,
            status_note=doc.status_note,
            ordinal=int(self.ordinals[i]),
        )

    # ---------------------------------------------------------------- search
    def _mask(self, filters: SearchFilters | None) -> np.ndarray | None:
        if filters is None or filters.is_empty():
            return None
        issuers = {x.upper() for x in filters.issuers}
        doc_types = set(filters.doc_types)
        categories = {x.lower() for x in filters.categories}
        doc_ids = set(filters.document_ids)
        allowed = np.zeros(len(self.documents), dtype=bool)
        for pos, doc in enumerate(self.documents):
            status = doc.effective_status
            if issuers and doc.issuer.upper() not in issuers:
                continue
            if doc_types and doc.doc_type not in doc_types:
                continue
            if categories and doc.category.lower() not in categories:
                continue
            if doc_ids and doc.id not in doc_ids:
                continue
            published = doc.published_date
            if filters.date_from and (not published or published < filters.date_from):
                continue
            if filters.date_to and (not published or published > filters.date_to):
                continue
            if not filters.include_superseded and status == "superseded":
                continue
            if not filters.include_drafts and status == "exposure_draft":
                continue
            allowed[pos] = True
        return allowed[self.doc_index]

    def dense_candidates(
        self, query_vector: np.ndarray, limit: int, mask: np.ndarray | None
    ) -> list[int]:
        """Passage indices closest to the query vector, best first."""
        if not self.n_vectors or self.vectors.shape[1] != query_vector.shape[0]:
            return []
        scores = self.vectors @ query_vector.astype(np.float32)
        usable = self.has_vector if mask is None else (self.has_vector & mask)
        scores = np.where(usable, scores, -np.inf)
        n = int(usable.sum())
        if n == 0:
            return []
        k = min(limit, n)
        top = np.argpartition(-scores, k - 1)[:k]
        return [int(i) for i in top[np.argsort(-scores[top], kind="stable")]]

    def sparse_candidates(self, query: str, limit: int, mask: np.ndarray | None) -> list[int]:
        """Passage indices with the best BM25 scores, best first."""
        tokens = [t for t in tokenize(query) if t in self._vocab]
        if not tokens or not self.texts:
            return []
        scores = np.asarray(self.bm25.get_scores(tokens), dtype=np.float32)
        if mask is not None:
            scores = np.where(mask, scores, 0.0)
        positive = int((scores > 0).sum())
        if positive == 0:
            return []
        k = min(limit, positive)
        top = np.argpartition(-scores, k - 1)[:k]
        return [int(i) for i in top[np.argsort(-scores[top], kind="stable")]]

    def search(
        self,
        query: str,
        embedder: Embedder | None,
        *,
        top_k: int = 8,
        filters: SearchFilters | None = None,
        candidates: int = 60,
        reranker: Reranker | None = None,
        rerank_candidates: int = 30,
        rrf_k: int = 60,
        max_per_document: int = 3,
        complete_clauses: bool = False,
    ) -> list[RetrievedPassage]:
        """Find the passages that best answer ``query``.

        Args:
            query: The question or search terms.
            embedder: Query embedder (must match :attr:`embedder_id`); ``None``
                for keyword-only search.
            top_k: Passages to return.
            filters: Restrictions applied before ranking.
            candidates: Candidates taken from each retriever.
            reranker: Cross-encoder for the final ordering, if any.
            rerank_candidates: How many fused candidates the reranker sees.
            rrf_k: Rank-fusion damping constant.
            max_per_document: Passages one document may take before its further
                ones are marked down in favour of others (0 = no limit).
            complete_clauses: The results are to be answered from. Also return
                the passage that follows one ending mid-clause ("... where:"),
                in addition to ``top_k``, and more passages if ranking fails.

        Returns:
            Results, best first.
        """
        query = query.strip()
        if not query or not self.texts:
            return []
        mask = self._mask(filters)

        if embedder is not None and self.n_vectors and embedder.embedder_id != self.embedder_id:
            logger.warning(
                "query embedder %s does not match index %s", embedder.embedder_id, self.embedder_id
            )
            embedder = None

        def retrieve(text: str) -> tuple[list[int], list[int]]:
            dense: list[int] = []
            if embedder is not None and self.n_vectors:
                dense = self.dense_candidates(embedder.encode_query(text), candidates, mask)
            return dense, self.sparse_candidates(text, candidates, mask)

        dense, sparse = retrieve(query)
        dense_rank = {idx: r for r, idx in enumerate(dense, start=1)}
        sparse_rank = {idx: r for r, idx in enumerate(sparse, start=1)}
        rankings, weights = [dense, sparse], [1.0, 1.0]
        wording = regulator_wording(query)
        if wording:  # look for the regulators' own terms as well
            rankings += retrieve(wording)
            weights += [WORDING_WEIGHT] * 2
        fused = reciprocal_rank_fusion(rankings, k=rrf_k, weights=weights)

        # Drop exact duplicates (same text under another link) and keep a
        # generous but bounded number per document for the reranker.
        shortlist: list[tuple[int, float]] = []
        seen_text: set[int] = set()
        per_doc: dict[int, int] = {}
        pool = rerank_candidates if reranker is not None else max(top_k * 3, top_k)
        if filters is not None and filters.document_ids:
            max_per_document = 0  # the reader chose the documents
        pre_cap = max_per_document * 4 if max_per_document else 0
        for idx, score in fused:
            key = int(self.text_keys[idx])
            if key in seen_text:
                continue
            doc = int(self.doc_index[idx])
            if pre_cap and per_doc.get(doc, 0) >= pre_cap:
                continue
            seen_text.add(key)
            per_doc[doc] = per_doc.get(doc, 0) + 1
            shortlist.append((idx, score))
            if len(shortlist) >= pool:
                break

        results: list[tuple[int, float, float | None]] = []
        reranked = False
        if reranker is not None and shortlist:
            try:
                scores = reranker.score(query, [self.embedding_text(i) for i, _ in shortlist])
                for (idx, _), raw in zip(shortlist, scores, strict=True):
                    status = self.documents[self.doc_index[idx]].effective_status
                    results.append((idx, raw - STATUS_PENALTY.get(status, 0.0), raw))
                reranked = True
            except Exception as exc:  # a reranker failure must not lose the answer
                logger.warning("reranking failed, using fused order: %s", exc)
                results = []
                if complete_clauses:  # to be answered from, not listed
                    top_k = max(top_k, _UNRANKED_TOP_K)
        if not reranked:
            for idx, fused_score in shortlist:
                status = self.documents[self.doc_index[idx]].effective_status
                results.append((idx, fused_score * STATUS_FACTOR.get(status, 1.0), None))
        results.sort(key=lambda r: -r[1])

        # Prefer a spread of documents, but not at any price: each passage past
        # the limit is marked down, so it still beats an irrelevant one from
        # elsewhere. A question about one regulation is answered from it.
        adjusted: list[tuple[float, tuple[int, float, float | None]]] = []
        taken: dict[int, int] = {}
        for result in results:
            doc = int(self.doc_index[result[0]])
            taken[doc] = taken.get(doc, 0) + 1
            excess = max(0, taken[doc] - max_per_document) if max_per_document else 0
            if reranked:
                rank = result[1] - _CROWDING_PENALTY * excess
            else:
                rank = result[1] * _CROWDING_FACTOR**excess
            adjusted.append((rank, result))
        adjusted.sort(key=lambda item: -item[0])
        selected = [result for _, result in adjusted[:top_k]]
        selected.sort(key=lambda r: -r[1])
        if complete_clauses:
            selected = self._with_continuations(selected)

        return [
            RetrievedPassage(
                chunk=self.chunk(idx),
                score=float(final_score),
                document=self.documents[self.doc_index[idx]],
                dense_rank=dense_rank.get(idx),
                sparse_rank=sparse_rank.get(idx),
                rerank_score=model_score,
            )
            for idx, final_score, model_score in selected
        ]

    def _with_continuations(
        self, selected: list[tuple[int, float, float | None]]
    ) -> list[tuple[int, float, float | None]]:
        """Follow each passage that stops mid-clause with the text it leads into.

        "A stablecoin shall be designated as systemic where:" is a perfect match
        for the question and useless without the list on the next page, which on
        its own mentions neither word and so is rarely found by searching.
        """
        present = {idx for idx, _, _ in selected}
        completed: list[tuple[int, float, float | None]] = []
        added = 0
        for idx, score, model_score in selected:
            completed.append((idx, score, model_score))
            current = idx
            for _hop in range(_MAX_CONTINUATION_HOPS):
                following = current + 1
                if (
                    added >= _MAX_CONTINUATIONS
                    or following >= len(self.texts)
                    or self.doc_index[following] != self.doc_index[idx]
                    or following in present
                    or not _UNFINISHED_CLAUSE.search(self.texts[current])
                ):
                    break
                completed.append((following, score, None))
                present.add(following)
                added += 1
                current = following
        return completed
