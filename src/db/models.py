"""Relational schema: the system of record for the corpus.

The database holds everything that must survive a restart and be shared between
the API and the sync worker: the document catalogue with its provenance, the
chunk text and embeddings, the change log, sync history and user feedback.

The search index the API queries is an in-memory projection of the ``chunks``
table, rebuilt whenever ``corpus_version`` moves (see
:mod:`src.retrieval.index`). Embeddings are stored as raw float32 bytes so the
schema runs unchanged on SQLite (local, single node) and PostgreSQL
(production, many replicas).
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    """Timezone-aware current time in UTC."""
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base for every table."""

    type_annotation_map = {dict[str, Any]: JSON, list[str]: JSON}


class Document(Base):
    """One official publication, as discovered on a regulator's website.

    ``status`` describes the instrument itself (in force, exposure draft,
    superseded); ``fetch_status`` describes our copy of it.
    """

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    source: Mapped[str] = mapped_column(String(20), index=True)
    issuer: Mapped[str] = mapped_column(String(20), index=True)
    title: Mapped[str] = mapped_column(Text)
    url: Mapped[str] = mapped_column(Text, unique=True)
    reference: Mapped[str] = mapped_column(String(200), default="")
    category: Mapped[str] = mapped_column(String(80), default="", index=True)
    doc_type: Mapped[str] = mapped_column(String(40), default="", index=True)
    published_date: Mapped[date | None] = mapped_column(Date, nullable=True, index=True)
    keywords: Mapped[str] = mapped_column(Text, default="")
    feeds: Mapped[list[str]] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(20), default="active", index=True)
    status_note: Mapped[str] = mapped_column(Text, default="")
    media_type: Mapped[str] = mapped_column(String(20), default="pdf")
    version_hint: Mapped[str] = mapped_column(String(120), default="")

    # Our copy of the document.
    fetch_status: Mapped[str] = mapped_column(String(20), default="pending", index=True)
    fetch_error: Mapped[str] = mapped_column(Text, default="")
    fetch_attempts: Mapped[int] = mapped_column(Integer, default=0)
    content_sha256: Mapped[str] = mapped_column(String(64), default="")
    content_bytes: Mapped[int] = mapped_column(Integer, default=0)
    etag: Mapped[str] = mapped_column(String(200), default="")
    last_modified: Mapped[str] = mapped_column(String(100), default="")
    local_path: Mapped[str] = mapped_column(Text, default="")
    n_pages: Mapped[int] = mapped_column(Integer, default=0)
    text_chars: Mapped[int] = mapped_column(Integer, default=0)
    extraction: Mapped[str] = mapped_column(String(20), default="")
    extractor_version: Mapped[int] = mapped_column(Integer, default=0)
    n_chunks: Mapped[int] = mapped_column(Integer, default=0)
    revision: Mapped[int] = mapped_column(Integer, default=0)
    listed: Mapped[bool] = mapped_column(default=True)

    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    fetched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # Last download attempt, successful or not; drives the periodic re-check.
    checked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )

    def to_summary(self) -> dict[str, Any]:
        """Public, JSON-ready description of the document."""
        return {
            "id": self.id,
            "issuer": self.issuer,
            "title": self.title,
            "reference": self.reference,
            "category": self.category,
            "doc_type": self.doc_type,
            "status": self.status,
            "status_note": self.status_note,
            "published_date": self.published_date.isoformat() if self.published_date else None,
            "url": self.url,
            "n_pages": self.n_pages,
            "n_chunks": self.n_chunks,
            "extraction": self.extraction,
            "fetch_status": self.fetch_status,
            "content_sha256": self.content_sha256,
            "first_seen_at": self.first_seen_at.isoformat() if self.first_seen_at else None,
            "indexed_at": self.indexed_at.isoformat() if self.indexed_at else None,
        }


class Chunk(Base):
    """A retrievable passage of a document, with its embedding."""

    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    ordinal: Mapped[int] = mapped_column(Integer)
    section: Mapped[str] = mapped_column(Text, default="")
    section_number: Mapped[str] = mapped_column(String(40), default="")
    page_start: Mapped[int] = mapped_column(Integer, default=1)
    page_end: Mapped[int] = mapped_column(Integer, default=1)
    text: Mapped[str] = mapped_column(Text)
    token_estimate: Mapped[int] = mapped_column(Integer, default=0)
    embedding: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    embedder_id: Mapped[str] = mapped_column(String(120), default="")

    document: Mapped[Document] = relationship(back_populates="chunks")


class CorpusEvent(Base):
    """Change log entry: what changed in the corpus, and when."""

    __tablename__ = "corpus_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    kind: Mapped[str] = mapped_column(String(30), index=True)
    document_id: Mapped[str] = mapped_column(String(80), default="", index=True)
    issuer: Mapped[str] = mapped_column(String(20), default="")
    title: Mapped[str] = mapped_column(Text, default="")
    detail: Mapped[str] = mapped_column(Text, default="")
    sync_run_id: Mapped[int | None] = mapped_column(Integer, nullable=True)


class SyncRun(Base):
    """One execution of the update pipeline."""

    __tablename__ = "sync_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    heartbeat_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    status: Mapped[str] = mapped_column(String(20), default="running", index=True)
    trigger: Mapped[str] = mapped_column(String(20), default="manual")
    sources: Mapped[list[str]] = mapped_column(JSON, default=list)
    stats: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error: Mapped[str] = mapped_column(Text, default="")

    def to_summary(self) -> dict[str, Any]:
        """Public, JSON-ready description of the run."""
        return {
            "id": self.id,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "status": self.status,
            "trigger": self.trigger,
            "sources": self.sources,
            "stats": self.stats,
            "error": self.error,
        }


class Feedback(Base):
    """A rating left on an answer."""

    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text, default="")
    rating: Mapped[str] = mapped_column(String(10))
    comment: Mapped[str] = mapped_column(Text, default="")
    sources: Mapped[list[str]] = mapped_column(JSON, default=list)
    meta: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class KeyValue(Base):
    """Small key/value store; holds ``corpus_version``."""

    __tablename__ = "kv"

    key: Mapped[str] = mapped_column(String(80), primary_key=True)
    value: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


Index("ix_documents_issuer_date", Document.issuer, Document.published_date)
Index("ix_chunks_document_ordinal", Chunk.document_id, Chunk.ordinal)
