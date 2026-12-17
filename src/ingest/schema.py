"""Data structures shared by ingestion, indexing and retrieval.

Citations are the product, so the metadata carried on a :class:`Chunk` is
load-bearing: if the title, section, page or date are wrong here, every answer
downstream cites the wrong place.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class Section:
    """A contiguous run of text that shares one heading in the source document.

    Attributes:
        heading: Heading text, e.g. ``"Article 12 - Data Protection Officer"``.
            Empty for text before the first heading.
        text: Body text belonging to the heading.
        page_start: 1-indexed page where the section begins.
        page_end: 1-indexed page where the section ends.
        level: 0 for Parts/Chapters, 1 for Sections/Articles, 2 for clauses.
        number: Clause number when the parser found one (``"40"``, ``"5.2"``).
    """

    heading: str
    text: str
    page_start: int
    page_end: int
    level: int = 1
    number: str = ""

    @property
    def citation_label(self) -> str:
        """Label used in citations and the sources panel."""
        return self.heading


@dataclass
class DocumentMeta:
    """Citation metadata for a document, denormalised onto every chunk."""

    doc_id: str
    title: str
    issuer: str = ""
    published_date: str = ""
    reference: str = ""
    source_url: str = ""
    doc_type: str = ""
    category: str = ""
    status: str = "active"


@dataclass
class Chunk:
    """A retrievable passage plus everything needed to cite it.

    Attributes:
        chunk_id: Stable identifier, ``"{doc_id}::{ordinal:04d}"``.
        doc_id: Owning document.
        text: Passage text, shown verbatim to the user.
        title: Document title.
        section: Section heading the passage came from.
        section_number: Clause number when known.
        page_start: First page of the passage.
        page_end: Last page of the passage.
        issuer: Publishing regulator (``CBN``, ``NDPC``).
        published_date: ISO date of the document.
        reference: Official reference number.
        source_url: Official URL of the document.
        doc_type: Instrument type (``regulation``, ``circular``...).
        category: Subject area.
        status: ``active``, ``exposure_draft``, ``superseded``...
        status_note: Why the status applies (e.g. what superseded it).
        ordinal: Position of the chunk within its document.
        token_estimate: Rough token count, for context budgeting.
    """

    chunk_id: str
    doc_id: str
    text: str
    title: str = ""
    section: str = ""
    section_number: str = ""
    page_start: int = 1
    page_end: int = 1
    issuer: str = ""
    published_date: str = ""
    reference: str = ""
    source_url: str = ""
    doc_type: str = ""
    category: str = ""
    status: str = "active"
    status_note: str = ""
    ordinal: int = 0
    token_estimate: int = 0

    @property
    def pages_label(self) -> str:
        """``p.4`` or ``pp.4-6``."""
        if self.page_start == self.page_end:
            return f"p.{self.page_start}"
        return f"pp.{self.page_start}-{self.page_end}"

    @property
    def citation(self) -> str:
        """Short citation, e.g. ``NDPA 2023, Section 40 (p.12)``."""
        parts = [self.title or self.doc_id]
        if self.section:
            parts.append(self.section)
        parts.append(self.pages_label)
        return ", ".join(parts)

    @property
    def embedding_text(self) -> str:
        """Text fed to the embedder, the keyword index and the reranker.

        The document title, issuer and section heading are prepended. A clause
        that reads "shall not exceed N50,000" is meaningless alone; the prefix
        supplies the topic words retrieval needs. It is not part of
        :attr:`text`, so the sources panel still shows the clause verbatim.
        """
        head = " — ".join(part for part in (self.issuer, self.title, self.section) if part)
        return f"{head}\n{self.text}" if head else self.text

    def to_dict(self) -> dict[str, Any]:
        """Serialise for the API."""
        payload = asdict(self)
        payload["citation"] = self.citation
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Chunk:
        """Rebuild a chunk from its serialised form."""
        known = {k: v for k, v in payload.items() if k in cls.__dataclass_fields__}
        return cls(**known)
