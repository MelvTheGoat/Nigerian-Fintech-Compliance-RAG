"""Data structures shared by ingestion, indexing and retrieval.

Citations are the product, so the metadata carried on a :class:`Chunk` is
load-bearing: if ``source_document``/``section``/``page`` are wrong here, every
answer downstream cites the wrong place and the tool is worse than useless.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Section:
    """A contiguous run of text that shares one heading in the source document.

    Attributes:
        heading: Normalised heading text, e.g. ``"Section 40. Notification of
            personal data breach"``. Empty for preamble text with no heading.
        text: Body text belonging to the heading.
        page_start: 1-indexed page where the section begins.
        page_end: 1-indexed page where the section ends.
        level: Nesting depth, 0 for top-level parts, 1 for sections, 2 for
            sub-clauses. Used to build breadcrumb citations.
        number: Extracted clause number (``"40"``, ``"5.2"``) when present.
    """

    heading: str
    text: str
    page_start: int
    page_end: int
    level: int = 1
    number: str = ""

    @property
    def citation_label(self) -> str:
        """Human-readable label used in citations and the sources panel."""
        return self.heading or "Preamble"


@dataclass
class ParsedDocument:
    """A source document after text extraction, before chunking.

    Attributes:
        doc_id: Stable slug derived from the filename, used in citations.
        title: Human title, taken from front matter or the filename.
        source_path: Path relative to the corpus directory.
        issuer: Regulator that published the document (CBN, NDPC, ...).
        doc_type: ``act`` | ``regulation`` | ``guideline`` | ``circular``.
        effective_date: ISO date string when known, else empty.
        source_url: Canonical public URL when known, else empty.
        authoritative: False for the shipped sample corpus, True once real
            regulator PDFs are dropped in. Surfaced in the UI as a warning.
        n_pages: Page count (1 for plain-text sources).
        sections: Ordered sections extracted from the document.
    """

    doc_id: str
    title: str
    source_path: str
    issuer: str = ""
    doc_type: str = ""
    effective_date: str = ""
    source_url: str = ""
    authoritative: bool = False
    n_pages: int = 1
    sections: list[Section] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        """Concatenated section text, used for corpus-level statistics."""
        return "\n\n".join(s.text for s in self.sections)


@dataclass
class Chunk:
    """An indexed unit of text plus everything needed to cite it.

    Attributes:
        chunk_id: Stable identifier, ``"{doc_id}::{ordinal}"``.
        doc_id: Owning document.
        text: The chunk body that gets embedded and shown to the user.
        title: Document title, denormalised so retrieval needs no joins.
        section: Section heading this chunk came from.
        section_number: Clause number when the parser found one.
        page_start: First page the chunk's text appears on.
        page_end: Last page the chunk's text appears on.
        issuer: Publishing regulator.
        effective_date: ISO date when known.
        source_url: Canonical URL when known.
        authoritative: Mirrors :attr:`ParsedDocument.authoritative`.
        ordinal: Position of the chunk within its document.
        token_estimate: Rough token count, used for context budgeting.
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
    effective_date: str = ""
    source_url: str = ""
    authoritative: bool = False
    ordinal: int = 0
    token_estimate: int = 0

    @property
    def citation(self) -> str:
        """Short citation string, e.g. ``NDPA 2023, s.40 (p.12)``."""
        parts = [self.title or self.doc_id]
        if self.section:
            parts.append(self.section)
        page = (
            f"p.{self.page_start}"
            if self.page_start == self.page_end
            else f"pp.{self.page_start}-{self.page_end}"
        )
        parts.append(page)
        return ", ".join(parts)

    @property
    def embedding_text(self) -> str:
        """Text actually fed to the embedder and the BM25 index.

        The document title and section heading are prepended to the body. A
        clause that reads "shall not exceed N50,000" is meaningless in
        isolation; prefixing "Three-Tiered KYC Requirements, s.2 Tier 1"
        supplies the topic words that both the dense and sparse retrievers need
        in order to match a natural-language question. The prefix is *not* part
        of :attr:`text`, so the sources panel still shows the clause verbatim.
        """
        header = " — ".join(part for part in (self.title, self.section) if part)
        return f"{header}\n{self.text}" if header else self.text

    def to_dict(self) -> dict[str, Any]:
        """Serialise for the on-disk index."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "title": self.title,
            "section": self.section,
            "section_number": self.section_number,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "issuer": self.issuer,
            "effective_date": self.effective_date,
            "source_url": self.source_url,
            "authoritative": self.authoritative,
            "ordinal": self.ordinal,
            "token_estimate": self.token_estimate,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Chunk:
        """Rebuild a chunk from its serialised form."""
        return cls(**payload)
