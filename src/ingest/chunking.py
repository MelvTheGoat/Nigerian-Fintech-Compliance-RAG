"""Chunking strategies.

Chunking is a *strategy*, not a hardcoded function, because the right unit of
retrieval depends on the corpus. Regulation is hierarchical and a clause split
down the middle loses its meaning ("...shall not exceed" / "N50,000"), so the
default strategy respects section boundaries and only splits inside a section
when the section is genuinely too long, preferring paragraph then sentence
boundaries. A fixed-window strategy is kept alongside it as an evaluation
baseline.

Register a new strategy by adding it to :data:`CHUNKING_STRATEGIES`; no caller
needs to change.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Protocol

from src.ingest.schema import Chunk, ParsedDocument, Section

# Roughly 4 characters per token for English legal prose. Used only for context
# budgeting and reporting, never for correctness.
CHARS_PER_TOKEN = 4

DEFAULT_MAX_CHARS = 1200
DEFAULT_OVERLAP_CHARS = 180
DEFAULT_MIN_CHARS = 120

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_SENTENCE_SPLIT = re.compile(r"(?<=[.;:])\s+(?=[A-Z(\"'\d])")


class ChunkingStrategy(Protocol):
    """Callable that turns a parsed document into chunks."""

    def __call__(
        self,
        document: ParsedDocument,
        *,
        max_chars: int = DEFAULT_MAX_CHARS,
        overlap_chars: int = DEFAULT_OVERLAP_CHARS,
        min_chars: int = DEFAULT_MIN_CHARS,
    ) -> list[Chunk]:
        """Produce chunks for ``document``."""
        ...


def _estimate_tokens(text: str) -> int:
    """Cheap token estimate used for context budgeting."""
    return max(1, len(text) // CHARS_PER_TOKEN)


def _make_chunk(
    document: ParsedDocument,
    section: Section,
    text: str,
    ordinal: int,
) -> Chunk:
    """Build a :class:`Chunk` carrying all citation metadata."""
    return Chunk(
        chunk_id=f"{document.doc_id}::{ordinal:04d}",
        doc_id=document.doc_id,
        text=text.strip(),
        title=document.title,
        section=section.citation_label,
        section_number=section.number,
        page_start=section.page_start,
        page_end=section.page_end,
        issuer=document.issuer,
        effective_date=document.effective_date,
        source_url=document.source_url,
        authoritative=document.authoritative,
        ordinal=ordinal,
        token_estimate=_estimate_tokens(text),
    )


def _split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split text that exceeds ``max_chars``, preferring natural boundaries.

    Tries paragraphs first, then sentences, then a hard character cut. Each
    piece after the first is prefixed with the tail of the previous piece so a
    clause that straddles a boundary is still retrievable from either side.

    Args:
        text: Text to split.
        max_chars: Maximum characters per piece, before overlap is added.
        overlap_chars: Characters of trailing context to repeat.

    Returns:
        Non-empty text pieces in document order.
    """
    if len(text) <= max_chars:
        return [text]

    units = [p.strip() for p in _PARAGRAPH_SPLIT.split(text) if p.strip()]
    # If a single paragraph is still oversized, go down to sentences.
    refined: list[str] = []
    for unit in units:
        if len(unit) <= max_chars:
            refined.append(unit)
            continue
        sentences = [s.strip() for s in _SENTENCE_SPLIT.split(unit) if s.strip()]
        if len(sentences) == 1:
            # No natural boundary at all: hard-cut the run.
            for start in range(0, len(unit), max_chars):
                refined.append(unit[start : start + max_chars])
        else:
            refined.extend(sentences)

    pieces: list[str] = []
    buffer = ""
    for unit in refined:
        candidate = f"{buffer}\n\n{unit}".strip() if buffer else unit
        if len(candidate) <= max_chars or not buffer:
            buffer = candidate
            continue
        pieces.append(buffer)
        tail = buffer[-overlap_chars:] if overlap_chars > 0 else ""
        buffer = f"{tail}\n\n{unit}".strip() if tail else unit
    if buffer:
        pieces.append(buffer)
    return pieces


def section_aware_chunks(
    document: ParsedDocument,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> list[Chunk]:
    """Chunk a document without ever merging across section boundaries.

    Short adjacent sections are *not* merged: keeping "s.39" and "s.40" apart
    means a citation always points at exactly one clause. Sections shorter than
    ``min_chars`` are still emitted, because short clauses ("This Act may be
    cited as...") are often precisely what a user asks about.

    Args:
        document: Parsed source document.
        max_chars: Soft maximum chunk size in characters.
        overlap_chars: Overlap repeated between pieces of a split section.
        min_chars: Sections shorter than this are emitted whole and not split.

    Returns:
        Ordered chunks with citation metadata attached.
    """
    chunks: list[Chunk] = []
    ordinal = 0
    for section in document.sections:
        body = section.text.strip()
        if not body:
            # A heading with no body still carries structural meaning only when
            # it has children; on its own it is not worth indexing.
            continue
        pieces = (
            [body]
            if len(body) <= max(min_chars, max_chars)
            else _split_long_text(body, max_chars, overlap_chars)
        )
        for piece in pieces:
            if not piece.strip():
                continue
            chunks.append(_make_chunk(document, section, piece, ordinal))
            ordinal += 1
    return chunks


def fixed_window_chunks(
    document: ParsedDocument,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> list[Chunk]:
    """Fixed-size sliding window over the whole document.

    Structure-blind baseline, kept so the evaluation harness can quantify what
    section-aware chunking actually buys.

    Args:
        document: Parsed source document.
        max_chars: Window size in characters.
        overlap_chars: Window stride overlap in characters.
        min_chars: Windows shorter than this at the tail are dropped.

    Returns:
        Ordered chunks. Section metadata is best-effort: each window is
        attributed to the section its start offset falls in.
    """
    if not document.sections:
        return []

    # Build one text blob plus an offset table so windows can be attributed
    # back to a section (and therefore a page) for citation purposes.
    blob_parts: list[str] = []
    offsets: list[tuple[int, Section]] = []
    cursor = 0
    for section in document.sections:
        body = section.text.strip()
        if not body:
            continue
        offsets.append((cursor, section))
        blob_parts.append(body)
        cursor += len(body) + 2
    blob = "\n\n".join(blob_parts)
    if not blob:
        return []

    def section_at(position: int) -> Section:
        chosen = offsets[0][1]
        for start, section in offsets:
            if start <= position:
                chosen = section
            else:
                break
        return chosen

    stride = max(1, max_chars - overlap_chars)
    chunks: list[Chunk] = []
    ordinal = 0
    for start in range(0, len(blob), stride):
        window = blob[start : start + max_chars]
        if len(window.strip()) < min_chars and ordinal > 0:
            continue
        chunks.append(_make_chunk(document, section_at(start), window, ordinal))
        ordinal += 1
    return chunks


CHUNKING_STRATEGIES: dict[str, Callable[..., list[Chunk]]] = {
    "section": section_aware_chunks,
    "fixed": fixed_window_chunks,
}

DEFAULT_STRATEGY = "section"


def get_chunking_strategy(name: str) -> Callable[..., list[Chunk]]:
    """Look up a chunking strategy by name.

    Args:
        name: Strategy key, one of :data:`CHUNKING_STRATEGIES`.

    Returns:
        The strategy callable.

    Raises:
        KeyError: If the strategy is unknown.
    """
    if name not in CHUNKING_STRATEGIES:
        known = ", ".join(sorted(CHUNKING_STRATEGIES))
        raise KeyError(f"unknown chunking strategy {name!r}; known strategies: {known}")
    return CHUNKING_STRATEGIES[name]


def chunk_document(
    document: ParsedDocument,
    strategy: str = DEFAULT_STRATEGY,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> list[Chunk]:
    """Chunk a document with the named strategy.

    Args:
        document: Parsed source document.
        strategy: Key into :data:`CHUNKING_STRATEGIES`.
        max_chars: Soft maximum chunk size.
        overlap_chars: Overlap between adjacent pieces.
        min_chars: Minimum useful chunk size.

    Returns:
        Ordered chunks.
    """
    fn = get_chunking_strategy(strategy)
    return fn(
        document,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
        min_chars=min_chars,
    )
