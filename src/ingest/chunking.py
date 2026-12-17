"""Section-aware chunking.

Regulation is hierarchical and a clause split down the middle loses its meaning
("...shall not exceed" / "N50,000"), so chunks never cross a section boundary.
A section is split only when it is too long, preferring paragraph and then
sentence boundaries, with an overlap so a clause straddling a boundary is
retrievable from either side.
"""

from __future__ import annotations

import re

from src.ingest.extract import PAGE_MARKER_RE
from src.ingest.schema import Chunk, DocumentMeta, Section

#: Roughly 4 characters per token for English legal prose.
CHARS_PER_TOKEN = 4

DEFAULT_MAX_CHARS = 1500
DEFAULT_OVERLAP_CHARS = 200

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_SENTENCE_SPLIT = re.compile(r"(?<=[.;:])\s+(?=[A-Z(\"'\d])")


def estimate_tokens(text: str) -> int:
    """Cheap token estimate used for context budgeting."""
    return max(1, len(text) // CHARS_PER_TOKEN)


def split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split text that exceeds ``max_chars``, preferring natural boundaries.

    Args:
        text: Text to split.
        max_chars: Maximum characters per piece, before overlap is added.
        overlap_chars: Characters of trailing context repeated in the next piece.

    Returns:
        Non-empty pieces in document order.
    """
    if len(text) <= max_chars:
        return [text]

    units: list[str] = []
    for paragraph in (p.strip() for p in _PARAGRAPH_SPLIT.split(text)):
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            units.append(paragraph)
            continue
        # Single-newline-separated lines (common in PDF text) come next.
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        for line in lines if len(lines) > 1 else [paragraph]:
            if len(line) <= max_chars:
                units.append(line)
                continue
            sentences = [s.strip() for s in _SENTENCE_SPLIT.split(line) if s.strip()]
            for sentence in sentences:
                if len(sentence) <= max_chars:
                    units.append(sentence)
                else:
                    units.extend(
                        sentence[i : i + max_chars] for i in range(0, len(sentence), max_chars)
                    )

    pieces: list[str] = []
    buffer = ""
    for unit in units:
        joiner = "\n" if buffer and not buffer.endswith((".", ":", ";")) else "\n\n"
        candidate = f"{buffer}{joiner}{unit}" if buffer else unit
        if len(candidate) <= max_chars or not buffer:
            buffer = candidate
            continue
        pieces.append(buffer)
        tail = buffer[-overlap_chars:] if overlap_chars > 0 else ""
        if tail:
            # Start the overlap at a word boundary.
            space = tail.find(" ")
            tail = tail[space + 1 :] if 0 <= space < len(tail) - 1 else tail
        buffer = f"{tail}\n\n{unit}".strip() if tail else unit
    if buffer:
        pieces.append(buffer)
    return pieces


def _page_span(piece: str, current_page: int) -> tuple[int, int, int]:
    """Page range covered by ``piece`` and the page in effect after it.

    A marker at the very end of a piece (nothing after it) moves the running
    page forward without counting towards this piece's range.
    """
    start = end = current_page
    stripped = piece.strip()
    markers = list(PAGE_MARKER_RE.finditer(stripped))
    for match in markers:
        page = int(match.group(1))
        if match.start() == 0:
            start = end = page
        elif match.end() < len(stripped):
            end = max(end, page)
        current_page = page
    return start, max(start, end), max(current_page, end)


def chunk_sections(
    meta: DocumentMeta,
    sections: list[Section],
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[Chunk]:
    """Chunk a document's sections without ever merging across a section boundary.

    Args:
        meta: Citation metadata copied onto every chunk.
        sections: Parsed sections in document order.
        max_chars: Soft maximum chunk size in characters.
        overlap_chars: Overlap between pieces of a split section.

    Returns:
        Ordered chunks.
    """
    chunks: list[Chunk] = []
    ordinal = 0
    for section in sections:
        body = section.text.strip()
        if not body:
            continue
        current_page = section.page_start
        for raw_piece in split_long_text(body, max_chars, overlap_chars):
            page_start, page_end, current_page = _page_span(raw_piece, current_page)
            piece = re.sub(r"\n{3,}", "\n\n", PAGE_MARKER_RE.sub("", raw_piece)).strip()
            if len(piece) < 20:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{meta.doc_id}::{ordinal:04d}",
                    doc_id=meta.doc_id,
                    text=piece,
                    title=meta.title,
                    section=section.citation_label,
                    section_number=section.number,
                    page_start=page_start,
                    page_end=page_end,
                    issuer=meta.issuer,
                    published_date=meta.published_date,
                    reference=meta.reference,
                    source_url=meta.source_url,
                    doc_type=meta.doc_type,
                    category=meta.category,
                    status=meta.status,
                    ordinal=ordinal,
                    token_estimate=estimate_tokens(piece),
                )
            )
            ordinal += 1
    return chunks
