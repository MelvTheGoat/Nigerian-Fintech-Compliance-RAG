"""Tests for extraction and chunking."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingest.chunking import (
    chunk_document,
    fixed_window_chunks,
    get_chunking_strategy,
    section_aware_chunks,
)
from src.ingest.extract import load_corpus, load_document, split_into_sections
from src.ingest.schema import ParsedDocument, Section


def test_load_corpus_parses_front_matter(documents: list[ParsedDocument]) -> None:
    """Front-matter metadata must reach the parsed document."""
    by_id = {d.doc_id: d for d in documents}
    assert set(by_id) == {"test-act", "test-circular"}

    act = by_id["test-act"]
    assert act.title == "Test Data Act 2024"
    assert act.issuer == "Test Regulator"
    assert act.effective_date == "2024-01-01"
    assert act.authoritative is True
    assert act.source_url.endswith("test-act.pdf")


def test_sections_are_split_on_headings(documents: list[ParsedDocument]) -> None:
    """Each numbered heading must become its own section with its number."""
    act = next(d for d in documents if d.doc_id == "test-act")
    numbers = [s.number for s in act.sections if s.number]
    assert "12" in numbers
    assert "20" in numbers

    breach = next(s for s in act.sections if s.number == "12")
    assert "48 hours" in breach.text
    # Section 20's text must not leak into section 12.
    assert "N5,000,000" not in breach.text


def test_section_aware_chunking_never_merges_sections(
    documents: list[ParsedDocument],
) -> None:
    """A chunk must belong to exactly one section."""
    act = next(d for d in documents if d.doc_id == "test-act")
    chunks = section_aware_chunks(act)
    assert chunks
    for chunk in chunks:
        assert chunk.section
        matching = [s for s in act.sections if s.citation_label == chunk.section]
        assert matching, f"chunk cites unknown section {chunk.section!r}"


def test_chunk_metadata_supports_citation(documents: list[ParsedDocument]) -> None:
    """Every chunk must carry what a citation needs."""
    act = next(d for d in documents if d.doc_id == "test-act")
    chunk = next(c for c in section_aware_chunks(act) if c.section_number == "12")
    assert chunk.doc_id == "test-act"
    assert chunk.title == "Test Data Act 2024"
    assert chunk.page_start >= 1
    assert chunk.page_end >= chunk.page_start
    assert chunk.effective_date == "2024-01-01"
    assert "Test Data Act 2024" in chunk.citation
    # The embedded text carries topical context the bare clause lacks.
    assert chunk.embedding_text.startswith("Test Data Act 2024")
    assert chunk.text in chunk.embedding_text


def test_long_section_is_split_with_overlap() -> None:
    """An oversized section splits into overlapping pieces."""
    body = " ".join(f"Sentence number {i} about regulatory duties." for i in range(120))
    document = ParsedDocument(
        doc_id="long",
        title="Long Doc",
        source_path="long.md",
        sections=[Section(heading="1. Long", text=body, page_start=1, page_end=3, number="1")],
    )
    chunks = section_aware_chunks(document, max_chars=500, overlap_chars=100)
    assert len(chunks) > 1
    assert all(len(c.text) <= 700 for c in chunks)
    # Consecutive pieces share text, so a clause spanning the cut stays findable.
    assert any(
        chunks[i].text[-40:] in chunks[i + 1].text for i in range(len(chunks) - 1)
    ), "expected overlap between consecutive chunks"


def test_short_section_is_not_split(documents: list[ParsedDocument]) -> None:
    """A short clause stays whole."""
    act = next(d for d in documents if d.doc_id == "test-act")
    short = [c for c in section_aware_chunks(act) if c.section_number == "1"]
    assert len(short) == 1


def test_fixed_window_strategy_is_available(documents: list[ParsedDocument]) -> None:
    """The baseline strategy produces chunks and is registered."""
    act = next(d for d in documents if d.doc_id == "test-act")
    chunks = fixed_window_chunks(act, max_chars=300, overlap_chars=50)
    assert chunks
    assert get_chunking_strategy("fixed") is fixed_window_chunks
    assert get_chunking_strategy("section") is section_aware_chunks


def test_unknown_strategy_raises() -> None:
    """An unknown strategy name fails loudly."""
    with pytest.raises(KeyError, match="unknown chunking strategy"):
        get_chunking_strategy("nonexistent")


def test_chunk_document_dispatches_by_name(documents: list[ParsedDocument]) -> None:
    """chunk_document must honour the strategy argument."""
    act = next(d for d in documents if d.doc_id == "test-act")
    assert chunk_document(act, "section") == section_aware_chunks(act)


def test_split_into_sections_tracks_pages() -> None:
    """Section page ranges must follow the page the text appeared on."""
    pages = ["## 1. First\nAlpha text.", "## 2. Second\nBeta text."]
    sections = split_into_sections(pages)
    first = next(s for s in sections if s.number == "1")
    second = next(s for s in sections if s.number == "2")
    assert first.page_start == 1
    assert second.page_start == 2


def test_preamble_before_first_heading_is_kept() -> None:
    """Text before any heading must not be silently dropped."""
    sections = split_into_sections(["Introductory text with no heading.\n## 1. First\nBody."])
    assert any(not s.heading and "Introductory" in s.text for s in sections)


def test_unsupported_extension_raises(tmp_path: Path) -> None:
    """An unsupported file type is rejected explicitly."""
    path = tmp_path / "notes.docx"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported document type"):
        load_document(path)


def test_manifest_overrides_front_matter(corpus_dir: Path) -> None:
    """manifest.yaml must win over in-file front matter."""
    (corpus_dir / "manifest.yaml").write_text(
        "documents:\n"
        "  test_act.md:\n"
        "    title: Overridden Title\n"
        "    authoritative: false\n",
        encoding="utf-8",
    )
    act = next(d for d in load_corpus(corpus_dir) if d.doc_id == "test-act")
    assert act.title == "Overridden Title"
    assert act.authoritative is False


def test_missing_corpus_dir_raises(tmp_path: Path) -> None:
    """A missing corpus directory is an explicit error."""
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path / "does-not-exist")


def test_pdf_extraction_round_trip(tmp_path: Path) -> None:
    """The PDF path must extract text and recover headings."""
    fpdf = pytest.importorskip("fpdf", reason="fpdf2 is a dev-only dependency")

    pdf = fpdf.FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=12)
    for line in [
        "PART I - PRELIMINARY",
        "1. Short title",
        "This Regulation may be cited as the Test Regulation.",
        "12. Breach notification",
        "A controller shall notify the Regulator within 48 hours.",
    ]:
        pdf.cell(0, 8, line, new_x="LMARGIN", new_y="NEXT")
    path = tmp_path / "test_reg.pdf"
    pdf.output(str(path))

    document = load_document(path, corpus_dir=tmp_path)
    assert document.n_pages == 1
    numbers = [s.number for s in document.sections]
    assert "12" in numbers
    breach = next(s for s in document.sections if s.number == "12")
    assert "48 hours" in breach.text
