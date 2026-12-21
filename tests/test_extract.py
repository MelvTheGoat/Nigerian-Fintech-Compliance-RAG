"""Text extraction, cleaning, sectioning and chunking."""

from __future__ import annotations

from pathlib import Path

from src.ingest.chunking import chunk_sections
from src.ingest.extract import (
    BROKEN_WORD,
    drop_garbled_lines,
    extract_html,
    extract_pdf,
    garbage_ratio,
    guess_title,
    join_broken_words,
    split_into_sections,
    strip_running_lines,
)
from src.ingest.schema import DocumentMeta
from tests.conftest import DATA_ACT_PAGES, make_pdf


def test_pdf_round_trip_keeps_pages(tmp_path: Path) -> None:
    path = tmp_path / "act.pdf"
    path.write_bytes(make_pdf(DATA_ACT_PAGES))
    extracted = extract_pdf(path, ocr=False)
    assert len(extracted.pages) == 2
    assert "72 hours" in extracted.pages[1]
    assert extracted.method == "text"


def _margin_numbered_pdf(path: Path, numbers_first: bool) -> None:
    """Clauses with their numbers in the margin, stored before or after the text."""
    from fpdf import FPDF

    clauses = [
        ("Section 3", ["Designation of Tokens"]),
        ("3.1", ["The Bank may designate a virtual asset by written notice to the", "issuer."]),
        ("3.2", ["A stablecoin shall be designated as systemic where:", "a) its supply is large."]),
        ("3.3", ["Issuers shall publish a list of 4.5 million holders", "2.5", "each year."]),
    ]
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    y = 20.0
    for number, lines in clauses:
        label = (15.0, y, number)
        body = [(40.0, y + 6 * i, line) for i, line in enumerate(lines)]
        for x, line_y, text in [label, *body] if numbers_first else [*body, label]:
            pdf.text(x, line_y, text)
        y += 6 * len(lines) + 8
    pdf.output(str(path))


def test_margin_numbers_are_read_with_their_own_clause(tmp_path: Path) -> None:
    readings = []
    for numbers_first in (True, False):
        path = tmp_path / f"{numbers_first}.pdf"
        _margin_numbered_pdf(path, numbers_first)
        readings.append(extract_pdf(path, ocr=False).pages)
    sections = {s.number: s.text for s in split_into_sections(readings[1], min_body_chars=1)}
    assert "written notice" in sections["3.1"]
    assert "systemic where" in sections["3.2"] and "supply is large" in sections["3.2"]
    assert "publish a list" in sections["3.3"]
    assert "Section 3 Designation of Tokens" in readings[1][0]
    # Stored in the right order already: the clause numbers stay where they are.
    assert readings[0][0].index("3.1") < readings[0][0].index("The Bank may")
    assert readings[0][0].index("3.2") < readings[0][0].index("A stablecoin")


def test_hyphens_that_belong_to_a_word_survive_a_line_break() -> None:
    pages = [
        f"A non{BROKEN_WORD}settlement bank shall follow every regu{BROKEN_WORD}lation. "
        f"Funds are Naira{BROKEN_WORD}denominated.",
        f"The Naira is legal tender. Foreign{BROKEN_WORD}exchange and in{BROKEN_WORD}formation "
        "requests apply. All information on foreign-exchange is confidential.",
    ]
    text = " ".join(join_broken_words(pages))
    assert BROKEN_WORD not in text
    for word in ("non-settlement", "Naira-denominated", "Foreign-exchange"):
        assert word in text
    assert "regulation" in text and "information requests" in text


def test_sections_follow_headings_and_pages() -> None:
    pages = [
        "PART I - PRELIMINARY\n1. Objectives\n" + "The objectives are set out here. " * 8,
        "40. Personal data breaches\n" + "A controller shall notify within 72 hours. " * 8,
    ]
    sections = split_into_sections(pages)
    headings = [s.heading for s in sections]
    assert any("Objectives" in h for h in headings)
    breach = next(s for s in sections if "breaches" in s.heading)
    assert breach.page_start == 2
    assert breach.number == "40"


def test_cross_references_are_not_headings() -> None:
    pages = [
        "5. Scope\n"
        + "These Regulations apply to every licensee. " * 6
        + "\nSection 6.2(b) authorising the Bank to act;\n"
        + "Part 11 of these Regulations.\n"
        + "More body text follows the references. " * 6
    ]
    sections = split_into_sections(pages)
    assert len(sections) == 1
    assert "Section 6.2(b)" in sections[0].text


def test_chunks_carry_citation_metadata() -> None:
    meta = DocumentMeta(doc_id="d1", title="Test Act", issuer="NDPC", reference="REF/1")
    sections = split_into_sections(["40. Breaches\n" + "Notify within 72 hours. " * 200])
    chunks = chunk_sections(meta, sections, max_chars=800, overlap_chars=100)
    assert len(chunks) > 1
    assert all(c.issuer == "NDPC" and c.reference == "REF/1" for c in chunks)
    assert all(len(c.text) <= 900 for c in chunks)
    assert chunks[0].chunk_id == "d1::0000"
    assert "[[page:" not in "".join(c.text for c in chunks)


def test_running_headers_are_stripped() -> None:
    bodies = ["Licensing rules", "Capital rules", "Reporting rules", "Sanctions", "Audit", "KYC"]
    pages = [
        f"CENTRAL BANK OF NIGERIA\n{body} apply here.\nPage {i}" for i, body in enumerate(bodies)
    ]
    cleaned = strip_running_lines(pages)
    assert all("CENTRAL BANK OF NIGERIA" not in p for p in cleaned)
    assert all(body in page for body, page in zip(bodies, cleaned, strict=True))


def test_garbled_text_layer_is_detected() -> None:
    garbled = "6WUDWHJ\\ 1'(36\x15\x13\x15\x13 \x117KH3ROLF\\KDVOHGWRWKHDFWLYDWLRQRIPDQ\\ODWHQWODZV"
    clean = (
        "A data controller shall, within 72 hours (s.40(2)), notify the Commission. "
        "KYC BVN N50,000 PSP/DIR/PUB/CIR/001/004 https://www.cbn.gov.ng/Out/2021/x.pdf"
    )
    assert garbage_ratio(garbled) > 0.5
    assert garbage_ratio(clean) == 0.0


def test_ocr_dot_leader_noise_is_dropped() -> None:
    text = (
        "12.0 REPOFtiNg.........ccceescecsessecerertesersenseeeeeeneresecereeeseseaeeeeee 13\n"
        "Reporting obligations apply to all payment service providers."
    )
    assert (
        drop_garbled_lines(text) == "Reporting obligations apply to all payment service providers."
    )


def test_title_guess_joins_cover_lines() -> None:
    pages = ["Nigeria Data\nProtection\nCommission\nAnnual Report\n\n@ www.example.gov\nEditor"]
    assert guess_title(pages) == "Nigeria Data Protection Commission Annual Report"


def test_html_headings_survive() -> None:
    extracted = extract_html("<h2>Penalties</h2><p>A fine of N10,000,000 applies.</p>")
    assert "## Penalties" in extracted.pages[0]
    sections = split_into_sections(extracted.pages, min_body_chars=10)
    assert sections[0].heading == "Penalties"


def test_contents_lines_are_dropped() -> None:
    from src.ingest.extract import clean_page_text

    text = (
        "Table of Contents\n"
        "Preamble......................................................4\n"
        "1.14 Updating Customer's BVN Records ....... 12\n"
        "Appendix I . . . . . . . . . . . . 24\n"
        "The Bank shall maintain records for 5 years."
    )
    assert clean_page_text(text) == (
        "Table of Contents\nThe Bank shall maintain records for 5 years."
    )
