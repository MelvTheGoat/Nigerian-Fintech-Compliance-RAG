"""Text extraction, cleaning, sectioning and chunking."""

from __future__ import annotations

from pathlib import Path

from src.ingest.chunking import chunk_sections
from src.ingest.extract import (
    drop_garbled_lines,
    extract_html,
    extract_pdf,
    garbage_ratio,
    guess_title,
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
