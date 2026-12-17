"""Text extraction that preserves the structure of regulation.

Regulation is hierarchical (Part -> Section -> subsection; Article -> clause)
and that hierarchy is what people cite. Extraction does three things:

1. pull text out of the container (PDF text layer, OCR for scanned PDFs, HTML);
2. strip page furniture: page numbers, rules, and running headers/footers that
   repeat on most pages;
3. recover headings with the page they appear on, so a chunk can say
   "Article 12, p.9" and be right.
"""

from __future__ import annotations

import collections
import html as html_lib
import logging
import re
import shutil
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from src.ingest.schema import Section

logger = logging.getLogger(__name__)

#: Pages whose text layer has fewer characters than this are treated as scanned.
MIN_TEXT_CHARS_PER_PAGE = 60

# Heading patterns, most specific first: (level, regex). Conservative on
# purpose — a false positive splits a clause in two.
_HEADING_PATTERNS: list[tuple[int, re.Pattern[str]]] = [
    (0, re.compile(r"^#\s+(?P<title>.+?)\s*$")),
    (1, re.compile(r"^##\s+(?P<title>.+?)\s*$")),
    (2, re.compile(r"^###+\s+(?P<title>.+?)\s*$")),
    (
        0,
        re.compile(
            r"^(?P<title>(?:PART|CHAPTER|SCHEDULE|APPENDIX|ANNEX(?:URE)?)\s+"
            r"(?P<num>[IVXLCDM]+|\d{1,2}|[A-Z])\b.*?)\s*$",
            re.I,
        ),
    ),
    (1, re.compile(r"^(?P<title>(?:ARTICLE|Article)\s+(?P<num>\d{1,3}[A-Za-z]?)\b.*?)\s*$")),
    (
        1,
        re.compile(
            r"^(?P<title>(?:SECTION|Section)\s+(?P<num>\d{1,3}(?:\.\d{1,2})*[A-Za-z]?)\b.*?)\s*$"
        ),
    ),
    (1, re.compile(r"^(?P<title>(?:REGULATION|Regulation)\s+(?P<num>\d{1,3}[A-Za-z]?)\b.*?)\s*$")),
    # "4.2 Tiered KYC requirements" / "1.0 INTRODUCTION"
    (2, re.compile(r"^(?P<title>(?P<num>\d{1,2}(?:\.\d{1,2}){1,3})\.?\s+[A-Z(][^.]{2,120})\s*$")),
    # A clause number alone on its line ("3.6"), common in CBN layouts.
    (2, re.compile(r"^(?P<title>(?P<num>\d{1,2}(?:\.\d{1,2}){1,3}))\.?$")),
    # "40. Notification of personal data breach" — statute style.
    (1, re.compile(r"^(?P<title>(?P<num>\d{1,3})\.\s+[A-Z][^.]{2,120})\s*$")),
]

#: A short line in capitals ("SCOPE AND APPLICATION") is a heading.
_CAPS_HEADING = re.compile(r"^[A-Z0-9][A-Z0-9 ,&/()'’\-–:]{3,90}$")

_NOISE_PATTERNS = [
    re.compile(r"^\s*\d{1,4}\s*$"),
    re.compile(r"^\s*(Page|Pg\.?)\s*\d+\s*(of\s+\d+)?\s*$", re.I),
    re.compile(r"^\s*[-–—_=•·.]{3,}\s*$"),
    re.compile(r"^\s*-\s*\d{1,4}\s*-\s*$"),
]

_NUMBER_IN_HEADING = re.compile(r"(\d{1,3}(?:\.\d{1,3})*)")

#: Marker left in section text where a new page begins, so the chunker can give
#: each chunk its own page range. Removed before anything is stored or shown.
PAGE_MARKER = "[[page:{}]]"
PAGE_MARKER_RE = re.compile(r"\[\[page:(\d+)\]\]")


@dataclass
class ExtractedText:
    """Text pulled out of a source file.

    Attributes:
        pages: Cleaned text per page (1-indexed for citations).
        method: ``text`` (PDF text layer), ``ocr``, ``mixed`` or ``html``.
        title_guess: First prominent line, used when the listing title is a
            placeholder.
    """

    pages: list[str]
    method: str
    title_guess: str = ""

    @property
    def n_chars(self) -> int:
        """Total characters across pages."""
        return sum(len(p) for p in self.pages)


def _is_noise(line: str) -> bool:
    return any(pattern.match(line) for pattern in _NOISE_PATTERNS)


def clean_page_text(text: str) -> str:
    """Normalise whitespace, repair hyphenation and drop page furniture."""
    text = text.replace("\r", "\n").replace("\u00ad", "").replace("\ufffe", "")
    text = re.sub(r"[\u2028\u2029\x0c]", "\n", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = [line.rstrip() for line in text.splitlines()]
    kept = [line for line in lines if not _is_noise(line)]
    cleaned = "\n".join(kept)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    # PDF line wraps often come out as blank-line gaps mid-sentence.
    cleaned = re.sub(r"(?<=[a-z,;(])\n\n(?=[a-z(])", "\n", cleaned)
    return cleaned.strip()


def strip_running_lines(pages: list[str], min_pages: int = 4, share: float = 0.5) -> list[str]:
    """Remove lines (headers/footers) that repeat on most pages.

    Args:
        pages: Cleaned page texts.
        min_pages: Documents shorter than this are left alone.
        share: A line on more than this share of pages is furniture.

    Returns:
        Pages without the running lines.
    """
    if len(pages) < min_pages:
        return pages

    def key(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip().lower())

    counts: collections.Counter[str] = collections.Counter()
    for page in pages:
        counts.update({key(line) for line in page.splitlines() if 0 < len(line.strip()) <= 120})
    threshold = max(3, int(len(pages) * share))
    running = {line for line, n in counts.items() if n >= threshold}
    if not running:
        return pages
    return [
        "\n".join(line for line in page.splitlines() if key(line) not in running).strip()
        for page in pages
    ]


def _ocr_available() -> bool:
    return shutil.which("tesseract") is not None


def _ocr_page(page: object) -> str:
    import pytesseract

    bitmap = page.render(scale=200 / 72)  # type: ignore[attr-defined]
    image = bitmap.to_pil()
    try:
        return str(pytesseract.image_to_string(image, lang="eng", config="--psm 3"))
    finally:
        image.close()


def extract_pdf(path: Path, ocr: bool = True, ocr_max_pages: int = 150) -> ExtractedText:
    """Extract per-page text from a PDF, falling back to OCR for scanned pages.

    Args:
        path: PDF file.
        ocr: Allow OCR when the text layer is missing.
        ocr_max_pages: Cap on pages OCR'd per document (OCR is slow).

    Returns:
        The extracted text.

    Raises:
        ValueError: If the file cannot be opened as a PDF.
    """
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(str(path))
    except Exception as exc:
        raise ValueError(f"not a readable PDF: {exc}") from exc

    pages: list[str] = []
    needs_ocr: list[int] = []
    try:
        for index in range(len(pdf)):
            page = pdf[index]
            try:
                textpage = page.get_textpage()
                raw = textpage.get_text_range() or ""
                textpage.close()
            except Exception as exc:  # pragma: no cover - depends on the PDF
                logger.debug("page %d of %s failed: %s", index + 1, path.name, exc)
                raw = ""
            text = clean_page_text(raw)
            if len(re.sub(r"\s", "", text)) < MIN_TEXT_CHARS_PER_PAGE:
                needs_ocr.append(index)
            pages.append(text)
            page.close()

        method = "text"
        if needs_ocr and ocr and _ocr_available():
            ocr_targets = needs_ocr[:ocr_max_pages]
            for index in ocr_targets:
                page = pdf[index]
                try:
                    ocr_text = clean_page_text(_ocr_page(page))
                except Exception as exc:  # pragma: no cover - depends on tesseract
                    logger.warning("OCR failed on page %d of %s: %s", index + 1, path.name, exc)
                    ocr_text = ""
                finally:
                    page.close()
                if len(ocr_text) > len(pages[index]):
                    pages[index] = ocr_text
            method = "ocr" if len(ocr_targets) == len(pages) else "mixed"
    finally:
        pdf.close()

    pages = strip_running_lines(pages)
    return ExtractedText(pages=pages, method=method, title_guess=guess_title(pages))


class _HTMLToText(HTMLParser):
    """Minimal HTML to text converter that keeps headings and list structure."""

    _BLOCK = {"p", "div", "section", "article", "br", "tr", "table", "ul", "ol", "blockquote"}
    _SKIP = {"script", "style", "noscript", "svg", "form", "nav", "footer", "header"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            level = min(int(tag[1]), 3)
            self.parts.append("\n\n" + "#" * level + " ")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in {"td", "th"}:
            self.parts.append(" | ")
        elif tag in self._BLOCK:
            self.parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"} or tag in self._BLOCK:
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t\u00a0]+", " ", raw)
        raw = re.sub(r" *\n *", "\n", raw)
        raw = re.sub(r"(#+ )\n+", r"\1", raw)
        return re.sub(r"\n{3,}", "\n\n", raw).strip()


def html_to_text(markup: str) -> str:
    """Convert an HTML fragment to text with Markdown-style headings."""
    parser = _HTMLToText()
    parser.feed(markup)
    parser.close()
    return html_lib.unescape(parser.text())


def extract_html(markup: str, lines_per_page: int = 60) -> ExtractedText:
    """Extract text from HTML, paginated so citations carry a locator."""
    text = html_to_text(markup)
    lines = text.splitlines()
    pages = [
        "\n".join(lines[start : start + lines_per_page])
        for start in range(0, max(len(lines), 1), lines_per_page)
    ]
    return ExtractedText(pages=pages or [""], method="html", title_guess=guess_title(pages))


def guess_title(pages: list[str]) -> str:
    """First substantial line of the document, used to replace a placeholder title."""
    for page in pages[:2]:
        for line in page.splitlines():
            candidate = line.strip("# ").strip()
            letters = sum(ch.isalpha() for ch in candidate)
            if 12 <= len(candidate) <= 160 and letters >= 0.6 * len(candidate):
                return re.sub(r"\s+", " ", candidate)
    return ""


#: Words that mark a line as a cross-reference ("Part 11 of these Regulations")
#: rather than a heading.
_REFERENCE_WORDS = re.compile(
    r"^\W*(of|in|under|to|and|or|shall|may|is|are|was|were|has|have|which|that|as|by|"
    r"for|with|where|unless|authoris|including|above|below|hereof)\b",
    re.I,
)
_KEYWORD_HEADING = re.compile(
    r"^(?:PART|CHAPTER|SCHEDULE|APPENDIX|ANNEX(?:URE)?|ARTICLE|SECTION|REGULATION)\s+"
    r"(?:[IVXLCDM]+|\d{1,3}(?:\.\d{1,2})*[A-Za-z]?|[A-Z])(?P<rest>.*)$",
    re.I,
)
_TOC_ENTRY = re.compile(r"(\.{3,}|…+|\s)\s*\d{1,3}\s*$")


def _is_cross_reference(stripped: str) -> bool:
    """True for "Section 6.2(b) authorising...", "Schedule 3;", TOC entries."""
    keyword = _KEYWORD_HEADING.match(stripped)
    if not keyword:
        return False
    rest = keyword.group("rest").strip()
    if stripped.endswith((";", ",")):
        return True
    if rest.startswith("(") or (rest[:1].islower()):
        return True
    if _REFERENCE_WORDS.match(rest):
        return True
    if rest in {".", ""} and stripped.endswith("."):
        return True
    return len(rest.split()) >= 2 and bool(_TOC_ENTRY.search(rest))


def _match_heading(line: str) -> tuple[int, str, str] | None:
    """Return ``(level, title, number)`` when a line looks like a heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 160 or PAGE_MARKER_RE.fullmatch(stripped):
        return None
    if _is_cross_reference(stripped):
        return None
    for level, pattern in _HEADING_PATTERNS:
        match = pattern.match(stripped)
        if not match:
            continue
        title = match.group("title").strip()
        if level == 2 and _TOC_ENTRY.search(title) and len(title.split()) >= 3:
            return None
        number = (match.groupdict().get("num") or "").strip()
        if not number:
            found = _NUMBER_IN_HEADING.search(title)
            number = found.group(1) if found else ""
        return level, title, number
    words = stripped.split()
    if (
        _CAPS_HEADING.match(stripped)
        and 1 <= len(words) <= 12
        and sum(ch.isalpha() for ch in stripped) >= 4
        and not stripped.endswith(",")
    ):
        return 1, stripped.title() if stripped.isupper() else stripped, ""
    return None


def split_into_sections(pages: list[str], min_body_chars: int = 160) -> list[Section]:
    """Split page text into sections, tracking the pages each section spans.

    A heading whose body is shorter than ``min_body_chars`` (a Part title
    followed immediately by its first Section, say) is folded into the next
    section rather than emitted as a fragment, so no chunk is a bare heading.

    Args:
        pages: Per-page cleaned text, 0-indexed here, 1-indexed in citations.
        min_body_chars: Sections shorter than this are carried forward.

    Returns:
        Ordered sections. Text before the first heading becomes a section
        with an empty heading.
    """
    sections: list[Section] = []
    heading, number, level = "", "", 1
    lines: list[str] = []
    page_start = page_end = 1
    carry: list[str] = []

    def flush() -> None:
        nonlocal carry
        body = "\n".join(lines).strip()
        if not body and not heading:
            return
        if len(body) < min_body_chars and heading:
            carry.append(f"{heading}\n{body}".strip())
            return
        prefix = "\n".join(carry).strip()
        carry = []
        text = f"{prefix}\n\n{body}".strip() if prefix else body
        sections.append(
            Section(
                heading=heading,
                text=text,
                page_start=page_start,
                page_end=page_end,
                level=level,
                number=number,
            )
        )

    for page_index, page_text in enumerate(pages):
        page_number = page_index + 1
        if lines and any(line.strip() for line in lines):
            lines.append(PAGE_MARKER.format(page_number))
        for line in page_text.splitlines():
            match = _match_heading(line)
            if match is not None:
                flush()
                level, heading, number = match
                lines = []
                page_start = page_end = page_number
                continue
            lines.append(line)
            if line.strip():
                page_end = page_number
    flush()
    if carry:
        tail = "\n".join(carry).strip()
        if sections:
            sections[-1].text = f"{sections[-1].text}\n\n{tail}".strip()
        else:
            sections.append(Section(heading="", text=tail, page_start=1, page_end=len(pages)))
    return [s for s in sections if s.text.strip()]
