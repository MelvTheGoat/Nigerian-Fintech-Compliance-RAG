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
import unicodedata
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
    # Table-of-contents entries: "2.1 Scope ............... 14". The headings
    # they list appear again in the body, where they matter.
    re.compile(r"^.{0,200}?(?:[.…·_]\s*){5,}\s*[\divxlcdm]{1,4}\s*$", re.I),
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


_VOWELS = frozenset("aeiouyAEIOUY")
_TOKEN_TRIM = ".,;:()[]{}\"'“”‘’!?-–—*•|"
_CASE_FLIP = re.compile(r"[a-z]{2,}[A-Z]{3,}")
#: A text-layer page with more garbled text than this is re-read with OCR.
GARBLED_PAGE_RATIO = 0.3
#: Lines with more garbled text than this are dropped (OCR'd contents leaders,
#: scanned signatures, stamp noise).
GARBLED_LINE_RATIO = 0.5


def _garbled_token(token: str) -> bool:
    if any(unicodedata.category(ch) == "Cc" for ch in token) or "\ufffd" in token:
        return True
    core = token.strip(_TOKEN_TRIM)
    letters = [ch for ch in core if ch.isalpha()]
    if len(core) >= 25 and len(letters) >= 0.8 * len(core) and "-" not in core and "/" not in core:
        return True  # run-together glyph soup or a dot-leader smear
    if (
        len(letters) >= 4
        and any(ch.islower() for ch in letters)
        and not any(ch in _VOWELS for ch in letters)
    ):
        return True  # "wkh", "fffcceeesss": no vowels in a lower-case word
    return len(core) >= 6 and bool(_CASE_FLIP.search(core))  # "opporWXQLWLHV"


def garbage_ratio(text: str) -> float:
    """Share of characters (in whitespace-separated tokens) that look garbled.

    Catches PDFs whose text layer maps glyphs to the wrong characters (a common
    fault in older CBN circulars, which then read like "6WUDWHJ\\ 1'(36"), and
    the smears OCR leaves on dot leaders and stamps. Ordinary English prose,
    tables of figures, acronyms and reference numbers all score near zero.
    """
    total = bad = 0
    for token in text.split():
        total += len(token)
        if _garbled_token(token):
            bad += len(token)
    return bad / total if total else 0.0


def drop_garbled_lines(text: str, min_chars: int = 20) -> str:
    """Remove lines that are mostly garbled; short lines are left alone."""
    kept = [
        line
        for line in text.splitlines()
        if len(line.strip()) < min_chars or garbage_ratio(line) <= GARBLED_LINE_RATIO
    ]
    return "\n".join(kept)


#: PDFium's mark for a hyphen at the end of a line.
BROKEN_WORD = "\ufffe"


def clean_page_text(text: str) -> str:
    """Normalise whitespace and drop page furniture.

    A word broken at a line end keeps a :data:`BROKEN_WORD` mark at the break;
    :func:`join_broken_words` settles it once the whole document is known.
    """
    text = text.replace("\r", "\n").replace("\u00ad", "")
    text = re.sub(r"[\u2028\u2029\x0c]", "\n", text)
    text = re.sub(r"(\w)-\n(\w)", rf"\1{BROKEN_WORD}\2", text)
    lines = [line.rstrip() for line in text.splitlines()]
    kept = [line for line in lines if not _is_noise(line)]
    cleaned = "\n".join(kept)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    # PDF line wraps often come out as blank-line gaps mid-sentence.
    cleaned = re.sub(r"(?<=[a-z,;(])\n\n(?=[a-z(])", "\n", cleaned)
    return cleaned.strip()


_BROKEN = re.compile(rf"(\w*){BROKEN_WORD}(\w*)")
#: Prefixes the regulators write with a hyphen: "non-bank", "sub-sector".
_HYPHENATED_PREFIXES = {"anti", "cross", "e", "inter", "intra", "multi", "non", "post", "pre"}
_HYPHENATED_PREFIXES |= {"re", "self", "semi", "sub"}


def join_broken_words(pages: list[str]) -> list[str]:
    """Rejoin words broken at a line end, keeping the hyphens that belong.

    "regu-/lation" loses its hyphen, "non-/settlement" does not. The document
    itself says which: how it spells the word elsewhere, or else whether the
    first half is a word in its own right.
    """
    if not any(BROKEN_WORD in page for page in pages):
        return pages
    joined: collections.Counter[str] = collections.Counter()
    hyphenated: collections.Counter[str] = collections.Counter()
    for page in pages:
        joined.update(re.findall(rf"(?<!{BROKEN_WORD})\b\w+\b(?!{BROKEN_WORD})", page.lower()))
        hyphenated.update(re.findall(r"\b\w+-\w+\b", page.lower()))

    def settle(match: re.Match[str]) -> str:
        first, second = match.groups()
        if not first or not second:
            return first + second
        whole, pair = (first + second).lower(), f"{first}-{second}".lower()
        if joined[whole] or hyphenated[pair]:
            keep = hyphenated[pair] > joined[whole]
        else:
            start = first.lower()
            keep = start in _HYPHENATED_PREFIXES or not start.isalpha() or joined[start] > 0
        return f"{first}-{second}" if keep else first + second

    return [_BROKEN.sub(settle, page) for page in pages]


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


@dataclass
class _Line:
    """One line of a page's text layer and where it sits on the page."""

    text: str
    left: float
    bottom: float
    right: float
    top: float


#: A label set in the margin beside its text: "3.6", "Section 3".
_CLAUSE_NUMBER = re.compile(r"^\d{1,2}(?:\.\d{1,2}){1,3}\.?$")
_PART_LABEL = re.compile(r"^(Section|Part|Chapter|Article)\s*(\d{1,3}|[IVXLC]{1,6})$", re.I)
#: Furthest a margin label sits from the text it belongs to, in points.
_LABEL_GAP = 90.0


def _page_lines(textpage: object, text: str) -> list[_Line]:
    """The lines of ``text`` with their positions, or ``[]`` if they do not match up."""
    import pypdfium2.raw as raw

    lines: list[_Line] = []
    current = _Line("", 0, 0, 0, 0)
    for index in range(textpage.count_chars()):  # type: ignore[attr-defined]
        char = chr(raw.FPDFText_GetUnicode(textpage, index))
        if char == "\r":
            continue
        if char == "\n":
            lines.append(current)
            current = _Line("", 0, 0, 0, 0)
            continue
        if not char.isspace():
            left, bottom, right, top = textpage.get_charbox(index)  # type: ignore[attr-defined]
            if not current.text.strip():
                current.left, current.bottom, current.right, current.top = left, bottom, right, top
            else:
                current.left = min(current.left, left)
                current.bottom = min(current.bottom, bottom)
                current.right = max(current.right, right)
                current.top = max(current.top, top)
        current.text += char
    lines.append(current)
    readings = text.replace("\r", "").split("\n")
    if len(readings) != len(lines):
        return []
    for line, reading in zip(lines, readings, strict=True):
        line.text = reading
    return lines


def place_margin_labels(lines: list[_Line]) -> list[str]:
    """Put clause numbers set in the margin back in front of their clause.

    Some CBN regulations are typeset so that the file stores each clause's text
    first and its number afterwards. Read in that order, every clause appears
    to carry the number of the one before it. The position on the page is
    unambiguous: a number belongs to the text that starts on the same line.
    """
    label_for: dict[int, int] = {}  # first line of a clause -> its label
    for index, line in enumerate(lines):
        label = line.text.strip()
        if not (_CLAUSE_NUMBER.match(label) or _PART_LABEL.match(label)):
            continue
        middle = (line.bottom + line.top) / 2
        same_row = [
            (other.left, i)
            for i, other in enumerate(lines)
            if i != index and other.text.strip() and other.bottom <= middle <= other.top
        ]
        if not same_row or min(same_row)[0] < line.left:
            continue  # nothing beside it, or it is a cell inside a table row
        left, target = min(same_row)
        if index < target:
            continue  # already ahead of its text
        words = lines[target].text
        is_text = sum(ch.isalpha() for ch in words) >= 0.6 * len(words.replace(" ", ""))
        if is_text and 0 <= left - line.right <= _LABEL_GAP and target not in label_for:
            label_for[target] = index

    moved = set(label_for.values())
    placed: list[str] = []
    for index, line in enumerate(lines):
        if index in moved:
            continue
        if index in label_for:
            label = lines[label_for[index]].text.strip()
            part = _PART_LABEL.match(label)
            if part:
                placed.append(f"{part.group(1)} {part.group(2)} {line.text.strip()}")
                continue
            placed.append(label)
        placed.append(line.text)
    return placed


def _read_page(textpage: object) -> str:
    """The text of one page, in reading order."""
    text = str(textpage.get_text_range() or "")  # type: ignore[attr-defined]
    labels = (line.strip() for line in text.splitlines())
    if any(_CLAUSE_NUMBER.match(line) or _PART_LABEL.match(line) for line in labels):
        lines = _page_lines(textpage, text)
        if lines:
            return "\r\n".join(place_margin_labels(lines))
    return text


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
                raw = _read_page(textpage)
                textpage.close()
            except Exception as exc:  # pragma: no cover - depends on the PDF
                logger.debug("page %d of %s failed: %s", index + 1, path.name, exc)
                raw = ""
            text = clean_page_text(raw)
            too_short = len(re.sub(r"\s", "", text)) < MIN_TEXT_CHARS_PER_PAGE
            if too_short or (len(text) >= 200 and garbage_ratio(text) > GARBLED_PAGE_RATIO):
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
                if _better_reading(ocr_text, pages[index]):
                    pages[index] = ocr_text
            method = "ocr" if len(ocr_targets) == len(pages) else "mixed"
    finally:
        pdf.close()

    pages = join_broken_words([drop_garbled_lines(page) for page in pages])
    pages = strip_running_lines(pages)
    return ExtractedText(pages=pages, method=method, title_guess=guess_title(pages))


def _better_reading(ocr_text: str, layer_text: str) -> bool:
    """True when the OCR reading of a page should replace the text layer."""
    if len(re.sub(r"\s", "", layer_text)) < MIN_TEXT_CHARS_PER_PAGE:
        return len(ocr_text) > len(layer_text)
    # The text layer was garbled: take OCR if it is cleaner and not much shorter.
    return garbage_ratio(ocr_text) < garbage_ratio(layer_text) and len(ocr_text) >= 0.5 * len(
        layer_text
    )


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


def _title_like(line: str, max_chars: int = 90) -> bool:
    letters = sum(ch.isalpha() for ch in line)
    return (
        0 < len(line) <= max_chars
        and letters >= 0.6 * len(line)
        and "@" not in line
        and garbage_ratio(line) < 0.2
    )


def guess_title(pages: list[str]) -> str:
    """Guess a document's title from its opening lines.

    Cover pages often set the title over several short lines ("Nigeria Data /
    Protection / Commission / Annual Report"), so the first block of short,
    title-like lines is joined. Falls back to the first substantial line.
    """
    for page in pages[:2]:
        block: list[str] = []
        for line in page.splitlines():
            candidate = line.strip("# ").strip()
            if not candidate:
                if block:
                    break
                continue
            if _title_like(candidate) and len(block) < 4:
                block.append(candidate)
            elif block:
                break
        title = re.sub(r"\s+", " ", " ".join(block)).strip()
        if 12 <= len(title) <= 200 and len(title.split()) >= 3:
            return title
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
