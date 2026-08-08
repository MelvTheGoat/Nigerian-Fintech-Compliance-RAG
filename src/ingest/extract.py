"""Text extraction that preserves the section structure of regulation.

Regulation is hierarchical (Part -> section -> subsection) and the hierarchy is
what people cite. Extraction therefore does two things: pull text out of the
container format (PDF, Markdown, plain text), and recover headings with the
page they appear on so that a chunk can say "s.40, p.12" and be right.

Metadata (issuer, effective date, canonical URL) comes from either YAML front
matter in a Markdown file or a ``manifest.yaml`` sitting in the corpus
directory. Keeping it in the corpus directory is what makes ``--corpus``
swappable without code changes.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import yaml

from src.ingest.schema import ParsedDocument, Section

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}
MANIFEST_NAME = "manifest.yaml"

# Heading patterns, most specific first. Each entry is (level, compiled regex).
# The regexes are deliberately conservative: a false positive splits a clause in
# half, which is exactly the failure mode we are trying to avoid.
_HEADING_PATTERNS: list[tuple[int, re.Pattern[str]]] = [
    # Markdown headings: "## 40. Notification of breach"
    (0, re.compile(r"^#\s+(?P<title>.+?)\s*$")),
    (1, re.compile(r"^##\s+(?P<title>.+?)\s*$")),
    (2, re.compile(r"^###\s+(?P<title>.+?)\s*$")),
    # "PART III - REGISTRATION" / "CHAPTER 2" / "SCHEDULE 1"
    (
        0,
        re.compile(
            r"^(?P<title>(?:PART|CHAPTER|SCHEDULE)\s+[IVXLCDM0-9]+[A-Z]?\b.*?)\s*$",
        ),
    ),
    # "Section 40. Notification of personal data breach"
    (1, re.compile(r"^(?P<title>Section\s+(?P<num>\d{1,3}[A-Za-z]?)\b.*?)\s*$")),
    # "4.2 Tiered KYC requirements" (numbered guideline clause)
    (2, re.compile(r"^(?P<title>(?P<num>\d{1,2}(?:\.\d{1,2}){1,3})\.?\s+\S.*?)\s*$")),
    # "40. Notification of personal data breach" - statute style. Requires the
    # text after the number to start with a capital letter, so that ordinary
    # sentences ending in "... 12. The" do not match.
    (1, re.compile(r"^(?P<title>(?P<num>\d{1,3})\.\s+[A-Z]\S.*?)\s*$")),
]

# Lines that are page furniture rather than content.
_NOISE_PATTERNS = [
    re.compile(r"^\s*\d{1,4}\s*$"),  # bare page number
    re.compile(r"^\s*Page\s+\d+\s*(of\s+\d+)?\s*$", re.I),
    re.compile(r"^\s*[-–—_=]{3,}\s*$"),  # rules / separators
]

_NUMBER_IN_HEADING = re.compile(r"(\d{1,3}(?:\.\d{1,3})*)")


def _slugify(value: str) -> str:
    """Turn a filename into a stable, citation-friendly identifier."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return slug or "document"


def _is_noise(line: str) -> bool:
    """True when a line is page furniture (page numbers, rules)."""
    return any(pattern.match(line) for pattern in _NOISE_PATTERNS)


def _clean_page_text(text: str) -> str:
    """Normalise whitespace and repair words hyphenated across line breaks."""
    # Join words split across a line break: "notifica-\ntion" -> "notification".
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = [line.rstrip() for line in text.splitlines()]
    kept = [line for line in lines if not _is_noise(line)]
    cleaned = "\n".join(kept)
    # Collapse runs of blank lines but keep paragraph breaks.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    # Collapse runs of spaces produced by PDF column layout.
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def _read_pdf_pages(path: Path) -> list[str]:
    """Extract per-page text from a PDF, one string per page."""
    from pypdf import PdfReader  # imported lazily: only needed for PDF corpora

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as exc:  # pragma: no cover - depends on the PDF
            logger.warning("page %d of %s failed to extract: %s", page_number, path.name, exc)
            raw = ""
        pages.append(_clean_page_text(raw))
    return pages


def _split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Split optional YAML front matter from a Markdown/text document."""
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    try:
        meta = yaml.safe_load(parts[1]) or {}
    except yaml.YAMLError:
        return {}, text
    if not isinstance(meta, dict):
        return {}, text
    return meta, parts[2].lstrip("\n")


def _read_text_pages(path: Path) -> tuple[dict[str, Any], list[str]]:
    """Read a Markdown/plain-text document.

    Plain text has no pages. We synthesise page boundaries every
    ``_LINES_PER_PSEUDO_PAGE`` lines so that citations still carry a stable,
    reproducible locator instead of always saying "p.1".
    """
    raw = path.read_text(encoding="utf-8", errors="replace")
    meta, body = _split_front_matter(raw)
    lines = _clean_page_text(body).splitlines()
    pages: list[str] = []
    for start in range(0, max(len(lines), 1), _LINES_PER_PSEUDO_PAGE):
        pages.append("\n".join(lines[start : start + _LINES_PER_PSEUDO_PAGE]))
    return meta, pages or [""]


_LINES_PER_PSEUDO_PAGE = 45


def _match_heading(line: str) -> tuple[int, str, str] | None:
    """Return ``(level, title, number)`` when a line looks like a heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 160:
        return None
    for level, pattern in _HEADING_PATTERNS:
        match = pattern.match(stripped)
        if not match:
            continue
        title = match.group("title").strip()
        number = ""
        if "num" in (match.groupdict() or {}):
            number = (match.group("num") or "").strip()
        if not number:
            found = _NUMBER_IN_HEADING.search(title)
            number = found.group(1) if found else ""
        return level, title, number
    return None


def split_into_sections(pages: list[str]) -> list[Section]:
    """Split page text into sections, tracking the page each section spans.

    Args:
        pages: Per-page cleaned text, 0-indexed in the list, 1-indexed for
            citation purposes.

    Returns:
        Ordered sections. Text before the first heading becomes a preamble
        section with an empty heading.
    """
    sections: list[Section] = []
    current_heading = ""
    current_number = ""
    current_level = 1
    current_lines: list[str] = []
    current_page_start = 1
    current_page_end = 1

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if not body and not current_heading:
            return
        sections.append(
            Section(
                heading=current_heading,
                text=body,
                page_start=current_page_start,
                page_end=current_page_end,
                level=current_level,
                number=current_number,
            )
        )

    for page_index, page_text in enumerate(pages):
        page_number = page_index + 1
        for line in page_text.splitlines():
            heading = _match_heading(line)
            if heading is not None:
                flush()
                current_level, current_heading, current_number = heading
                current_lines = []
                current_page_start = page_number
                current_page_end = page_number
                continue
            current_lines.append(line)
            current_page_end = page_number

    flush()
    return [s for s in sections if s.text.strip() or s.heading]


def _load_manifest(corpus_dir: Path) -> dict[str, dict[str, Any]]:
    """Load per-file metadata from ``manifest.yaml`` if present."""
    manifest_path = corpus_dir / MANIFEST_NAME
    if not manifest_path.exists():
        return {}
    try:
        data = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        logger.warning("could not parse %s: %s", manifest_path, exc)
        return {}
    documents = data.get("documents", data)
    if not isinstance(documents, dict):
        return {}
    return {str(k): dict(v) for k, v in documents.items() if isinstance(v, dict)}


def load_document(
    path: Path,
    corpus_dir: Path | None = None,
    manifest: dict[str, dict[str, Any]] | None = None,
) -> ParsedDocument:
    """Parse one document into a :class:`ParsedDocument`.

    Args:
        path: File to parse. ``.pdf``, ``.md`` and ``.txt`` are supported.
        corpus_dir: Root used to compute the recorded relative path.
        manifest: Optional pre-loaded corpus manifest.

    Returns:
        The parsed document with sections and metadata attached.

    Raises:
        ValueError: If the file extension is not supported.
    """
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"unsupported document type: {path.name}")

    corpus_dir = corpus_dir or path.parent
    manifest = manifest if manifest is not None else _load_manifest(corpus_dir)

    if suffix == ".pdf":
        front_matter: dict[str, Any] = {}
        pages = _read_pdf_pages(path)
    else:
        front_matter, pages = _read_text_pages(path)

    # manifest.yaml wins over front matter, so a corpus curator can correct
    # metadata without editing the documents themselves.
    meta: dict[str, Any] = {**front_matter, **manifest.get(path.name, {})}

    sections = split_into_sections(pages)
    doc_id = str(meta.get("doc_id") or _slugify(path.stem))

    try:
        source_path = str(path.relative_to(corpus_dir))
    except ValueError:
        source_path = path.name

    return ParsedDocument(
        doc_id=doc_id,
        title=str(meta.get("title") or path.stem.replace("_", " ").replace("-", " ").title()),
        source_path=source_path,
        issuer=str(meta.get("issuer", "")),
        doc_type=str(meta.get("doc_type", "")),
        effective_date=str(meta.get("effective_date", "")),
        source_url=str(meta.get("source_url", "")),
        authoritative=bool(meta.get("authoritative", False)),
        n_pages=len(pages),
        sections=sections,
    )


def load_corpus(corpus_dir: Path) -> list[ParsedDocument]:
    """Parse every supported document in ``corpus_dir``.

    Args:
        corpus_dir: Directory containing source documents and an optional
            ``manifest.yaml``.

    Returns:
        Documents sorted by filename, so index builds are reproducible.

    Raises:
        FileNotFoundError: If the directory does not exist.
    """
    if not corpus_dir.exists():
        raise FileNotFoundError(f"corpus directory not found: {corpus_dir}")

    manifest = _load_manifest(corpus_dir)
    documents: list[ParsedDocument] = []
    for path in sorted(corpus_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if path.name == MANIFEST_NAME:
            continue
        try:
            documents.append(load_document(path, corpus_dir=corpus_dir, manifest=manifest))
        except Exception as exc:  # keep going: one bad PDF must not kill a build
            logger.error("failed to parse %s: %s", path.name, exc)
    return documents
