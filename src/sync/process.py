"""Turning a downloaded file into chunks.

This runs in worker processes (PDFium is not thread-safe, and OCR is CPU
bound), so it takes and returns plain data only.
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.ingest.chunking import chunk_sections
from src.ingest.extract import extract_html, extract_pdf, split_into_sections
from src.ingest.schema import DocumentMeta

logger = logging.getLogger(__name__)

#: Bump whenever extraction, sectioning or chunking changes in a way that
#: should reach documents already in the corpus. The next sync re-processes
#: every document stamped with an older version (from the stored copy when
#: one is kept), reusing the vectors of passages whose text did not change.
EXTRACTOR_VERSION = 3

# Each worker process OCRs one page at a time; letting Tesseract spawn its own
# thread pool on top of that oversubscribes the CPU.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")


def process_file(
    path: str,
    media_type: str,
    meta: dict[str, Any],
    ocr: bool = True,
    ocr_max_pages: int = 150,
) -> dict[str, Any]:
    """Extract, section and chunk one file.

    Args:
        path: Local path of the downloaded file.
        media_type: ``pdf`` or ``html``.
        meta: :class:`DocumentMeta` fields.
        ocr: Allow OCR for scanned pages.
        ocr_max_pages: OCR page cap per document.

    Returns:
        ``{"ok": True, "chunks": [...], "n_pages", "method", "text_chars",
        "title_guess"}`` or ``{"ok": False, "error": "..."}``.
    """
    try:
        if media_type == "html":
            extracted = extract_html(Path(path).read_text(encoding="utf-8", errors="replace"))
        else:
            extracted = extract_pdf(Path(path), ocr=ocr, ocr_max_pages=ocr_max_pages)
        sections = split_into_sections(extracted.pages)
        chunks = chunk_sections(DocumentMeta(**meta), sections)
        return {
            "ok": True,
            "chunks": [asdict(chunk) for chunk in chunks],
            "n_pages": len(extracted.pages),
            "method": extracted.method,
            "text_chars": extracted.n_chars,
            "title_guess": extracted.title_guess,
            "extractor_version": EXTRACTOR_VERSION,
        }
    except Exception as exc:  # one bad file must never stop a sync
        logger.warning("processing %s failed: %s", path, exc)
        # Shown in the update history: name the file, not where the server keeps it.
        reason = str(exc).replace(str(path), Path(path).name)
        return {"ok": False, "error": f"{type(exc).__name__}: {reason}"}
