"""A finished search index on disk, opened instead of rebuilt.

Building a :class:`~src.retrieval.index.CorpusIndex` from the database reads
every passage and tokenises it for the keyword index, which takes tens of
seconds. The result depends only on the library, so it can be built once and
saved. Opening a saved index maps its files into memory: it is ready in about
a second, shares memory between processes and gives exactly the same results.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any, overload

import bm25s
import numpy as np

from src.retrieval.index import CorpusIndex, DocumentInfo

#: Raised when the files change shape; an index of another format is not opened.
INDEX_FORMAT = 1

_ARRAYS = (
    "doc_index",
    "ordinals",
    "page_starts",
    "page_ends",
    "vectors",
    "has_vector",
    "text_keys",
)
_STRINGS = ("chunk_ids", "sections", "section_numbers", "texts")


class IndexFormatError(RuntimeError):
    """The saved index was written by an incompatible version."""


class PackedStrings(Sequence[str]):
    """Many strings in one file, decoded only when read."""

    def __init__(self, blob: np.ndarray, offsets: np.ndarray) -> None:
        """Wrap UTF-8 bytes and the ``n + 1`` offsets that delimit each string."""
        self._blob = blob
        self._offsets = offsets

    def __len__(self) -> int:
        return len(self._offsets) - 1

    @overload
    def __getitem__(self, i: int) -> str: ...
    @overload
    def __getitem__(self, i: slice) -> list[str]: ...
    def __getitem__(self, i: int | slice) -> str | list[str]:
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        n = len(self)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(i)
        return self._blob[int(self._offsets[i]) : int(self._offsets[i + 1])].tobytes().decode()

    @staticmethod
    def write(folder: Path, name: str, strings: Iterable[str]) -> None:
        """Write ``strings`` as ``<name>.bytes.npy`` and ``<name>.offsets.npy``."""
        encoded = [s.encode() for s in strings]
        offsets = np.zeros(len(encoded) + 1, dtype=np.int64)
        np.cumsum([len(e) for e in encoded], out=offsets[1:])
        # One spare byte: an empty file cannot be mapped into memory.
        blob = np.frombuffer(b"".join(encoded) + b"\0", dtype=np.uint8)
        np.save(folder / f"{name}.bytes.npy", blob)
        np.save(folder / f"{name}.offsets.npy", offsets)

    @classmethod
    def open(cls, folder: Path, name: str) -> PackedStrings:
        """Map strings written by :meth:`write`."""
        return cls(
            np.load(folder / f"{name}.bytes.npy", mmap_mode="r"),
            np.load(folder / f"{name}.offsets.npy", mmap_mode="r"),
        )


def save_index(index: CorpusIndex, folder: Path) -> None:
    """Write ``index`` to ``folder`` (created if missing)."""
    if not len(index):
        raise ValueError("the index is empty")
    folder.mkdir(parents=True, exist_ok=True)
    for name in _ARRAYS:
        np.save(folder / f"{name}.npy", getattr(index, name))
    for name in _STRINGS:
        PackedStrings.write(folder, name, getattr(index, name))
    index.bm25.save(str(folder / "bm25"), show_progress=False)
    documents: list[dict[str, Any]] = [asdict(d) for d in index.documents]
    for doc in documents:
        published = doc["published_date"]
        doc["published_date"] = published.isoformat() if published else None
    header = {
        "format": INDEX_FORMAT,
        "version": index.version,
        "embedder_id": index.embedder_id,
        "documents": documents,
    }
    (folder / "index.json").write_text(json.dumps(header, ensure_ascii=False), encoding="utf-8")


def open_index(folder: Path) -> CorpusIndex:
    """Open an index written by :func:`save_index`.

    Raises:
        IndexFormatError: It was written in another format.
    """
    header = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    if header.get("format") != INDEX_FORMAT:
        raise IndexFormatError(f"index format {header.get('format')}, expected {INDEX_FORMAT}")
    documents = [
        DocumentInfo(
            **{
                **doc,
                "published_date": date.fromisoformat(doc["published_date"])
                if doc["published_date"]
                else None,
            }
        )
        for doc in header["documents"]
    ]
    arrays: dict[str, Any] = {
        name: np.load(folder / f"{name}.npy", mmap_mode="r") for name in _ARRAYS
    }
    strings: dict[str, Any] = {name: PackedStrings.open(folder, name) for name in _STRINGS}
    return CorpusIndex(
        version=int(header["version"]),
        embedder_id=header["embedder_id"],
        documents=documents,
        bm25=bm25s.BM25.load(str(folder / "bm25"), mmap=True, show_progress=False),
        **arrays,
        **strings,
    )
