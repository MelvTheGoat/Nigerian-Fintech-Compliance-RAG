"""Serving the published library directly, for hosts that sleep when idle.

A server normally keeps its own database and updates it itself. That needs a
disk and a process that is always on. Free and pay-per-use hosts offer
neither: the server is stopped when nobody is using it and starts again, from
nothing, for the next visitor.

For those, the GitHub Actions updater also publishes the library *ready to
serve*: the documents with the finished search index beside them, in one
archive. In this mode (``LIBRARY_MODE=published``) the server loads the
archive before it accepts visitors, so every start has the latest library
within seconds, and it looks for a newer one while it runs. Search uses the
same vectors, models and code as any other server: the answers are the same.

Nothing a visitor does is kept beyond the server's lifetime; ratings are
written to the log instead.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tarfile
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

import httpx
from sqlalchemy import create_engine, insert, select

from src.db.models import Base, Feedback, KeyValue
from src.db.session import CORPUS_VERSION_KEY, Database
from src.retrieval.index import CorpusIndex
from src.retrieval.storage import open_index, save_index
from src.sync.snapshot import SnapshotError, copy_library, sha256_of

logger = logging.getLogger(__name__)

DATABASE_FILE = "library.db"
INDEX_FOLDER = "index"


def export_published(db: Database, embedder_id: str, out: Path) -> dict[str, Any]:
    """Write the ready-to-serve library in ``db`` to ``out`` (``.tar.gz``).

    A ``<out>.sha256`` file is written next to it.

    Raises:
        SnapshotError: The library is empty.
    """
    # Time only moves forward, so a later library always has a higher version,
    # whichever machine built it.
    version = int(time.time())
    index = CorpusIndex.load(db, embedder_id)
    if not len(index):
        raise SnapshotError("the library is empty; nothing to export")
    index.version = version
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "library"
        save_index(index, root / INDEX_FOLDER)
        target = create_engine(f"sqlite:///{root / DATABASE_FILE}")
        try:
            Base.metadata.create_all(target)
            # The vectors are in the index already.
            counts = copy_library(db.engine, target, leave_out={"chunks": {"embedding"}})
            with target.begin() as connection:
                connection.execute(
                    insert(KeyValue).values(key=CORPUS_VERSION_KEY, value=str(version))
                )
            with target.connect() as connection:
                connection.execution_options(isolation_level="AUTOCOMMIT").exec_driver_sql("VACUUM")
        finally:
            target.dispose()
        packed = Path(tmp) / "packed.tar.gz"
        with tarfile.open(packed, "w:gz", compresslevel=6) as archive:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    archive.add(path, arcname=str(path.relative_to(root)))
        checksum = sha256_of(packed)
        packed.replace(out)
    Path(f"{out}.sha256").write_text(f"{checksum}  {out.name}\n", encoding="utf-8")
    return {
        "tables": counts,
        "passages": len(index),
        "vectors": index.n_vectors,
        "bytes": out.stat().st_size,
        "sha256": checksum,
    }


class _HashingReader:
    """Passes a byte stream through while computing its SHA-256."""

    def __init__(self, blocks: Iterator[bytes]) -> None:
        self._blocks = blocks
        self._buffer = b""
        self._digest = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        while size < 0 or len(self._buffer) < size:
            block = next(self._blocks, b"")
            if not block:
                break
            self._digest.update(block)
            self._buffer += block
        if size < 0:
            size = len(self._buffer)
        data, self._buffer = self._buffer[:size], self._buffer[size:]
        return data

    def hexdigest(self) -> str:
        """Checksum of everything, including what the reader did not need."""
        while self.read(1 << 20):
            pass
        return self._digest.hexdigest()


class PublishedLibrary:
    """Fetches the published library and keeps ``db`` and the index on it."""

    def __init__(self, db: Database, source: str, folder: Path, timeout: float = 120.0) -> None:
        """Prepare to serve ``source`` (URL or file path), unpacked under ``folder``."""
        self.db = db
        self.source = source
        self.folder = folder
        self.timeout = timeout
        self.checksum = ""
        self._current: Path | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()

    # -------------------------------------------------------------- fetching
    @contextmanager
    def _stream(self) -> Iterator[Iterator[bytes]]:
        if not self.source.startswith(("http://", "https://")):
            path = Path(self.source)
            if not path.is_file():
                raise SnapshotError(f"no published library at {path}")
            with path.open("rb") as handle:
                yield iter(lambda: handle.read(1 << 20), b"")
            return
        with (
            httpx.Client(follow_redirects=True, timeout=self.timeout) as client,
            client.stream("GET", self.source) as response,
        ):
            response.raise_for_status()
            yield response.iter_bytes(1 << 20)

    def _published_checksum(self) -> str:
        if not self.source.startswith(("http://", "https://")):
            text = Path(f"{self.source}.sha256").read_text(encoding="utf-8")
        else:
            response = httpx.get(f"{self.source}.sha256", follow_redirects=True, timeout=30)
            response.raise_for_status()
            text = response.text
        return text.split()[0]

    def refresh(self) -> bool:
        """Switch to the published library if it is not the one being served.

        The archive is unpacked while it downloads and used only if its
        checksum is right, so a failed download changes nothing.

        Returns:
            True when a new library was loaded.
        """
        with self._lock:
            expected = self._published_checksum()
            if expected == self.checksum:
                return False
            started = time.perf_counter()
            self.folder.mkdir(parents=True, exist_ok=True)
            fresh = Path(tempfile.mkdtemp(dir=self.folder, prefix="library-"))
            try:
                with self._stream() as blocks:
                    reader = _HashingReader(blocks)
                    stream: IO[bytes] = reader  # type: ignore[assignment]
                    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
                        archive.extractall(fresh, filter="data")
                    if reader.hexdigest() != expected:
                        raise SnapshotError("the published library is corrupt (checksum mismatch)")
                replacement = Database(f"sqlite:///{fresh / DATABASE_FILE}")
                _keep_visitor_rows(self.db, replacement)
                open_index(fresh / INDEX_FOLDER)  # usable, before anything is switched
            except BaseException:
                shutil.rmtree(fresh, ignore_errors=True)
                raise
            previous, self._current = self._current, fresh
            self.db.become(replacement)
            self.checksum = expected
            if previous is not None:
                # Searches in progress keep the files they have open.
                shutil.rmtree(previous, ignore_errors=True)
            logger.info("published library loaded in %.1fs", time.perf_counter() - started)
            return True

    def load_index(self, _embedder_id: str = "") -> CorpusIndex:
        """Open the search index of the library being served."""
        if self._current is None:
            raise SnapshotError("the published library has not been loaded yet")
        return open_index(self._current / INDEX_FOLDER)

    # -------------------------------------------------------------- lifetime
    def load_first(self, attempts: int = 4, delay: float = 5.0) -> None:
        """Load the library on start, waiting out a short interruption.

        A new library replaces the old one in two steps (archive, checksum),
        so a start in between sees them disagree for a few seconds.
        """
        for attempt in range(1, attempts + 1):
            try:
                self.refresh()
                return
            except Exception as exc:
                if attempt == attempts:
                    raise
                logger.warning("published library not loaded (%s); trying again", exc)
                self._stop.wait(delay)

    def watch(self, on_change: Any, interval_seconds: float) -> None:
        """Look for a newer library every ``interval_seconds`` in the background."""

        def loop() -> None:
            while not self._stop.wait(interval_seconds):
                try:
                    if self.refresh():
                        on_change()
                except Exception as exc:
                    logger.warning("could not check for a newer library: %s", exc)

        threading.Thread(target=loop, name="published-library", daemon=True).start()

    def stop(self) -> None:
        """Stop looking for newer libraries."""
        self._stop.set()


def _keep_visitor_rows(old: Database, new: Database) -> None:
    """Carry ratings and today's question count over to a newer library."""
    with old.engine.connect() as reader, new.engine.begin() as writer:
        for table, condition in (
            (Feedback.__table__, None),
            (KeyValue.__table__, KeyValue.key != CORPUS_VERSION_KEY),
        ):
            query = select(table) if condition is None else select(table).where(condition)
            rows = [dict(row._mapping) for row in reader.execute(query)]
            if rows:
                writer.execute(table.insert(), rows)  # type: ignore[attr-defined]


def describe_feedback(feedback: dict[str, Any]) -> str:
    """One log line for a rating, since this mode has nowhere lasting to keep it."""
    return "feedback " + json.dumps(feedback, ensure_ascii=False, default=str)
