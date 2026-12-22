"""Ready-built copies of the library, so a new server is useful in minutes.

Building the library from the regulators' websites takes hours: every
document is downloaded, read (with OCR where needed) and embedded. A snapshot
is the finished result — documents, passages and their vectors — in one
compressed SQLite file.

* ``export_snapshot`` writes one from any database (SQLite or PostgreSQL).
* ``import_snapshot`` loads one into an empty database of either kind.
* ``seed_if_empty`` is what servers call on first boot: when the database has
  no documents and ``SEED_URL`` is set, it loads the published snapshot before
  the first update, which then only has to fetch what changed since.

The GitHub Actions updater publishes a fresh snapshot after every run, so the
published copy stays current even when no server is running.

Private and operational tables (feedback, sync history, locks) are never
included.
"""

from __future__ import annotations

import gzip
import hashlib
import logging
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import Engine, Table, create_engine, func, inspect, select, text

from src.config import Settings
from src.db.models import Base, Document
from src.db.session import Database

logger = logging.getLogger(__name__)

#: Tables copied into a snapshot, in insert order (parents first).
SNAPSHOT_TABLES = ("documents", "chunks", "corpus_events")
BATCH_ROWS = 1000


class SnapshotError(RuntimeError):
    """A snapshot could not be written or loaded."""


def _tables() -> list[Table]:
    return [Base.metadata.tables[name] for name in SNAPSHOT_TABLES]


def sha256_of(path: Path) -> str:
    """SHA-256 of a file, in hexadecimal."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_library(
    source: Engine, target: Engine, leave_out: dict[str, set[str]] | None = None
) -> dict[str, int]:
    """Copy the library's tables from ``source`` to ``target`` in one transaction.

    Only columns present on both sides are copied, so a snapshot written by an
    older or newer version still loads; columns it lacks, and those named in
    ``leave_out`` (by table), get their defaults.
    """
    tables = _tables()
    skipped = leave_out or {}
    counts: dict[str, int] = {}
    source_columns = {
        name: {c["name"] for c in inspect(source).get_columns(name)}
        for name in SNAPSHOT_TABLES
        if inspect(source).has_table(name)
    }
    if "documents" not in source_columns or "chunks" not in source_columns:
        raise SnapshotError("the snapshot does not contain a library")
    with source.connect() as reader, target.begin() as writer:
        for table in tables:
            available = source_columns.get(table.name, set()) - skipped.get(table.name, set())
            columns = [c for c in table.columns if c.name in available]
            counts[table.name] = 0
            if not columns:
                continue
            result = reader.execution_options(yield_per=BATCH_ROWS).execute(select(*columns))
            for batch in result.partitions():
                writer.execute(table.insert(), [dict(row._mapping) for row in batch])
                counts[table.name] += len(batch)
        if target.dialect.name == "postgresql":
            _reset_sequences(writer, tables)
    return counts


def _reset_sequences(connection: Any, tables: list[Table]) -> None:
    """Move PostgreSQL id sequences past the copied rows."""
    for table in tables:
        for column in table.primary_key.columns:
            if column.autoincrement is True:
                connection.execute(
                    text(
                        f"SELECT setval(pg_get_serial_sequence('{table.name}', '{column.name}'), "
                        f"COALESCE((SELECT MAX({column.name}) FROM {table.name}), 0) + 1, false)"
                    )
                )


def export_snapshot(db: Database, out: Path) -> dict[str, Any]:
    """Write the library in ``db`` to ``out`` (gzip-compressed SQLite).

    A ``<out>.sha256`` file is written next to it. Both are replaced
    atomically, so a reader never sees a half-written snapshot.

    Returns:
        Row counts, size in bytes and the checksum.

    Raises:
        SnapshotError: The library is empty.
    """
    if not _document_count(db):
        raise SnapshotError("the library is empty; nothing to export")
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        plain = Path(tmp) / "library.sqlite"
        target = create_engine(f"sqlite:///{plain}")
        try:
            Base.metadata.create_all(target, tables=_tables())
            counts = copy_library(db.engine, target)
            with target.connect() as connection:
                connection.execution_options(isolation_level="AUTOCOMMIT").exec_driver_sql("VACUUM")
        finally:
            target.dispose()
        packed = Path(tmp) / "library.sqlite.gz"
        with plain.open("rb") as src, gzip.open(packed, "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        checksum = sha256_of(packed)
        packed.replace(out)
    Path(f"{out}.sha256").write_text(f"{checksum}  {out.name}\n", encoding="utf-8")
    return {"tables": counts, "bytes": out.stat().st_size, "sha256": checksum}


def _fetch(source: str, dest: Path, timeout: float) -> str | None:
    """Download or copy ``source`` to ``dest``; return its published checksum if any."""
    if not source.startswith(("http://", "https://")):
        path = Path(source)
        if not path.is_file():
            raise SnapshotError(f"no snapshot file at {path}")
        shutil.copyfile(path, dest)
        sidecar = Path(f"{path}.sha256")
        return sidecar.read_text(encoding="utf-8").split()[0] if sidecar.is_file() else None
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        with client.stream("GET", source) as response:
            if response.status_code == 404:
                raise SnapshotError("no snapshot has been published yet")
            response.raise_for_status()
            with dest.open("wb") as handle:
                for block in response.iter_bytes(1 << 20):
                    handle.write(block)
        sidecar_response = client.get(f"{source}.sha256")
        if sidecar_response.status_code == 200 and sidecar_response.text.strip():
            return sidecar_response.text.split()[0]
    return None


def _document_count(db: Database) -> int:
    with db.session() as session:
        return int(session.execute(select(func.count()).select_from(Document)).scalar_one())


def import_snapshot(db: Database, source: str, timeout: float = 900.0) -> dict[str, int]:
    """Load the snapshot at ``source`` (URL or file path) into an empty ``db``.

    The download is checked against the published ``.sha256`` when there is
    one. Nothing is written unless the whole snapshot loads.

    Raises:
        SnapshotError: The database already has documents, the snapshot is
            missing, corrupt or not a library.
    """
    if _document_count(db):
        raise SnapshotError("the database already has documents; refusing to overwrite")
    with tempfile.TemporaryDirectory() as tmp:
        packed = Path(tmp) / "library.sqlite.gz"
        expected = _fetch(source, packed, timeout)
        if expected and sha256_of(packed) != expected:
            raise SnapshotError("the snapshot is corrupt (checksum mismatch)")
        plain = Path(tmp) / "library.sqlite"
        try:
            with gzip.open(packed, "rb") as src, plain.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
        except (OSError, EOFError) as exc:
            raise SnapshotError(f"the snapshot could not be unpacked: {exc}") from exc
        engine = create_engine(f"sqlite:///{plain}")
        try:
            counts = copy_library(engine, db.engine)
        finally:
            engine.dispose()
    db.bump_corpus_version()
    return counts


def seed_if_empty(
    db: Database, settings: Settings, retries: int = 2, retry_delay: float = 60.0
) -> dict[str, int] | None:
    """Load the published snapshot when the database has no documents yet.

    Never raises: if the snapshot cannot be loaded the first update simply
    builds the library from the regulators' websites instead.
    """
    if not settings.seed_url:
        return None
    try:
        if _document_count(db):
            return None
        logger.info("empty library: loading the published snapshot from %s", settings.seed_url)
        for attempt in range(retries + 1):
            try:
                counts = import_snapshot(db, settings.seed_url)
                break
            except SnapshotError as exc:
                # A checksum mismatch usually means the snapshot was being
                # replaced while we downloaded it: try again shortly.
                if "checksum" not in str(exc) or attempt == retries:
                    raise
                time.sleep(retry_delay)
    except Exception as exc:
        logger.warning("could not load the published snapshot (%s); building from source", exc)
        return None
    logger.info("loaded the published snapshot: %s", counts)
    return counts
