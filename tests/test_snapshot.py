"""Library snapshots: export, load into an empty database, seeding on boot."""

from __future__ import annotations

import dataclasses
import gzip
import threading
from pathlib import Path

import pytest
from sqlalchemy import func, select

from src.config import Settings
from src.db.models import Chunk, CorpusEvent, Document, Feedback
from src.db.session import Database
from src.sync.scheduler import SyncScheduler
from src.sync.snapshot import SnapshotError, export_snapshot, import_snapshot, seed_if_empty


def count(db: Database, model: type) -> int:
    with db.session() as session:
        return int(session.execute(select(func.count()).select_from(model)).scalar_one())


@pytest.fixture
def snapshot(synced_db: Database, tmp_path: Path) -> Path:
    with synced_db.session() as session:
        session.add(Feedback(question="private question", rating="up"))
    out = tmp_path / "out" / "library.sqlite.gz"
    result = export_snapshot(synced_db, out)
    assert result["tables"]["documents"] == count(synced_db, Document)
    return out


def test_snapshot_round_trip(snapshot: Path, synced_db: Database, tmp_path: Path) -> None:
    assert Path(f"{snapshot}.sha256").read_text().split()[0]
    fresh = Database(f"sqlite:///{tmp_path / 'fresh.db'}")
    before = fresh.corpus_version()

    counts = import_snapshot(fresh, str(snapshot))

    assert counts["documents"] == count(synced_db, Document) > 0
    assert count(fresh, Chunk) == count(synced_db, Chunk) > 0
    assert count(fresh, CorpusEvent) == count(synced_db, CorpusEvent)
    with fresh.session() as a, synced_db.session() as b:
        query = select(Chunk.id, Chunk.embedding).order_by(Chunk.id)
        assert a.execute(query).all() == b.execute(query).all()
    assert count(fresh, Feedback) == 0  # private tables never leave the server
    assert fresh.corpus_version() == before + 1  # search index reloads


def test_import_refuses_a_database_with_documents(snapshot: Path, synced_db: Database) -> None:
    with pytest.raises(SnapshotError, match="already has documents"):
        import_snapshot(synced_db, str(snapshot))


def test_corrupt_snapshot_is_rejected(snapshot: Path, tmp_path: Path) -> None:
    snapshot.write_bytes(gzip.compress(b"not a library"))
    fresh = Database(f"sqlite:///{tmp_path / 'fresh.db'}")
    with pytest.raises(SnapshotError, match="checksum"):
        import_snapshot(fresh, str(snapshot))
    Path(f"{snapshot}.sha256").unlink()
    with pytest.raises(Exception):  # noqa: B017 - not a SQLite library
        import_snapshot(fresh, str(snapshot))
    assert count(fresh, Document) == 0


def test_seed_if_empty(snapshot: Path, settings: Settings, tmp_path: Path) -> None:
    fresh = Database(f"sqlite:///{tmp_path / 'fresh.db'}")
    assert seed_if_empty(fresh, dataclasses.replace(settings, seed_url="")) is None
    missing = dataclasses.replace(settings, seed_url=str(tmp_path / "missing.gz"))
    assert seed_if_empty(fresh, missing) is None  # never raises

    seeded = dataclasses.replace(settings, seed_url=str(snapshot))
    assert seed_if_empty(fresh, seeded)
    assert count(fresh, Document) > 0
    assert seed_if_empty(fresh, seeded) is None  # only ever into an empty library


def test_scheduler_prepares_before_first_sync(db: Database) -> None:
    calls: list[str] = []
    done = threading.Event()

    def run() -> dict[str, str]:
        calls.append("sync")
        done.set()
        return {}

    scheduler = SyncScheduler(db, run, 24, prepare=lambda: calls.append("prepare"))
    scheduler.start()
    assert done.wait(5)
    scheduler.stop()
    assert calls[:2] == ["prepare", "sync"]


def test_empty_library_is_never_exported(db: Database, tmp_path: Path) -> None:
    with pytest.raises(SnapshotError, match="empty"):
        export_snapshot(db, tmp_path / "library.sqlite.gz")
    assert not (tmp_path / "library.sqlite.gz").exists()
