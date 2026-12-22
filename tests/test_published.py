"""The ready-to-serve library: saved index, download, switching, serving."""

from __future__ import annotations

import dataclasses
import io
import tarfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from src.api.main import Services, create_app
from src.config import Settings
from src.db.models import Chunk, Document, Feedback
from src.db.session import Database
from src.retrieval.embedder import HashingEmbedder, embedder_id_for
from src.retrieval.index import CorpusIndex
from src.retrieval.storage import IndexFormatError, PackedStrings, open_index, save_index
from src.sync.published import PublishedLibrary, export_published
from src.sync.snapshot import SnapshotError

EMBEDDER = HashingEmbedder()


def count(db: Database, model: type) -> int:
    with db.session() as session:
        return int(session.execute(select(func.count()).select_from(model)).scalar_one())


@pytest.fixture
def archive(synced_db: Database, tmp_path: Path) -> Path:
    with synced_db.session() as session:
        session.add(Feedback(question="private question", rating="up"))
    out = tmp_path / "release" / "library-ready.tar.gz"
    result = export_published(synced_db, EMBEDDER.embedder_id, out)
    assert result["passages"] == result["vectors"] == count(synced_db, Chunk) > 0
    return out


@pytest.fixture
def published(archive: Path, tmp_path: Path) -> PublishedLibrary:
    visitors = Database(f"sqlite:///{tmp_path / 'visitors.db'}")
    return PublishedLibrary(visitors, str(archive), tmp_path / "serving")


def test_packed_strings(tmp_path: Path) -> None:
    strings = ["₦50,000", "", "Section 40(2)", "é"]
    PackedStrings.write(tmp_path, "s", strings)
    packed = PackedStrings.open(tmp_path, "s")
    assert list(packed) == strings
    assert (packed[-1], packed[1:3], len(packed)) == ("é", ["", "Section 40(2)"], 4)
    with pytest.raises(IndexError):
        packed[4]
    PackedStrings.write(tmp_path, "blank", ["", ""])
    assert list(PackedStrings.open(tmp_path, "blank")) == ["", ""]


def test_saved_index_gives_the_same_results(synced_db: Database, tmp_path: Path) -> None:
    built = CorpusIndex.load(synced_db, EMBEDDER.embedder_id)
    save_index(built, tmp_path / "index")
    opened = open_index(tmp_path / "index")

    assert (len(opened), opened.n_vectors) == (len(built), built.n_vectors)
    assert opened.documents == built.documents
    for query in ("breach notification deadline", "Tier 1 maximum balance", "N50,000"):
        a = built.search(query, EMBEDDER, complete_clauses=True)
        b = opened.search(query, EMBEDDER, complete_clauses=True)
        assert a
        assert [(r.chunk, r.score) for r in a] == [(r.chunk, r.score) for r in b]


def test_an_index_in_another_format_is_not_opened(synced_db: Database, tmp_path: Path) -> None:
    save_index(CorpusIndex.load(synced_db, EMBEDDER.embedder_id), tmp_path)
    header = tmp_path / "index.json"
    header.write_text(header.read_text().replace('"format": 1', '"format": 0'))
    with pytest.raises(IndexFormatError):
        open_index(tmp_path)


def test_empty_library_is_not_published(db: Database, tmp_path: Path) -> None:
    with pytest.raises(SnapshotError, match="empty"):
        export_published(db, EMBEDDER.embedder_id, tmp_path / "out.tar.gz")
    assert not (tmp_path / "out.tar.gz").exists()


def test_refresh_loads_then_waits_for_a_newer_library(
    published: PublishedLibrary, synced_db: Database, archive: Path
) -> None:
    assert published.refresh() is True
    assert count(published.db, Document) == count(synced_db, Document)
    assert count(published.db, Feedback) == 0  # visitors' data is never published
    first = published.load_index()
    assert first.version == published.db.corpus_version()
    assert published.refresh() is False  # nothing newer

    with published.db.session() as session:
        session.add(Feedback(question="left on this server", rating="down"))
    with synced_db.session() as session:
        session.execute(select(Document)).scalars().first().title = "A new title"  # type: ignore[union-attr]
    export_published(synced_db, EMBEDDER.embedder_id, archive)

    assert published.refresh() is True
    assert any(d.title == "A new title" for d in published.load_index().documents)
    assert count(published.db, Feedback) == 1  # kept while the server lives
    assert len(list(published.folder.iterdir())) == 1  # the old one is removed
    assert len(first.search("breach", EMBEDDER)) > 0  # a search in progress still works


def test_a_bad_download_changes_nothing(published: PublishedLibrary, archive: Path) -> None:
    published.refresh()
    documents = count(published.db, Document)

    Path(f"{archive}.sha256").write_text("0" * 64 + "  library-ready.tar.gz\n")
    with pytest.raises(SnapshotError, match="checksum"):
        published.refresh()
    archive.write_bytes(archive.read_bytes()[:2000])
    with pytest.raises((tarfile.TarError, EOFError, OSError, SnapshotError)):
        published.refresh()

    assert count(published.db, Document) == documents
    assert len(published.load_index()) > 0
    assert len(list(published.folder.iterdir())) == 1


def test_an_archive_cannot_write_outside_its_folder(tmp_path: Path) -> None:
    evil = tmp_path / "library-ready.tar.gz"
    with tarfile.open(evil, "w:gz") as archive:
        info = tarfile.TarInfo("../../escaped")
        info.size = 4
        archive.addfile(info, io.BytesIO(b"oops"))
    from src.sync.snapshot import sha256_of

    Path(f"{evil}.sha256").write_text(sha256_of(evil))
    library = PublishedLibrary(
        Database(f"sqlite:///{tmp_path / 'v.db'}"), str(evil), tmp_path / "a" / "b"
    )
    with pytest.raises(tarfile.TarError):
        library.refresh()
    assert not (tmp_path / "escaped").exists()


def test_start_waits_out_a_library_being_replaced(
    published: PublishedLibrary, archive: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sidecar = Path(f"{archive}.sha256")
    right = sidecar.read_text()
    sidecar.write_text("0" * 64)
    monkeypatch.setattr(published._stop, "wait", lambda _s: sidecar.write_text(right))
    published.load_first()
    assert count(published.db, Document) > 0


def test_the_site_serves_the_published_library(
    archive: Path, settings: Settings, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    serving = dataclasses.replace(
        settings,
        library_mode="published",
        published_url=str(archive),
        data_dir=tmp_path / "server",
        embedding_backend="hashing",
        enable_reranker=False,
        llm_provider="stub",
        sync_enabled=True,
    )
    services = Services.from_settings(serving)
    with TestClient(create_app(serving, services)) as client:
        assert client.get("/api/ready").status_code == 200  # before the first visitor
        assert services.scheduler is None  # never crawls the regulators itself
        assert client.get("/api/sync/status").json()["enabled"] is True
        answer = client.post("/api/search", json={"query": "breach within 72 hours"}).json()
        assert "72 hours" in str(answer)
        first = client.get("/api/documents").json()["items"][0]["id"]
        assert client.get(f"/api/documents/{first}").status_code == 200
        with caplog.at_level("INFO"):
            sent = {"question": "When?", "answer": "72 hours", "rating": "up"}
            assert client.post("/api/feedback", json=sent).status_code == 201
        assert any("feedback" in r.message and "When?" in r.message for r in caplog.records)


def test_a_server_that_cannot_load_the_library_does_not_start(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serving = dataclasses.replace(
        settings,
        library_mode="published",
        published_url=str(tmp_path / "missing.tar.gz"),
        data_dir=tmp_path / "server",
        embedding_backend="hashing",
        enable_reranker=False,
    )
    services = Services.from_settings(serving)
    assert services.published is not None
    monkeypatch.setattr(services.published._stop, "wait", lambda _s: None)
    with pytest.raises(FileNotFoundError), TestClient(create_app(serving, services)):
        pass


def test_library_mode_is_chosen_for_cloud_run(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LIBRARY_MODE", "K_SERVICE", "DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    assert Settings().library_mode == "own"
    monkeypatch.setenv("K_SERVICE", "compliance")
    assert Settings().library_mode == "published"
    monkeypatch.setenv("DATABASE_URL", "postgresql://db/library")
    assert Settings().library_mode == "own"
    monkeypatch.setenv("LIBRARY_MODE", "published")
    assert Settings().library_mode == "published"


def test_embedder_id_is_known_without_loading_the_model() -> None:
    assert embedder_id_for("hashing", "") == EMBEDDER.embedder_id
    assert (
        embedder_id_for("fastembed", "BAAI/bge-base-en-v1.5") == "fastembed:BAAI/bge-base-en-v1.5"
    )
