"""The update pipeline: discovery, change detection, events, locking."""

from __future__ import annotations

import argparse
import dataclasses
from datetime import timedelta

import pytest
from sqlalchemy import func, select, update

from src.cli import cmd_freshness
from src.config import Settings
from src.db.models import Chunk, CorpusEvent, Document, SyncRun, utcnow
from src.db.session import Database
from src.retrieval.embedder import HashingEmbedder
from src.sources.base import DiscoveredDocument
from src.sync.pipeline import SyncAlreadyRunningError, choose_title
from src.sync.process import EXTRACTOR_VERSION
from tests.conftest import BASE, FakeRegulator, make_pdf, make_pipeline


def _events(db: Database) -> list[tuple[str, str]]:
    with db.session() as session:
        return [
            (e.kind, e.document_id)
            for e in session.execute(select(CorpusEvent).order_by(CorpusEvent.id)).scalars()
        ]


def test_first_sync_indexes_everything(synced_db: Database) -> None:
    with synced_db.session() as session:
        docs = session.execute(select(Document)).scalars().all()
        assert {d.fetch_status for d in docs} == {"ok"}
        assert all(d.n_chunks > 0 for d in docs)
        assert all(d.extractor_version == EXTRACTOR_VERSION for d in docs)
        missing = session.execute(
            select(func.count(Chunk.id)).where(Chunk.embedding.is_(None))
        ).scalar_one()
        assert missing == 0
        run = session.execute(select(SyncRun)).scalar_one()
        assert run.status == "succeeded"
        assert run.stats["added"] == 4
    assert synced_db.corpus_version() >= 1
    assert [kind for kind, _ in _events(synced_db)] == ["added"] * 4


def test_chunks_keep_page_numbers(synced_db: Database) -> None:
    with synced_db.session() as session:
        chunk = session.execute(select(Chunk).where(Chunk.text.contains("72 hours"))).scalar_one()
        assert chunk.page_start == 2
        assert "40" in chunk.section


def test_unchanged_second_run_does_nothing(
    synced_db: Database, settings: Settings, regulator: FakeRegulator, embedder: HashingEmbedder
) -> None:
    version = synced_db.corpus_version()
    regulator.requests.clear()
    summary = make_pipeline(synced_db, settings, regulator, embedder).run(trigger="test")
    assert summary["stats"]["queued"] == 0
    assert regulator.requests == []
    assert synced_db.corpus_version() == version


def test_changed_document_is_reindexed(
    synced_db: Database, settings: Settings, regulator: FakeRegulator, embedder: HashingEmbedder
) -> None:
    url = f"{BASE}/tiers-2026.pdf"
    regulator.files[url] = make_pdf(
        [
            "3.1 Tier 1 accounts\nA Tier 1 account shall have a maximum single deposit of "
            "N75,000 under this amendment, subject to the conditions in this circular."
        ]
    )
    regulator.listing[1] = dataclasses.replace(regulator.listing[1], version_hint="v2")
    summary = make_pipeline(synced_db, settings, regulator, embedder).run(trigger="test")
    assert summary["stats"]["updated"] == 1
    with synced_db.session() as session:
        doc = session.execute(select(Document).where(Document.url == url)).scalar_one()
        assert doc.revision == 2
        texts = session.execute(select(Chunk.text).where(Chunk.document_id == doc.id)).scalars()
        assert any("N75,000" in t for t in texts)
    assert ("updated", doc.id) in _events(synced_db)


def test_new_file_with_the_same_words_is_not_an_update(
    synced_db: Database, settings: Settings, regulator: FakeRegulator, embedder: HashingEmbedder
) -> None:
    news = next(d for d in regulator.listing if d.media_type == "html")
    with synced_db.session() as session:
        session.execute(update(Document).where(Document.url == news.url).values(version_hint="v1"))
    news.version_hint = "v2"
    news.inline_content = f"<!-- token 8f3a -->{news.inline_content}"
    summary = make_pipeline(synced_db, settings, regulator, embedder).run(trigger="test")
    assert summary["stats"]["updated"] == 0
    assert summary["stats"]["unchanged"] == 1
    assert summary["stats"]["chunks_embedded"] == 0
    assert [k for k, _ in _events(synced_db)].count("updated") == 0


def test_one_file_under_several_links_is_read_for_each(
    db: Database, settings: Settings, regulator: FakeRegulator, embedder: HashingEmbedder
) -> None:
    settings = dataclasses.replace(settings, keep_raw_files=False, sync_workers=1)
    original = regulator.listing[1]
    for n in range(8):
        url = f"{BASE}/copy-{n}.pdf"
        regulator.files[url] = regulator.files[original.url]
        regulator.listing.append(dataclasses.replace(original, url=url, title=f"Copy {n}"))
    stats = make_pipeline(db, settings, regulator, embedder).run(trigger="test")["stats"]
    assert stats["failed"] == 0
    assert stats["added"] == len(regulator.listing)
    assert not [p for p in settings.raw_dir.rglob("*") if p.is_file()]  # nothing left behind


def test_removed_listing_is_delisted_not_deleted(
    synced_db: Database, settings: Settings, regulator: FakeRegulator, embedder: HashingEmbedder
) -> None:
    removed = regulator.listing.pop(0)
    summary = make_pipeline(synced_db, settings, regulator, embedder).run(trigger="test")
    assert summary["stats"]["delisted"] == 1
    with synced_db.session() as session:
        doc = session.execute(select(Document).where(Document.url == removed.url)).scalar_one()
        assert doc.listed is False
        assert doc.n_chunks > 0


def test_partial_listing_delists_nothing(
    synced_db: Database, settings: Settings, regulator: FakeRegulator, embedder: HashingEmbedder
) -> None:
    regulator.listing = regulator.listing[1:]
    regulator.last_discovery_partial = True
    summary = make_pipeline(synced_db, settings, regulator, embedder).run(trigger="test")
    assert summary["stats"]["delisted"] == 0
    assert summary["stats"]["source_errors"] == {"fake": "listing was incomplete"}
    with synced_db.session() as session:
        assert all(d.listed for d in session.execute(select(Document)).scalars())


def test_unreachable_regulator_does_not_look_checked(
    synced_db: Database,
    settings: Settings,
    regulator: FakeRegulator,
    embedder: HashingEmbedder,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = synced_db.last_checked()
    assert set(before) == {"CBN", "NDPC"}

    def blocked(_client: object) -> list[DiscoveredDocument]:
        raise RuntimeError("403 Forbidden")

    monkeypatch.setattr(regulator, "discover", blocked)
    summary = make_pipeline(synced_db, settings, regulator, embedder).run(trigger="test")
    assert summary["stats"]["source_errors"] == {"fake": "RuntimeError: 403 Forbidden"}
    assert synced_db.last_checked() == before

    monkeypatch.setattr("src.cli.get_database", lambda: synced_db)
    monkeypatch.setattr("src.cli.get_settings", lambda: settings)
    assert cmd_freshness(argparse.Namespace(max_age_days=7)) == 0
    with synced_db.session() as session:
        for doc in session.execute(select(Document).where(Document.issuer == "NDPC")).scalars():
            doc.last_seen_at = utcnow() - timedelta(days=8)
    assert cmd_freshness(argparse.Namespace(max_age_days=7)) == 1
    assert "NDPC: last reached" in capsys.readouterr().out


def test_missing_file_is_recorded_as_failure(
    db: Database, settings: Settings, regulator: FakeRegulator, embedder: HashingEmbedder
) -> None:
    del regulator.files[f"{BASE}/tiers-2014.pdf"]
    summary = make_pipeline(db, settings, regulator, embedder).run(trigger="test")
    assert summary["stats"]["failed"] == 1
    with db.session() as session:
        doc = session.execute(
            select(Document).where(Document.url == f"{BASE}/tiers-2014.pdf")
        ).scalar_one()
        assert doc.fetch_status == "error"
        assert doc.fetch_error.startswith("HTTP 404")
        assert doc.checked_at is not None

    # A dead link is not requested again until its re-check is due.
    regulator.requests.clear()
    make_pipeline(db, settings, regulator, embedder).run(trigger="test")
    assert f"{BASE}/tiers-2014.pdf" not in regulator.requests


def test_extractor_upgrade_reprocesses_and_reuses_vectors(
    synced_db: Database, settings: Settings, regulator: FakeRegulator, embedder: HashingEmbedder
) -> None:
    with synced_db.session() as session:
        session.execute(update(Document).values(extractor_version=0))
    regulator.requests.clear()
    summary = make_pipeline(synced_db, settings, regulator, embedder).run(trigger="test")
    stats = summary["stats"]
    assert stats["reprocessed"] == 4
    assert stats["chunks_embedded"] == 0
    assert stats["vectors_reused"] > 0
    assert regulator.requests == []  # stored copies were used
    assert [k for k, _ in _events(synced_db)].count("updated") == 0


def test_live_lock_blocks_a_second_run(
    synced_db: Database, settings: Settings, regulator: FakeRegulator, embedder: HashingEmbedder
) -> None:
    with synced_db.session() as session:
        session.add(SyncRun(trigger="other", sources=["fake"], status="running"))
    with pytest.raises(SyncAlreadyRunningError):
        make_pipeline(synced_db, settings, regulator, embedder).run(trigger="test")


def test_stale_lock_is_taken_over(
    synced_db: Database, settings: Settings, regulator: FakeRegulator, embedder: HashingEmbedder
) -> None:
    stale = utcnow() - timedelta(minutes=settings.sync_stale_minutes + 5)
    with synced_db.session() as session:
        session.add(SyncRun(trigger="dead", sources=["fake"], status="running", heartbeat_at=stale))
    summary = make_pipeline(synced_db, settings, regulator, embedder).run(trigger="test")
    assert summary["status"] == "succeeded"
    with synced_db.session() as session:
        statuses = session.execute(select(SyncRun.status).order_by(SyncRun.id)).scalars().all()
    assert "abandoned" in statuses


def test_choose_title_prefers_readable_filenames() -> None:
    assert choose_title("NDPC Annual Report 2025", "Nigeria Data") == "NDPC Annual Report 2025"
    assert choose_title("Srap", "Strategic Roadmap and Action Plan") == (
        "Strategic Roadmap and Action Plan"
    )
    assert choose_title("Srap", "") == "Srap"


def test_documents_outside_scope_are_pruned(
    synced_db: Database, settings: Settings, regulator: FakeRegulator, embedder: HashingEmbedder
) -> None:
    removed = regulator.listing.pop(2)
    regulator.is_excluded = lambda url, title: url == removed.url  # type: ignore[attr-defined]
    summary = make_pipeline(synced_db, settings, regulator, embedder).run(trigger="test")
    assert summary["stats"]["pruned"] == 1
    assert summary["stats"]["delisted"] == 0
    with synced_db.session() as session:
        assert (
            session.execute(
                select(Document).where(Document.url == removed.url)
            ).scalar_one_or_none()
            is None
        )
        orphans = session.execute(
            select(func.count(Chunk.id)).where(~Chunk.document_id.in_(select(Document.id)))
        ).scalar_one()
        assert orphans == 0
