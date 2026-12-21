"""The update pipeline: keeps the corpus identical to what regulators publish.

One run does, in order:

1. **Lock.** A ``sync_runs`` row with a heartbeat acts as a lock, so two
   replicas (or a cron job and the in-process scheduler) never sync at once.
2. **Discover.** Every configured source lists what its regulator publishes now.
3. **Reconcile.** New publications are queued; known ones are re-queued when
   the regulator's listing says they changed, when an earlier download failed,
   or when they are due a periodic re-check. Publications that vanish from a
   listing are flagged ``delisted`` but kept, since regulators sometimes remove
   documents that are still in force.
4. **Fetch and process.** Downloads run on threads; extraction and OCR run in
   worker processes. A file whose SHA-256 matches what is already indexed is not
   re-processed.
5. **Link editions.** Documents that a newer publication says it replaces,
   or that a newer edition of the same instrument replaces, are marked
   superseded (see :mod:`src.sync.editions`).
6. **Embed** every chunk that has no vector, or a vector from another model.
7. **Publish.** ``corpus_version`` is bumped if anything changed; API processes
   watching it reload their in-memory index without a restart.

Every change is written to ``corpus_events``, which the API serves as a
"what's new" feed.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import threading
from collections.abc import Callable
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sqlalchemy import delete, func, or_, select, update

from src.config import Settings
from src.db.models import Chunk as ChunkRow
from src.db.models import CorpusEvent, Document, SyncRun, utcnow
from src.db.session import Database
from src.ingest.schema import Chunk
from src.retrieval.embedder import Embedder
from src.sources import DiscoveredDocument, Source, get_sources
from src.sync.editions import STATEMENT_TYPES, DocRecord, find_statements, resolve_links
from src.sync.fetch import FetchResult, fetch_document, make_client, sha256_hex, store_raw
from src.sync.process import EXTRACTOR_VERSION, process_file

logger = logging.getLogger(__name__)

#: Failed downloads are retried on every run up to this many attempts, then only
#: at the periodic re-check.
MAX_FAST_RETRIES = 5
EMBED_BATCH = 256


class SyncAlreadyRunningError(RuntimeError):
    """Another sync holds the lock."""


@dataclass
class WorkItem:
    """A document queued for download and processing."""

    document_id: str
    url: str
    media_type: str
    title: str
    discovered: DiscoveredDocument
    reason: str
    etag: str = ""
    last_modified: str = ""
    current_sha: str = ""
    local_path: str = ""


@dataclass
class RunStats:
    """Counters reported at the end of a run."""

    discovered: dict[str, int] = field(default_factory=dict)
    source_errors: dict[str, str] = field(default_factory=dict)
    queued: int = 0
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    failed: int = 0
    no_text: int = 0
    delisted: int = 0
    relisted: int = 0
    reprocessed: int = 0
    pruned: int = 0
    relinked: int = 0
    chunks_embedded: int = 0
    vectors_reused: int = 0

    @property
    def changed(self) -> bool:
        """True when indexed content or a document's status changed."""
        return bool(
            self.added
            or self.updated
            or self.delisted
            or self.relisted
            or self.pruned
            or self.relinked
        )

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready counters."""
        return {
            "discovered": self.discovered,
            "source_errors": self.source_errors,
            "queued": self.queued,
            "added": self.added,
            "updated": self.updated,
            "unchanged": self.unchanged,
            "failed": self.failed,
            "no_text": self.no_text,
            "delisted": self.delisted,
            "relisted": self.relisted,
            "reprocessed": self.reprocessed,
            "pruned": self.pruned,
            "relinked": self.relinked,
            "chunks_embedded": self.chunks_embedded,
            "vectors_reused": self.vectors_reused,
        }


def choose_title(listed_title: str, guessed: str) -> str:
    """Pick between a filename-derived title and one guessed from the text.

    A filename like ``NDPC-Annual-Report-2025`` already makes a readable title;
    ``Srap`` does not, and the document's own cover text is better.
    """
    words = [w for w in listed_title.split() if sum(ch.isalpha() for ch in w) >= 2]
    if len(words) >= 3 or not guessed or len(guessed.split()) < 3:
        return listed_title
    return guessed[:300]


def chunk_embedding_text(row: ChunkRow, doc: Document) -> str:
    """The exact text embedded for a chunk (title, issuer and section prefixed)."""
    return Chunk(
        chunk_id=row.id,
        doc_id=doc.id,
        text=row.text,
        title=doc.title,
        section=row.section,
        issuer=doc.issuer,
    ).embedding_text


class SyncPipeline:
    """Runs the discover → fetch → process → embed → publish cycle."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        embedder: Embedder | Callable[[], Embedder] | None = None,
        sources: list[Source] | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        """Wire the pipeline.

        Args:
            db: Database holding the corpus.
            settings: Runtime settings.
            embedder: An embedder, or a factory that builds one lazily (so a
                run with nothing to embed never loads a model).
            sources: Sources to crawl; defaults to ``settings.sync_sources``.
            client: HTTP client; one is created per run when omitted.
        """
        self.db = db
        self.settings = settings
        self._embedder = embedder
        self.sources = sources
        self.client = client

    # ------------------------------------------------------------------ run
    def run(
        self,
        trigger: str = "manual",
        source_names: list[str] | None = None,
        limit: int | None = None,
        embed: bool = True,
        force: bool = False,
    ) -> dict[str, Any]:
        """Execute one sync.

        Args:
            trigger: Who started it (``scheduler``, ``cli``, ``api``...).
            source_names: Restrict to these sources.
            limit: Process at most this many queued documents (for testing).
            embed: Embed new chunks in this run.
            force: Take the lock even if another run looks alive.

        Returns:
            The finished run's summary.

        Raises:
            SyncAlreadyRunningError: When another run holds the lock.
        """
        sources = self.sources or get_sources(source_names or self.settings.sync_sources)
        run_id = self._acquire_lock(trigger, [s.name for s in sources], force=force)
        stats = RunStats()
        client = self.client or make_client(self.settings.http_timeout_seconds)
        stop_heartbeat = threading.Event()
        heartbeat = threading.Thread(
            target=self._heartbeat_loop,
            args=(run_id, stats, stop_heartbeat),
            name=f"sync-heartbeat-{run_id}",
            daemon=True,
        )
        heartbeat.start()
        try:
            work = self._discover_and_reconcile(client, sources, stats, run_id)
            if limit is not None:
                work = work[:limit]
            stats.queued = len(work)
            self._heartbeat(run_id, stats)
            if work:
                self._fetch_and_process(client, work, stats, run_id)
            self._link_editions(stats, run_id)
            if stats.changed or stats.reprocessed:
                # Publish the new text now (searchable by keyword) rather
                # than after embedding, which can take a while.
                self._publish()
            if embed:
                self._embed_pending(stats, run_id)
                if stats.chunks_embedded:
                    self._publish()
            return self._finish(run_id, stats, "succeeded")
        except Exception as exc:
            logger.exception("sync run %d failed", run_id)
            self._finish(run_id, stats, "failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            stop_heartbeat.set()
            heartbeat.join(timeout=5)
            if self.client is None:
                client.close()

    def _link_editions(self, stats: RunStats, run_id: int) -> None:
        """Mark documents that a newer publication replaces (see editions.py)."""
        mentions = or_(
            *(
                func.lower(ChunkRow.text).like(f"%{word}%")
                for word in ("supersede", "supercede", "replace")
            )
        )
        with self.db.session() as session:
            docs = session.execute(select(Document).where(Document.n_chunks > 0)).scalars().all()
            records = [
                DocRecord(
                    id=d.id,
                    issuer=d.issuer,
                    title=d.title,
                    reference=d.reference,
                    doc_type=d.doc_type,
                    published=d.published_date,
                    status=d.status,
                )
                for d in docs
            ]
            statements: dict[str, list[str]] = {}
            rows = session.execute(
                select(ChunkRow.document_id, ChunkRow.text)
                .join(Document, Document.id == ChunkRow.document_id)
                .where(Document.doc_type.in_(sorted(STATEMENT_TYPES)), mentions)
                .order_by(ChunkRow.document_id, ChunkRow.ordinal)
            ).tuples()
            for doc_id, text in rows:
                found = find_statements(text)
                if found:
                    statements.setdefault(doc_id, []).extend(found)
            links = resolve_links(records, statements)

            by_id = {d.id: d for d in docs}
            for doc in docs:
                link = links.get(doc.id)
                newer = by_id[link.new_id] if link else None
                replaced_by = newer.id if newer else ""
                note = ""
                if newer is not None:
                    when = newer.published_date
                    note = f"Replaced by {newer.title}" + (
                        f" ({when.day} {when:%B %Y})." if when else "."
                    )
                if doc.superseded_by == replaced_by and doc.superseded_note == note:
                    continue
                if replaced_by and not doc.superseded_by and doc.status == "active":
                    self._event(session, "superseded", doc, run_id, note)
                doc.superseded_by, doc.superseded_note = replaced_by, note
                stats.relinked += 1
        if stats.relinked:
            logger.info("edition links changed for %d documents", stats.relinked)

    def _publish(self) -> None:
        version = self.db.bump_corpus_version()
        logger.info("corpus_version is now %d", version)

    # ----------------------------------------------------------------- lock
    def _acquire_lock(self, trigger: str, source_names: list[str], force: bool) -> int:
        cutoff = utcnow() - timedelta(minutes=self.settings.sync_stale_minutes)
        with self.db.session() as session:
            running = session.execute(
                select(SyncRun).where(SyncRun.status == "running").with_for_update()
            ).scalars()
            for run in running:
                heartbeat = run.heartbeat_at
                if heartbeat.tzinfo is None:
                    heartbeat = heartbeat.replace(tzinfo=cutoff.tzinfo)
                if heartbeat >= cutoff and not force:
                    raise SyncAlreadyRunningError(f"sync run #{run.id} is still running")
                run.status = "abandoned"
                run.finished_at = utcnow()
                run.error = "no heartbeat; presumed dead"
            run = SyncRun(trigger=trigger, sources=source_names, status="running")
            session.add(run)
            session.flush()
            return int(run.id)

    def _heartbeat_loop(self, run_id: int, stats: RunStats, stop: threading.Event) -> None:
        # Beats far more often than the stale threshold, so only a dead
        # process (not a slow OCR job or a long embedding pass) loses the lock.
        interval = max(5.0, self.settings.sync_stale_minutes * 60 / 5)
        while not stop.wait(interval):
            try:
                self._heartbeat(run_id, stats)
            except Exception as exc:  # never let a heartbeat kill the run
                logger.warning("heartbeat for sync run %d failed: %s", run_id, exc)

    def _heartbeat(self, run_id: int, stats: RunStats) -> None:
        with self.db.session() as session:
            session.execute(
                update(SyncRun)
                .where(SyncRun.id == run_id)
                .values(heartbeat_at=utcnow(), stats=stats.as_dict())
            )

    def _finish(self, run_id: int, stats: RunStats, status: str, error: str = "") -> dict[str, Any]:
        with self.db.session() as session:
            run = session.get(SyncRun, run_id)
            assert run is not None
            run.status = status
            run.finished_at = utcnow()
            run.stats = stats.as_dict()
            run.error = error
            summary = run.to_summary()
        logger.info("sync run %d %s: %s", run_id, status, stats.as_dict())
        return summary

    def _event(
        self,
        session: Any,
        kind: str,
        doc: Document,
        run_id: int,
        detail: str = "",
    ) -> None:
        session.add(
            CorpusEvent(
                kind=kind,
                document_id=doc.id,
                issuer=doc.issuer,
                title=doc.title,
                detail=detail,
                sync_run_id=run_id,
            )
        )

    # ------------------------------------------------------------ discover
    def _discover_and_reconcile(
        self,
        client: httpx.Client,
        sources: list[Source],
        stats: RunStats,
        run_id: int,
    ) -> list[WorkItem]:
        work: list[WorkItem] = []
        for source in sources:
            try:
                discovered = source.discover(client)
            except Exception as exc:
                logger.warning("discovery failed for %s: %s", source.name, exc)
                stats.source_errors[source.name] = f"{type(exc).__name__}: {exc}"
                continue
            stats.discovered[source.name] = len(discovered)
            work.extend(self._reconcile(source, discovered, stats, run_id))
        # New documents first, newest publications first: if a run is cut short,
        # the most recent rules are the ones that made it in.
        work.sort(
            key=lambda w: (
                w.reason != "new",
                -(w.discovered.published_date.toordinal() if w.discovered.published_date else 0),
            )
        )
        return work

    def _reconcile(
        self,
        source: Source,
        discovered: list[DiscoveredDocument],
        stats: RunStats,
        run_id: int,
    ) -> list[WorkItem]:
        source_name = source.name
        now = utcnow()
        recheck_before = now - timedelta(days=self.settings.sync_recheck_days)
        work: list[WorkItem] = []
        seen_urls: set[str] = set()

        with self.db.session() as session:
            existing = {
                row.url: row
                for row in session.execute(
                    select(Document).where(Document.source == source_name)
                ).scalars()
            }
            for item in discovered:
                seen_urls.add(item.url)
                row = existing.get(item.url)
                if row is None:
                    row = Document(
                        id=item.document_id,
                        source=item.source,
                        url=item.url,
                        title=item.title,
                        fetch_status="pending",
                        first_seen_at=now,
                    )
                    session.add(row)
                    existing[item.url] = row
                    reason = "new"
                else:
                    reason = self._refresh_reason(row, item, recheck_before)
                    if not row.listed:
                        row.listed = True
                        stats.relisted += 1
                        self._event(session, "relisted", row, run_id, "listed again by regulator")

                self._apply_metadata(row, item)
                row.last_seen_at = now
                if reason:
                    work.append(
                        WorkItem(
                            document_id=row.id,
                            url=row.url,
                            media_type=item.media_type,
                            title=row.title,
                            discovered=item,
                            reason=reason,
                            etag=row.etag if reason == "recheck" else "",
                            last_modified=row.last_modified if reason == "recheck" else "",
                            current_sha=row.content_sha256,
                            local_path=row.local_path,
                        )
                    )

            # Documents that our scope rules now exclude are removed outright.
            is_excluded = getattr(source, "is_excluded", None)
            if callable(is_excluded):
                for url, row in list(existing.items()):
                    if url not in seen_urls and is_excluded(row.url, row.title):
                        session.delete(row)
                        del existing[url]
                        stats.pruned += 1

            # Flag publications that disappeared from the listing, unless part
            # of the listing failed to load or it shrank so much that an
            # outage is more likely than a withdrawal.
            listed_before = [r for r in existing.values() if r.listed and r.url not in seen_urls]
            partial = bool(getattr(source, "last_discovery_partial", False))
            if partial:
                stats.source_errors.setdefault(source_name, "listing was incomplete")
            if discovered and not partial and len(listed_before) < max(25, 0.2 * len(existing)):
                for row in listed_before:
                    row.listed = False
                    stats.delisted += 1
                    self._event(session, "delisted", row, run_id, "no longer listed by regulator")
            elif listed_before:
                logger.warning(
                    "%s: %d documents missing from listing; not delisting (incomplete listing)",
                    source_name,
                    len(listed_before),
                )
        return work

    @staticmethod
    def _refresh_reason(row: Document, item: DiscoveredDocument, recheck_before: Any) -> str:
        if row.fetch_status == "pending":
            return "new"
        if item.version_hint and row.version_hint and item.version_hint != row.version_hint:
            return "changed"
        if row.fetch_status in ("ok", "no_text") and (row.extractor_version or 0) < (
            EXTRACTOR_VERSION
        ):
            return "reprocess"
        if row.fetch_status == "error":
            permanent = row.fetch_error.startswith(("HTTP 404", "HTTP 410", "expected a PDF"))
            if row.fetch_attempts < MAX_FAST_RETRIES and not permanent:
                return "retry"
        # Dead links and settled failures are tried again only at the re-check
        # interval, not on every run.
        last_try = row.checked_at or row.fetched_at
        if last_try is not None and last_try.tzinfo is None:
            last_try = last_try.replace(tzinfo=recheck_before.tzinfo)
        if item.media_type == "pdf" and (last_try is None or last_try < recheck_before):
            return "recheck"
        return ""

    @staticmethod
    def _apply_metadata(row: Document, item: DiscoveredDocument) -> None:
        if not (item.title_is_placeholder and row.title and row.title != item.title):
            row.title = item.title
        row.issuer = item.issuer
        row.reference = item.reference or row.reference
        row.category = item.category or row.category
        row.doc_type = item.doc_type or row.doc_type
        row.published_date = item.published_date or row.published_date
        row.keywords = item.keywords or row.keywords
        row.feeds = sorted(set(item.feeds))
        row.media_type = item.media_type
        row.status = item.status
        row.status_note = item.status_note

    # ------------------------------------------------------ fetch & process
    def _download(self, client: httpx.Client, item: WorkItem) -> FetchResult:
        inline = item.discovered.inline_content
        if inline is not None:
            content = inline.encode("utf-8")
            return FetchResult(status="ok", content=content, sha256=sha256_hex(content))
        if item.reason == "reprocess" and item.local_path:
            # Re-extraction only: use the stored copy when it is intact.
            stored = Path(item.local_path)
            if stored.is_file():
                content = stored.read_bytes()
                digest = sha256_hex(content)
                if digest == item.current_sha:
                    return FetchResult(status="ok", content=content, sha256=digest)
        return fetch_document(
            client,
            item.url,
            media_type=item.media_type,
            etag=item.etag,
            last_modified=item.last_modified,
        )

    def _fetch_and_process(
        self,
        client: httpx.Client,
        work: list[WorkItem],
        stats: RunStats,
        run_id: int,
    ) -> None:
        cpu = os.cpu_count() or 2
        process_workers = max(1, min(cpu - 1 if cpu > 2 else cpu, 6))
        context = multiprocessing.get_context("spawn")
        pending: dict[Future[Any], tuple[str, WorkItem, Any]] = {}
        completed = 0

        with (
            ThreadPoolExecutor(max_workers=self.settings.sync_workers) as fetch_pool,
            ProcessPoolExecutor(max_workers=process_workers, mp_context=context) as proc_pool,
        ):
            for item in work:
                pending[fetch_pool.submit(self._download, client, item)] = ("fetch", item, None)

            while pending:
                done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
                for future in done:
                    stage, item, extra = pending.pop(future)
                    if stage == "fetch":
                        job = self._after_fetch(item, future.result(), stats, run_id)
                        if job is not None:
                            path, meta, result = job
                            proc_future = proc_pool.submit(
                                process_file,
                                str(path),
                                item.media_type,
                                meta,
                                self.settings.ocr_enabled,
                                self.settings.ocr_max_pages,
                            )
                            pending[proc_future] = ("process", item, (path, result))
                    else:
                        path, result = extra
                        try:
                            processed = future.result()
                        except Exception as exc:  # worker crashed
                            processed = {"ok": False, "error": f"worker crashed: {exc}"}
                        self._after_process(item, path, result, processed, stats, run_id)
                        if not self.settings.keep_raw_files:
                            path.unlink(missing_ok=True)
                        completed += 1
                        if completed % 25 == 0:
                            logger.info("processed %d/%d documents", completed, len(work))

    def _after_fetch(
        self, item: WorkItem, result: FetchResult, stats: RunStats, run_id: int
    ) -> tuple[Path, dict[str, Any], FetchResult] | None:
        with self.db.session() as session:
            doc = session.get(Document, item.document_id)
            if doc is None:
                return None
            doc.fetch_attempts = (doc.fetch_attempts or 0) + 1
            doc.checked_at = utcnow()
            if result.status == "not_modified":
                doc.fetched_at = utcnow()
                doc.fetch_attempts = 0
                stats.unchanged += 1
                return None
            if result.status == "error":
                first_failure = doc.fetch_status != "error"
                doc.fetch_status = "error" if doc.n_chunks == 0 else doc.fetch_status
                doc.fetch_error = result.error
                stats.failed += 1
                if first_failure:
                    self._event(session, "fetch_failed", doc, run_id, result.error)
                return None
            same_content = result.sha256 == doc.content_sha256 and doc.n_chunks > 0
            if same_content and item.reason != "reprocess":
                doc.fetched_at = utcnow()
                doc.fetch_attempts = 0
                doc.etag, doc.last_modified = result.etag, result.last_modified
                doc.version_hint = item.discovered.version_hint
                stats.unchanged += 1
                return None
            suffix = ".html" if item.media_type == "html" else ".pdf"
            if not self.settings.keep_raw_files:
                # One file per document: the same circular is often listed under
                # two links, and each copy is deleted as soon as it is read.
                suffix = f"-{sha256_hex(doc.id.encode())[:12]}{suffix}"
            path = store_raw(self.settings.raw_dir, result.content, result.sha256, suffix)
            meta = {
                "doc_id": doc.id,
                "title": doc.title,
                "issuer": doc.issuer,
                "published_date": doc.published_date.isoformat() if doc.published_date else "",
                "reference": doc.reference,
                "source_url": doc.url,
                "doc_type": doc.doc_type,
                "category": doc.category,
                "status": doc.status,
            }
        return path, meta, result

    def _after_process(
        self,
        item: WorkItem,
        path: Path,
        fetch: FetchResult,
        processed: dict[str, Any],
        stats: RunStats,
        run_id: int,
    ) -> None:
        with self.db.session() as session:
            doc = session.get(Document, item.document_id)
            if doc is None:
                return
            if not processed.get("ok"):
                doc.fetch_status = "error" if doc.n_chunks == 0 else doc.fetch_status
                doc.fetch_error = str(processed.get("error", "processing failed"))
                stats.failed += 1
                self._event(session, "processing_failed", doc, run_id, doc.fetch_error)
                return

            had_content = doc.n_chunks > 0
            same_content = fetch.sha256 == doc.content_sha256
            old_title = doc.title
            if item.discovered.title_is_placeholder:
                doc.title = choose_title(item.discovered.title, str(processed.get("title_guess")))

            # Vectors of passages whose embedded text is unchanged are kept.
            reusable: dict[tuple[str, str], tuple[bytes | None, str]] = {}
            if had_content and old_title == doc.title:
                for section, text, vector, embedder_id in session.execute(
                    select(
                        ChunkRow.section, ChunkRow.text, ChunkRow.embedding, ChunkRow.embedder_id
                    ).where(ChunkRow.document_id == doc.id, ChunkRow.embedding.is_not(None))
                ):
                    reusable[(section, text)] = (vector, embedder_id)

            chunks = processed["chunks"]
            old_text = session.scalars(
                select(ChunkRow.text)
                .where(ChunkRow.document_id == doc.id)
                .order_by(ChunkRow.ordinal)
            ).all()
            # Web pages are never byte-identical twice (tokens, counters), so
            # a new file is only news if it reads differently.
            same_text = had_content and list(old_text) == [chunk["text"] for chunk in chunks]
            session.execute(delete(ChunkRow).where(ChunkRow.document_id == doc.id))
            rows = []
            for chunk in chunks:
                section = chunk["section"][:500]
                vector, embedder_id = reusable.get((section, chunk["text"]), (None, ""))
                rows.append(
                    ChunkRow(
                        id=chunk["chunk_id"],
                        document_id=doc.id,
                        ordinal=chunk["ordinal"],
                        section=section,
                        section_number=chunk["section_number"][:40],
                        page_start=chunk["page_start"],
                        page_end=chunk["page_end"],
                        text=chunk["text"],
                        token_estimate=chunk["token_estimate"],
                        embedding=vector,
                        embedder_id=embedder_id,
                    )
                )
            reused = sum(1 for row in rows if row.embedding is not None)
            stats.vectors_reused += reused
            session.add_all(rows)
            doc.content_sha256 = fetch.sha256
            doc.content_bytes = len(fetch.content)
            doc.etag, doc.last_modified = fetch.etag, fetch.last_modified
            doc.local_path = str(path) if self.settings.keep_raw_files else ""
            doc.n_pages = int(processed["n_pages"])
            doc.text_chars = int(processed["text_chars"])
            doc.extraction = str(processed["method"])
            doc.n_chunks = len(chunks)
            doc.version_hint = item.discovered.version_hint
            doc.fetched_at = utcnow()
            doc.fetch_attempts = 0
            doc.fetch_error = ""
            doc.extractor_version = int(processed.get("extractor_version", 0))
            doc.indexed_at = utcnow() if chunks and reused == len(chunks) else None
            doc.fetch_status = "ok" if chunks else "no_text"

            if not chunks:
                stats.no_text += 1
                doc.fetch_error = "no extractable text (scanned document without OCR?)"
            elif item.reason == "reprocess" and same_content:
                # Our extraction improved; the regulator's document did not change.
                stats.reprocessed += 1
            elif same_text:
                stats.unchanged += 1
            elif had_content:
                doc.revision = (doc.revision or 0) + 1
                stats.updated += 1
                self._event(session, "updated", doc, run_id, f"content changed ({item.reason})")
            else:
                doc.revision = (doc.revision or 0) + 1
                stats.added += 1
                self._event(session, "added", doc, run_id, f"{len(chunks)} passages indexed")

    # ---------------------------------------------------------------- embed
    def _get_embedder(self) -> Embedder:
        if self._embedder is None:
            from src.retrieval.embedder import build_embedder

            self._embedder = build_embedder(
                self.settings.embedding_backend,
                self.settings.embedding_model,
                cache_dir=self.settings.model_cache_dir,
                threads=self.settings.embedding_threads,
                batch_size=self.settings.embedding_batch_size,
            )
        elif callable(self._embedder) and not hasattr(self._embedder, "encode_documents"):
            self._embedder = self._embedder()
        return self._embedder  # type: ignore[return-value]

    def _embed_pending(self, stats: RunStats, run_id: int) -> None:
        with self.db.session() as session:
            total = session.execute(
                select(func.count(ChunkRow.id)).where(
                    or_(ChunkRow.embedding.is_(None), ChunkRow.embedder_id == "")
                )
            ).scalar_one()
        embedder = self._get_embedder()
        with self.db.session() as session:
            stale = session.execute(
                select(func.count(ChunkRow.id)).where(
                    ChunkRow.embedding.is_not(None), ChunkRow.embedder_id != embedder.embedder_id
                )
            ).scalar_one()
        if not total and not stale:
            self._mark_indexed()
            return
        logger.info("embedding %d new and %d stale chunks", total, stale)

        while True:
            with self.db.session() as session:
                rows = (
                    session.execute(
                        select(ChunkRow, Document)
                        .join(Document, Document.id == ChunkRow.document_id)
                        .where(
                            or_(
                                ChunkRow.embedding.is_(None),
                                ChunkRow.embedder_id != embedder.embedder_id,
                            )
                        )
                        .limit(EMBED_BATCH)
                    )
                    .tuples()
                    .all()
                )
                if not rows:
                    break
                texts = [chunk_embedding_text(chunk, doc) for chunk, doc in rows]
                vectors = embedder.encode_documents(texts).astype(np.float32)
                for (chunk, _doc), vector in zip(rows, vectors, strict=True):
                    chunk.embedding = vector.tobytes()
                    chunk.embedder_id = embedder.embedder_id
                stats.chunks_embedded += len(rows)
            if stats.chunks_embedded % (EMBED_BATCH * 8) < len(rows):
                logger.info("embedded %d/%d chunks", stats.chunks_embedded, total + stale)
        self._mark_indexed()

    def _mark_indexed(self) -> None:
        with self.db.session() as session:
            session.execute(
                update(Document)
                .where(Document.indexed_at.is_(None), Document.n_chunks > 0)
                .values(indexed_at=utcnow())
            )
