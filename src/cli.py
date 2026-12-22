"""Command-line entry point.

    python -m src.cli sync                 # one update run (what the scheduler does)
    python -m src.cli sync --source ndpc   # one regulator only
    python -m src.cli stats                # what is in the corpus
    python -m src.cli catalog              # write data/catalog.jsonl (provenance)
    python -m src.cli publish              # write the ready-to-serve library
    python -m src.cli serve                # start the API (with the scheduler)
    python -m src.cli worker               # keep the corpus current without the API

Every command reads the same settings as the API (``.env`` / environment).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
from datetime import timedelta
from functools import cache
from pathlib import Path

from sqlalchemy import func, select

from src.config import REPO_ROOT, get_settings
from src.db.models import Chunk, CorpusEvent, Document, SyncRun, utcnow
from src.db.session import get_database


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


def cmd_sync(args: argparse.Namespace) -> int:
    """Run the update pipeline once."""
    from src.sync.pipeline import SyncAlreadyRunningError, SyncPipeline

    settings = get_settings()
    pipeline = SyncPipeline(get_database(), settings)
    try:
        summary = pipeline.run(
            trigger=args.trigger,
            source_names=args.source or None,
            limit=args.limit,
            embed=not args.no_embed,
            force=args.force,
        )
    except SyncAlreadyRunningError as exc:
        print(f"skipped: {exc}")
        return 0
    print(json.dumps(summary, indent=2, default=str))
    return 0 if summary["status"] == "succeeded" else 1


def cmd_stats(_args: argparse.Namespace) -> int:
    """Print what the corpus holds."""
    db = get_database()
    with db.session() as session:
        by_issuer = session.execute(
            select(Document.issuer, Document.fetch_status, func.count())
            .group_by(Document.issuer, Document.fetch_status)
            .order_by(Document.issuer)
        ).all()
        n_chunks = session.execute(select(func.count(Chunk.id))).scalar_one()
        n_embedded = session.execute(
            select(func.count(Chunk.id)).where(Chunk.embedding.is_not(None))
        ).scalar_one()
        by_method = session.execute(
            select(Document.extraction, func.count()).group_by(Document.extraction)
        ).all()
        last_runs = session.execute(select(SyncRun).order_by(SyncRun.id.desc()).limit(5)).scalars()
        runs = [r.to_summary() for r in last_runs]
        recent = session.execute(
            select(CorpusEvent).order_by(CorpusEvent.id.desc()).limit(10)
        ).scalars()
        events = [(e.at.isoformat(), e.kind, e.title[:80]) for e in recent]
    print("documents by issuer and status:")
    for issuer, status, count in by_issuer:
        print(f"  {issuer:6s} {status:10s} {count}")
    print("regulator websites last reached:")
    for issuer, reached in sorted(db.last_checked().items()):
        print(f"  {issuer:6s} {reached:%Y-%m-%d %H:%M} UTC")
    print("extraction methods:", dict(by_method))
    print(f"chunks: {n_chunks} ({n_embedded} embedded)")
    print(f"corpus_version: {db.corpus_version()}")
    print("recent sync runs:")
    for run in runs:
        print(f"  #{run['id']} {run['status']} {run['started_at']} {run['stats']}")
    print("recent changes:")
    for at, kind, title in events:
        print(f"  {at} {kind:16s} {title}")
    return 0


def cmd_freshness(args: argparse.Namespace) -> int:
    """Fail when a regulator's website has not been reached for too long."""
    checked = get_database().last_checked()
    limit = timedelta(days=args.max_age_days)
    never = {name.upper() for name in get_settings().sync_sources} - checked.keys()
    stale = len(never)
    for issuer in sorted(never):
        print(f"{issuer}: never reached")
    for issuer, at in sorted(checked.items()):
        age = utcnow() - at
        late = age > limit
        stale += late
        print(f"{issuer}: last reached {at:%Y-%m-%d %H:%M} UTC{' - TOO OLD' if late else ''}")
    return 1 if stale else 0


def cmd_catalog(args: argparse.Namespace) -> int:
    """Write the document catalogue (provenance for every indexed file) as JSONL."""
    db = get_database()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with db.session() as session, out.open("w", encoding="utf-8") as handle:
        rows = session.execute(
            select(Document).order_by(Document.issuer, Document.published_date, Document.id)
        ).scalars()
        for doc in rows:
            record = {
                "id": doc.id,
                "issuer": doc.issuer,
                "title": doc.title,
                "reference": doc.reference,
                "published_date": doc.published_date.isoformat() if doc.published_date else None,
                "category": doc.category,
                "doc_type": doc.doc_type,
                "status": doc.effective_status,
                "superseded_by": doc.superseded_by or None,
                "url": doc.url,
                "sha256": doc.content_sha256,
                "bytes": doc.content_bytes,
                "pages": doc.n_pages,
                "passages": doc.n_chunks,
                "extraction": doc.extraction,
                "fetch_status": doc.fetch_status,
                "listed": doc.listed,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    print(f"wrote {count} documents to {out}")
    return 0


def cmd_snapshot(args: argparse.Namespace) -> int:
    """Write the library to a compressed snapshot file."""
    from src.sync.snapshot import SnapshotError, export_snapshot

    try:
        result = export_snapshot(get_database(), Path(args.output))
    except SnapshotError as exc:
        print(f"not written: {exc}")
        return 1
    print(json.dumps(result, indent=2))
    return 0


def cmd_publish(args: argparse.Namespace) -> int:
    """Write the ready-to-serve library (documents and finished search index)."""
    from src.retrieval.embedder import embedder_id_for
    from src.sync.published import export_published
    from src.sync.snapshot import SnapshotError

    settings = get_settings()
    embedder_id = embedder_id_for(settings.embedding_backend, settings.embedding_model)
    try:
        result = export_published(get_database(), embedder_id, Path(args.output))
    except SnapshotError as exc:
        print(f"not written: {exc}")
        return 1
    print(json.dumps(result, indent=2))
    return 0


def cmd_seed(args: argparse.Namespace) -> int:
    """Load a published library snapshot into an empty database."""
    from src.sync.snapshot import SnapshotError, import_snapshot

    source = args.source or get_settings().seed_url
    if not source:
        print("no snapshot source: pass --from or set SEED_URL")
        return 1
    try:
        counts = import_snapshot(get_database(), source)
    except SnapshotError as exc:
        print(f"not loaded: {exc}")
        return 1
    print(json.dumps(counts, indent=2))
    return 0


def cmd_worker(_args: argparse.Namespace) -> int:
    """Run the update scheduler in the foreground until stopped.

    For deployments that keep the API and the updater in separate processes
    (set ``SYNC_ENABLED=0`` on the API replicas and run one worker).
    """
    from src.retrieval.embedder import build_embedder
    from src.sync.pipeline import SyncPipeline
    from src.sync.scheduler import SyncScheduler
    from src.sync.snapshot import seed_if_empty

    settings = get_settings()
    db = get_database()

    @cache
    def embedder():  # type: ignore[no-untyped-def]
        return build_embedder(
            settings.embedding_backend,
            settings.embedding_model,
            cache_dir=settings.model_cache_dir,
            threads=settings.embedding_threads,
            batch_size=settings.embedding_batch_size,
        )

    scheduler = SyncScheduler(
        db,
        lambda: SyncPipeline(db, settings, embedder=embedder).run(trigger="worker"),
        settings.sync_interval_hours,
        run_on_startup=True,
        prepare=lambda: seed_if_empty(db, settings),
    )
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    scheduler.start()
    logging.getLogger(__name__).info(
        "update worker started; syncing every %.1f hours", settings.sync_interval_hours
    )
    stop.wait()
    scheduler.stop()
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Start the HTTP API."""
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for every command."""
    parser = argparse.ArgumentParser(prog="python -m src.cli")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    sync = sub.add_parser("sync", help="discover, download and index new regulation")
    sync.add_argument("--source", action="append", help="limit to a source (repeatable)")
    sync.add_argument("--limit", type=int, default=None, help="process at most N documents")
    sync.add_argument("--no-embed", action="store_true", help="skip embedding in this run")
    sync.add_argument("--force", action="store_true", help="take the lock even if held")
    sync.add_argument("--trigger", default="cli")
    sync.set_defaults(func=cmd_sync)

    stats = sub.add_parser("stats", help="summarise the corpus")
    stats.set_defaults(func=cmd_stats)

    freshness = sub.add_parser("freshness", help="fail if a regulator was not reached recently")
    freshness.add_argument("--max-age-days", type=float, default=7)
    freshness.set_defaults(func=cmd_freshness)

    catalog = sub.add_parser("catalog", help="export the document catalogue as JSONL")
    catalog.add_argument("--output", default=str(REPO_ROOT / "data" / "catalog.jsonl"))
    catalog.set_defaults(func=cmd_catalog)

    snapshot = sub.add_parser("snapshot", help="write the library to a compressed snapshot")
    snapshot.add_argument("output", nargs="?", default="library.sqlite.gz")
    snapshot.set_defaults(func=cmd_snapshot)

    publish = sub.add_parser("publish", help="write the ready-to-serve library")
    publish.add_argument("output", nargs="?", default="library-ready.tar.gz")
    publish.set_defaults(func=cmd_publish)

    seed = sub.add_parser("seed", help="load a library snapshot into an empty database")
    seed.add_argument("--from", dest="source", default="", help="URL or file (default SEED_URL)")
    seed.set_defaults(func=cmd_seed)

    serve = sub.add_parser("serve", help="run the API server")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=cmd_serve)

    worker = sub.add_parser("worker", help="run the update scheduler without the API")
    worker.set_defaults(func=cmd_worker)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    _configure_logging(args.verbose)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
