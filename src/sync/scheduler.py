"""Background scheduler that keeps the corpus current without anyone watching.

The API starts one of these on boot. It waits until the last successful sync is
``SYNC_INTERVAL_HOURS`` old (so a restart does not trigger a re-crawl), runs
the pipeline, and repeats. Several replicas can each run a scheduler: the
pipeline's database lock makes all but one of them skip.

The same pipeline is available as ``python -m src.cli sync`` for cron,
Kubernetes CronJobs, Cloud Run Jobs or GitHub Actions.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import timedelta
from typing import Any

from sqlalchemy import select

from src.db.models import Document, SyncRun, utcnow
from src.db.session import Database
from src.sync.pipeline import SyncAlreadyRunningError

logger = logging.getLogger(__name__)


class SyncScheduler:
    """Runs ``run_sync`` on a fixed interval in a daemon thread."""

    def __init__(
        self,
        db: Database,
        run_sync: Callable[[], dict[str, Any]],
        interval_hours: float,
        run_on_startup: bool = True,
        prepare: Callable[[], object] | None = None,
    ) -> None:
        """Configure the scheduler.

        Args:
            db: Database used to find the last successful run.
            run_sync: Callable that performs one sync.
            interval_hours: Hours between syncs.
            run_on_startup: Sync immediately on boot when the last successful
                sync is older than the interval (or the corpus is empty).
            prepare: Called once in the thread before the first sync, e.g. to
                load the published library snapshot into an empty database.
        """
        self.db = db
        self.run_sync = run_sync
        self.interval = timedelta(hours=max(interval_hours, 0.05))
        self.run_on_startup = run_on_startup
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.prepare = prepare
        self.last_result: dict[str, Any] | None = None

    def start(self) -> None:
        """Start the background thread (idempotent)."""
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, name="sync-scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Ask the thread to stop after the current step."""
        self._stop.set()

    def seconds_until_due(self) -> float:
        """Seconds until the next sync should start (0 when overdue)."""
        with self.db.session() as session:
            has_documents = session.execute(select(Document.id).limit(1)).first() is not None
            last = session.execute(
                select(SyncRun.finished_at)
                .where(SyncRun.status == "succeeded")
                .order_by(SyncRun.finished_at.desc())
                .limit(1)
            ).scalar_one_or_none()
        if not has_documents or last is None:
            return 0.0
        if last.tzinfo is None:
            last = last.replace(tzinfo=utcnow().tzinfo)
        remaining = (last + self.interval - utcnow()).total_seconds()
        return max(0.0, remaining)

    def _loop(self) -> None:
        if self.prepare is not None:
            try:
                self.prepare()
            except Exception:
                logger.exception("startup preparation failed; continuing")
        first = True
        while not self._stop.is_set():
            try:
                delay = self.seconds_until_due()
            except Exception as exc:  # database unavailable: try again later
                logger.warning("scheduler could not read sync history: %s", exc)
                delay = 300.0
            if first and not self.run_on_startup:
                delay = max(delay, self.interval.total_seconds())
            first = False
            if delay > 0:
                logger.info("next sync in %.1f hours", delay / 3600)
                if self._stop.wait(timeout=delay):
                    return
            try:
                self.last_result = self.run_sync()
            except SyncAlreadyRunningError as exc:
                logger.info("skipping scheduled sync: %s", exc)
                self._stop.wait(timeout=600)
            except Exception:
                logger.exception("scheduled sync failed; will retry in 30 minutes")
                self._stop.wait(timeout=1800)
