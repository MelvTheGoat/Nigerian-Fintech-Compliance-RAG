"""Abuse protection for the public endpoints.

Two layers: a sliding window per client (stops one script hammering the API)
and a daily cap across all clients (bounds language-model spend however many
clients appear). The daily counter lives in the database, so it survives
restarts and is shared by every replica.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select

from src.db.models import KeyValue, utcnow
from src.db.session import Database


@dataclass
class LimitDecision:
    """Whether a request may proceed, and if not, why."""

    allowed: bool
    message: str = ""
    retry_after_seconds: int = 0


class RateLimiter:
    """Per-client sliding window plus a global daily cap."""

    def __init__(
        self,
        db: Database | None,
        max_requests: int,
        window_seconds: int,
        daily_cap: int,
    ) -> None:
        """Configure the limits; ``0`` disables a limit."""
        self.db = db
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.daily_cap = daily_cap
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client: str) -> LimitDecision:
        """Record a request from ``client`` and decide whether it may proceed."""
        if self.max_requests > 0:
            now = time.monotonic()
            with self._lock:
                hits = self._hits[client]
                while hits and now - hits[0] > self.window_seconds:
                    hits.popleft()
                if len(hits) >= self.max_requests:
                    retry = int(self.window_seconds - (now - hits[0])) + 1
                    return LimitDecision(
                        allowed=False,
                        message="Too many questions in a short time. Please wait a moment.",
                        retry_after_seconds=retry,
                    )
                hits.append(now)
                if len(self._hits) > 50_000:  # forget idle clients
                    for key in [k for k, v in self._hits.items() if not v]:
                        del self._hits[key]
        if self.daily_cap > 0 and self.db is not None and not self._take_daily_slot():
            seconds_left = 86400 - int(time.time() % 86400)
            return LimitDecision(
                allowed=False,
                message="The service has reached its daily question limit. "
                "Please try again tomorrow.",
                retry_after_seconds=seconds_left,
            )
        return LimitDecision(allowed=True)

    def _take_daily_slot(self) -> bool:
        assert self.db is not None
        key = "requests:" + datetime.now(UTC).strftime("%Y-%m-%d")
        with self.db.session() as session:
            row = session.execute(
                select(KeyValue).where(KeyValue.key == key).with_for_update()
            ).scalar_one_or_none()
            if row is None:
                row = KeyValue(key=key, value="0")
                session.add(row)
            used = int(row.value) if row.value.isdigit() else 0
            if used >= self.daily_cap:
                return False
            row.value = str(used + 1)
            row.updated_at = utcnow()
            return True
