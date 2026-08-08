"""Abuse protection: per-session rate limiting and a global daily cap.

A public LLM app with no rate limit is a bill waiting to happen, and on a free
tier it is worse than that - one scripted loop exhausts the day's quota and
every real visitor gets an error. Three layers, cheapest first:

1. Input length cap (in :mod:`src.guardrails.input_guard`) - bounds the cost of
   any single request.
2. Per-session sliding window - stops one person hammering the app.
3. Global daily cap - bounds total spend no matter how many sessions appear.

State lives in memory plus a small JSON file. On Hugging Face Spaces the
container filesystem is ephemeral and resets on restart, so the daily counter is
best-effort: it survives a page refresh, not a rebuild. That is the correct
trade-off for a free tier, where the alternative is adding a database. The
per-session limiter is in-process only and resets with the container, which is
fine because a session does not outlive it either.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class LimitDecision:
    """Result of a rate-limit check.

    Attributes:
        allowed: Whether the request may proceed.
        reason: Machine-readable reason when denied.
        message: Friendly, user-facing explanation when denied.
        retry_after_seconds: Seconds until the session limit frees up.
        remaining_today: Requests left under the global daily cap.
    """

    allowed: bool
    reason: str = ""
    message: str = ""
    retry_after_seconds: int = 0
    remaining_today: int = 0


@dataclass
class _SessionState:
    """Sliding-window request timestamps for one session."""

    timestamps: list[float] = field(default_factory=list)


class RateLimiter:
    """Per-session sliding window plus a process-wide daily cap.

    Attributes:
        requests_per_window: Allowed requests per session per window.
        window_seconds: Sliding window length.
        daily_cap: Global request budget per UTC day.
    """

    def __init__(
        self,
        requests_per_window: int = 8,
        window_seconds: int = 300,
        daily_cap: int = 300,
        usage_path: Path | None = None,
    ) -> None:
        """Configure the limiter.

        Args:
            requests_per_window: Per-session allowance.
            window_seconds: Window length in seconds.
            daily_cap: Global daily allowance.
            usage_path: JSON file used to persist the daily counter across
                restarts within the same day. ``None`` keeps it in memory only.
        """
        self.requests_per_window = requests_per_window
        self.window_seconds = window_seconds
        self.daily_cap = daily_cap
        self._usage_path = usage_path
        self._sessions: dict[str, _SessionState] = {}
        self._lock = threading.Lock()
        self._day, self._count = self._load_usage()

    # ---------------------------------------------------------------- usage
    def _load_usage(self) -> tuple[str, int]:
        """Load the persisted daily counter, resetting if the day rolled over."""
        today = date.today().isoformat()
        if not self._usage_path or not self._usage_path.exists():
            return today, 0
        try:
            payload = json.loads(self._usage_path.read_text(encoding="utf-8"))
            if payload.get("day") == today:
                return today, int(payload.get("count", 0))
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("could not read usage file %s: %s", self._usage_path, exc)
        return today, 0

    def _persist_usage(self) -> None:
        """Write the daily counter, ignoring a read-only filesystem."""
        if not self._usage_path:
            return
        try:
            self._usage_path.parent.mkdir(parents=True, exist_ok=True)
            self._usage_path.write_text(
                json.dumps({"day": self._day, "count": self._count}), encoding="utf-8"
            )
        except OSError as exc:  # never fail a user request over telemetry
            logger.debug("could not persist usage: %s", exc)

    def _roll_day(self) -> None:
        """Reset the counter when the UTC day changes."""
        today = date.today().isoformat()
        if today != self._day:
            self._day, self._count = today, 0

    @property
    def used_today(self) -> int:
        """Requests consumed today."""
        with self._lock:
            self._roll_day()
            return self._count

    @property
    def remaining_today(self) -> int:
        """Requests left under the daily cap."""
        return max(0, self.daily_cap - self.used_today)

    # ---------------------------------------------------------------- checks
    def _prune(self, state: _SessionState, now: float) -> None:
        """Drop timestamps that have fallen out of the window."""
        cutoff = now - self.window_seconds
        state.timestamps = [t for t in state.timestamps if t > cutoff]

    def check(self, session_id: str) -> LimitDecision:
        """Check whether a session may make a request, without consuming quota.

        Args:
            session_id: Stable identifier for the browser session.

        Returns:
            The decision. Call :meth:`consume` only once the request is
            actually going ahead.
        """
        now = time.monotonic()
        with self._lock:
            self._roll_day()

            if self._count >= self.daily_cap:
                return LimitDecision(
                    allowed=False,
                    reason="daily_cap",
                    message=(
                        "This demo has reached its daily limit of "
                        f"{self.daily_cap} questions — it runs on a free API tier "
                        "with a fixed budget. The limit resets at 00:00 UTC. "
                        "You can still browse the corpus and example questions, "
                        "or run your own copy (see the README) for unlimited use."
                    ),
                    remaining_today=0,
                )

            state = self._sessions.setdefault(session_id, _SessionState())
            self._prune(state, now)
            if len(state.timestamps) >= self.requests_per_window:
                retry_after = int(self.window_seconds - (now - state.timestamps[0])) + 1
                minutes = max(1, retry_after // 60)
                return LimitDecision(
                    allowed=False,
                    reason="session_rate",
                    message=(
                        f"You have asked {self.requests_per_window} questions in the last "
                        f"{self.window_seconds // 60} minutes, which is this demo's limit "
                        f"per visitor. Please try again in about {minutes} minute(s)."
                    ),
                    retry_after_seconds=retry_after,
                    remaining_today=self.daily_cap - self._count,
                )

            return LimitDecision(allowed=True, remaining_today=self.daily_cap - self._count)

    def consume(self, session_id: str) -> None:
        """Record that a request was made.

        Args:
            session_id: Stable identifier for the browser session.
        """
        now = time.monotonic()
        with self._lock:
            self._roll_day()
            state = self._sessions.setdefault(session_id, _SessionState())
            self._prune(state, now)
            state.timestamps.append(now)
            self._count += 1
            self._persist_usage()

    def check_and_consume(self, session_id: str) -> LimitDecision:
        """Atomically check the limits and consume one request if allowed.

        Args:
            session_id: Stable identifier for the browser session.

        Returns:
            The decision. Quota is consumed only when ``allowed`` is True.
        """
        decision = self.check(session_id)
        if decision.allowed:
            self.consume(session_id)
            decision.remaining_today = self.remaining_today
        return decision
