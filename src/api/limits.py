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
from starlette.types import ASGIApp, Message, Receive, Scope, Send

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


#: Largest request body accepted. The biggest legitimate request, a question
#: with a full conversation history, is well under this.
MAX_BODY_BYTES = 512 * 1024


class BodySizeLimit:
    """ASGI middleware refusing request bodies over ``max_bytes`` with 413.

    A declared ``Content-Length`` is checked up front. A body sent without one
    (chunked) is read here, up to the limit, and handed on to the app, so the
    limit cannot be bypassed by omitting the header. Responses, including
    streamed answers, pass through untouched.
    """

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope.get("headers", [])).get(b"content-length")
        if declared is not None:
            if declared.isdigit() and int(declared) > self.max_bytes:
                await _too_large(send)
                return
            await self.app(scope, receive, send)
            return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break  # the client went away; let the app see an empty body
            body += message.get("body", b"")
            if len(body) > self.max_bytes:
                await _too_large(send)
                return
            if not message.get("more_body", False):
                break

        delivered = False

        async def replay() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


async def _too_large(send: Send) -> None:
    body = b'{"detail":"Request body too large."}'
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


#: Content-Security-Policy for the website: everything from this origin only.
SITE_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; "
    "img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'self'; "
    "form-action 'self'; frame-ancestors 'none'"
)
#: The interactive API docs load their own scripts and styles from a CDN.
_CSP_EXEMPT = ("/docs", "/redoc", "/openapi.json")


class SecurityHeaders:
    """ASGI middleware adding browser security headers to every response."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        exempt = str(scope.get("path", "")).startswith(_CSP_EXEMPT)

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {name.lower() for name, _ in headers}
                extra = [
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"strict-origin-when-cross-origin"),
                    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
                ]
                if not exempt:
                    extra += [
                        (b"content-security-policy", SITE_CSP.encode()),
                        (b"x-frame-options", b"DENY"),
                    ]
                headers += [(k, v) for k, v in extra if k not in present]
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)
