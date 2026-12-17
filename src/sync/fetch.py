"""Downloading regulator files safely.

Regulator sites misbehave in predictable ways: they serve an HTML error page
with a 200 status where a PDF should be, time out under load, and move files.
Every download is therefore validated (a PDF must start with ``%PDF``), retried
with backoff on transient failures, and stored content-addressed so an
unchanged file is never stored twice.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from src.sources.base import USER_AGENT

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


@dataclass
class FetchResult:
    """Outcome of one download.

    Attributes:
        status: ``ok``, ``not_modified`` or ``error``.
        content: File bytes when ``status == "ok"``.
        sha256: Hex digest of ``content``.
        etag: ETag header, for conditional re-checks.
        last_modified: Last-Modified header, for conditional re-checks.
        error: Human-readable reason when ``status == "error"``.
        permanent: True when retrying later is pointless (404, not a PDF).
    """

    status: str
    content: bytes = b""
    sha256: str = ""
    etag: str = ""
    last_modified: str = ""
    error: str = ""
    permanent: bool = False


def make_client(timeout: float = 120.0) -> httpx.Client:
    """HTTP client configured for regulator sites."""
    return httpx.Client(
        headers={"User-Agent": USER_AGENT, "Accept": "*/*"},
        timeout=httpx.Timeout(timeout, connect=30.0),
        follow_redirects=True,
        limits=httpx.Limits(max_connections=8, max_keepalive_connections=8),
    )


def sha256_hex(content: bytes) -> str:
    """Hex SHA-256 of ``content``."""
    return hashlib.sha256(content).hexdigest()


def fetch_document(
    client: httpx.Client,
    url: str,
    media_type: str = "pdf",
    etag: str = "",
    last_modified: str = "",
    attempts: int = 3,
) -> FetchResult:
    """Download ``url``, validating that the payload is what we expect.

    Args:
        client: HTTP client.
        url: File URL.
        media_type: ``pdf`` (validated by magic bytes) or ``html``.
        etag: Previous ETag, sent as ``If-None-Match``.
        last_modified: Previous Last-Modified, sent as ``If-Modified-Since``.
        attempts: Tries before giving up on transient errors.

    Returns:
        The :class:`FetchResult`. Never raises for network or HTTP errors.
    """
    headers: dict[str, str] = {}
    if etag:
        headers["If-None-Match"] = etag
    if last_modified:
        headers["If-Modified-Since"] = last_modified

    last_error = ""
    for attempt in range(1, attempts + 1):
        try:
            response = client.get(url, headers=headers)
        except httpx.HTTPError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(min(2**attempt, 20))
            continue

        if response.status_code == 304:
            return FetchResult(status="not_modified", etag=etag, last_modified=last_modified)
        if response.status_code in _RETRYABLE_STATUS:
            last_error = f"HTTP {response.status_code}"
            time.sleep(min(2**attempt, 20))
            continue
        if response.status_code >= 400:
            return FetchResult(
                status="error",
                error=f"HTTP {response.status_code}",
                permanent=response.status_code in {404, 410},
            )

        content = response.content
        if media_type == "pdf" and b"%PDF" not in content[:1024]:
            kind = response.headers.get("content-type", "unknown type")
            return FetchResult(
                status="error",
                error=f"expected a PDF, got {kind} ({len(content)} bytes)",
                permanent=True,
            )
        if not content:
            return FetchResult(status="error", error="empty response")
        return FetchResult(
            status="ok",
            content=content,
            sha256=sha256_hex(content),
            etag=response.headers.get("etag", ""),
            last_modified=response.headers.get("last-modified", ""),
        )
    return FetchResult(status="error", error=last_error or "failed after retries")


def store_raw(raw_dir: Path, content: bytes, sha256: str, suffix: str) -> Path:
    """Write ``content`` to content-addressed storage, returning its path."""
    target = raw_dir / sha256[:2] / f"{sha256}{suffix}"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        tmp.write_bytes(content)
        tmp.replace(target)
    return target
