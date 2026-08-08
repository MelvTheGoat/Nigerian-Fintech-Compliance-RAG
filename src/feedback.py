"""Append-only feedback log.

Thumbs up/down is the cheapest evaluation signal a deployed RAG system has, and
the only one that comes from real questions rather than a golden set someone
wrote in advance. Records are JSON lines so they can be read with ``pandas`` or
``jq`` without a schema migration.

On Hugging Face Spaces the container filesystem is ephemeral: this log survives
restarts of the app but not a rebuild of the Space. Persisting it properly means
attaching a Dataset repo, which is documented in DEPLOY.md as an optional step.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.guardrails.pii import redact_pii

logger = logging.getLogger(__name__)


def log_feedback(
    path: Path,
    session_id: str,
    question: str,
    answer: str,
    rating: str,
    citations: list[str],
    meta: dict[str, Any] | None = None,
) -> bool:
    """Append one feedback record.

    The question and answer are PII-scrubbed again on the way in. They were
    already scrubbed when they passed through the guardrails, but this log is
    the thing most likely to be exported and shared, so it re-checks rather than
    trusting an upstream invariant.

    Args:
        path: JSONL file to append to.
        session_id: Opaque session identifier.
        question: The question that was asked.
        answer: The answer that was shown.
        rating: ``"up"`` or ``"down"``.
        citations: Citation markers the answer used.
        meta: Extra diagnostics (provider, model, retrieval scores).

    Returns:
        True when the record was written. A read-only filesystem returns False
        rather than raising: losing telemetry must never break the app.
    """
    scrubbed_question, _ = redact_pii(question)
    scrubbed_answer, _ = redact_pii(answer)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "rating": rating,
        "question": scrubbed_question,
        "answer": scrubbed_answer,
        "citations": citations,
        "meta": meta or {},
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return True
    except OSError as exc:
        logger.warning("could not write feedback to %s: %s", path, exc)
        return False


def read_feedback(path: Path) -> list[dict[str, Any]]:
    """Read all feedback records.

    Args:
        path: JSONL file to read.

    Returns:
        Parsed records; an empty list when the file does not exist. Malformed
        lines are skipped.
    """
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records
