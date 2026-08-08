"""Tests for rate limiting, the daily cap and feedback logging."""

from __future__ import annotations

import json
from pathlib import Path

from src.feedback import log_feedback, read_feedback
from src.limits import RateLimiter


def test_session_window_allows_then_blocks() -> None:
    """A session may make its allowance, then is told to wait."""
    limiter = RateLimiter(requests_per_window=3, window_seconds=300, daily_cap=100)
    for _ in range(3):
        assert limiter.check_and_consume("session-a").allowed

    decision = limiter.check_and_consume("session-a")
    assert not decision.allowed
    assert decision.reason == "session_rate"
    assert decision.retry_after_seconds > 0
    assert "limit" in decision.message.lower()


def test_sessions_are_independent() -> None:
    """One noisy visitor must not lock out everyone else."""
    limiter = RateLimiter(requests_per_window=2, window_seconds=300, daily_cap=100)
    for _ in range(2):
        limiter.check_and_consume("noisy")
    assert not limiter.check_and_consume("noisy").allowed
    assert limiter.check_and_consume("quiet").allowed


def test_daily_cap_blocks_every_session() -> None:
    """The global cap is what actually bounds the API bill."""
    limiter = RateLimiter(requests_per_window=100, window_seconds=300, daily_cap=3)
    for index in range(3):
        assert limiter.check_and_consume(f"session-{index}").allowed

    decision = limiter.check_and_consume("fresh-session")
    assert not decision.allowed
    assert decision.reason == "daily_cap"
    assert "daily limit" in decision.message
    assert "00:00 UTC" in decision.message
    assert limiter.remaining_today == 0


def test_check_does_not_consume_quota() -> None:
    """check() is a peek; only consume() spends."""
    limiter = RateLimiter(requests_per_window=1, window_seconds=300, daily_cap=10)
    assert limiter.check("s").allowed
    assert limiter.check("s").allowed
    assert limiter.used_today == 0


def test_remaining_today_tracks_consumption() -> None:
    """The sidebar counter must reflect real usage."""
    limiter = RateLimiter(requests_per_window=10, window_seconds=300, daily_cap=5)
    limiter.check_and_consume("s")
    assert limiter.remaining_today == 4


def test_usage_persists_across_restarts(tmp_path: Path) -> None:
    """A container restart within the same day must not reset the cap."""
    usage = tmp_path / "usage.json"
    first = RateLimiter(requests_per_window=10, window_seconds=300, daily_cap=5, usage_path=usage)
    first.check_and_consume("s")
    first.check_and_consume("s")

    second = RateLimiter(requests_per_window=10, window_seconds=300, daily_cap=5, usage_path=usage)
    assert second.used_today == 2
    assert second.remaining_today == 3


def test_corrupt_usage_file_is_ignored(tmp_path: Path) -> None:
    """Bad telemetry state must not break the app."""
    usage = tmp_path / "usage.json"
    usage.write_text("not json at all", encoding="utf-8")
    limiter = RateLimiter(daily_cap=5, usage_path=usage)
    assert limiter.used_today == 0


def test_stale_usage_file_resets(tmp_path: Path) -> None:
    """Yesterday's count must not consume today's budget."""
    usage = tmp_path / "usage.json"
    usage.write_text(json.dumps({"day": "1999-01-01", "count": 999}), encoding="utf-8")
    limiter = RateLimiter(daily_cap=5, usage_path=usage)
    assert limiter.used_today == 0


# ------------------------------------------------------------------ feedback
def test_feedback_round_trip(tmp_path: Path) -> None:
    """A logged rating must read back with its metadata."""
    path = tmp_path / "feedback.jsonl"
    assert log_feedback(
        path=path,
        session_id="abc",
        question="What are the Tier 1 limits?",
        answer="N100,000 [S1].",
        rating="up",
        citations=["S1"],
        meta={"provider": "stub"},
    )
    records = read_feedback(path)
    assert len(records) == 1
    assert records[0]["rating"] == "up"
    assert records[0]["citations"] == ["S1"]
    assert records[0]["meta"]["provider"] == "stub"


def test_feedback_scrubs_pii(tmp_path: Path) -> None:
    """The feedback log is the most exportable artifact, so it re-scrubs."""
    path = tmp_path / "feedback.jsonl"
    log_feedback(
        path=path,
        session_id="abc",
        question="Customer ada@example.com asked about tiers",
        answer="See [S1].",
        rating="down",
        citations=["S1"],
    )
    assert "ada@example.com" not in read_feedback(path)[0]["question"]


def test_read_feedback_on_missing_file(tmp_path: Path) -> None:
    """No feedback yet is an empty list, not an error."""
    assert read_feedback(tmp_path / "absent.jsonl") == []


def test_read_feedback_skips_malformed_lines(tmp_path: Path) -> None:
    """A truncated write must not poison the whole log."""
    path = tmp_path / "feedback.jsonl"
    path.write_text('{"rating": "up"}\nnot-json\n', encoding="utf-8")
    assert len(read_feedback(path)) == 1
