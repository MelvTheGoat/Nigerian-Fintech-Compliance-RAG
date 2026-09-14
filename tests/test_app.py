"""Smoke tests for the Streamlit entry point.

``app.py`` is the only module with no unit coverage, and it is the one a
deployment actually executes. These tests drive it through Streamlit's own
``AppTest`` harness, which runs the script the way the server would.

They are hermetic like the rest of the suite: the ONNX embedder is swapped for
the hashing one so nothing downloads MiniLM, and the rate limiter and feedback
log are redirected into ``tmp_path`` so a test run cannot consume the real demo
quota. The committed ``index/`` is used as-is, which also checks that it loads.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.retrieval.embedder as embedder_module
from app import EXAMPLE_QUESTIONS

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    """Return a run AppTest with no network access and throwaway state."""
    monkeypatch.setattr(
        embedder_module,
        "get_embedder",
        lambda kind="onnx", cache_dir=None: embedder_module.HashingEmbedder(),
    )
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.setenv("USAGE_DB_PATH", str(tmp_path / "usage.json"))
    monkeypatch.setenv("FEEDBACK_LOG_PATH", str(tmp_path / "feedback.jsonl"))

    # load_engine and load_limiter are cache_resource-backed, so a stale entry
    # from a previous test would ignore the env above.
    st.cache_resource.clear()
    return AppTest.from_file(str(APP_PATH), default_timeout=120).run()


def test_app_starts_without_exceptions(app: AppTest) -> None:
    """The script runs end to end against the committed index."""
    assert not app.exception


def test_heading_is_plain_text(app: AppTest) -> None:
    """The title carries no decoration."""
    assert [t.value for t in app.title] == ["Nigerian Fintech Regulation Assistant"]


def test_no_sidebar_is_rendered(app: AppTest) -> None:
    """Nothing writes to the sidebar, so Streamlit renders none."""
    assert len(app.sidebar) == 0


def test_sample_corpus_warning_is_shown(app: AppTest) -> None:
    """A non-authoritative index must say so on the page itself.

    This is the disclosure that used to live in the sidebar. If it regresses,
    the app presents paraphrased summaries as though they were regulation.
    """
    assert any("Sample corpus" in w.value for w in app.warning)


def test_disclaimer_and_quota_are_present(app: AppTest) -> None:
    """The legal disclaimer and the remaining quota both render."""
    captions = [c.value for c in app.caption]
    assert any("not legal advice" in c for c in captions)
    assert any("Demo quota" in c for c in captions)


def test_example_questions_are_offered_on_a_fresh_session(app: AppTest) -> None:
    """An empty history offers every example as a clickable button."""
    assert len(app.button) == len(EXAMPLE_QUESTIONS)
