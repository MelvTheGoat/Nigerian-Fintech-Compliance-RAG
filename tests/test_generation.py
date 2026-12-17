"""Prompt assembly and the answer engine (offline stub provider)."""

from __future__ import annotations

from datetime import date

from src.generation.answer import AnswerEngine
from src.generation.prompts import build_system_prompt, build_user_prompt
from src.generation.providers import ProviderError, StubProvider, UnavailableProvider
from src.retrieval.manager import IndexManager


def test_system_prompt_is_dated() -> None:
    prompt = build_system_prompt(date(2026, 12, 17))
    assert "17 December 2026" in prompt
    assert "INSUFFICIENT_CONTEXT" in prompt


def test_context_blocks_carry_provenance(index_manager: IndexManager) -> None:
    passages = index_manager.search("Tier 1 account maximum single deposit")
    prompt = build_user_prompt("What is the Tier 1 limit?", passages)
    assert "### SOURCE S1 |" in prompt
    assert "Ref FPR/DIR/GEN/CIR/07/099" in prompt
    assert "Status: SUPERSEDED" in prompt
    assert "Replaced by the 2026 revision." in prompt
    assert "02 Mar 2026" in prompt


def test_history_is_included_but_marked_as_not_a_source(index_manager: IndexManager) -> None:
    passages = index_manager.search("breach notification")
    history = [
        {"role": "user", "content": "Tell me about breach notification."},
        {"role": "assistant", "content": "Controllers must notify the Commission [S1]."},
    ]
    prompt = build_user_prompt("And the data subject?", passages, history)
    assert prompt.startswith("CONVERSATION SO FAR (for context only; it is not a source)")


def test_engine_answers_with_valid_citations(index_manager: IndexManager) -> None:
    engine = AnswerEngine(index_manager, StubProvider())
    result = engine.answer("Within how many hours must a data breach be notified?")
    assert not result.error
    assert not result.is_refusal
    assert result.cited_markers
    assert set(result.cited_markers) <= set(result.markers)
    assert any("72 hours" in p.chunk.text for p in result.passages)


def test_follow_up_is_searched_with_context(index_manager: IndexManager) -> None:
    engine = AnswerEngine(index_manager, StubProvider())
    history = [{"role": "user", "content": "What are the Tier 1 account limits?"}]
    prepared = engine.prepare("and for tier 2?", history=history)
    assert "Tier 1 account limits" in prepared.search_query
    assert any("Tier 2" in p.chunk.text for p in prepared.passages)


def test_off_topic_question_is_refused(index_manager: IndexManager) -> None:
    engine = AnswerEngine(index_manager, StubProvider())
    result = engine.answer("What is the capital city of Kenya and its population?")
    assert result.is_refusal


def test_missing_provider_keeps_sources(index_manager: IndexManager) -> None:
    provider = UnavailableProvider(ProviderError("no key", user_message="No key configured."))
    engine = AnswerEngine(index_manager, provider)
    result = engine.answer("breach notification deadline")
    assert result.error == "No key configured."
    assert result.passages
