"""Prompt assembly and the answer engine (offline stub provider)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from datetime import date

from src.constants import INSUFFICIENT_CONTEXT_MARKER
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


class _TwoMinds:
    """Declines at first; ``second`` is what it says when asked again."""

    name = "two-minds"
    model = "m"

    def __init__(self, second: str) -> None:
        self.second = second
        self.looks: list[bool] = []

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        second_look: bool = False,
        shorten: Callable[[int], str] | None = None,
    ) -> Iterator[str]:
        self.looks.append(second_look)
        yield self.second if second_look else INSUFFICIENT_CONTEXT_MARKER


def test_a_question_is_declined_only_when_two_models_agree(index_manager: IndexManager) -> None:
    question = "Within how many hours must a data breach be notified?"
    mistaken = _TwoMinds("Within 72 hours [S1].")
    answer = AnswerEngine(index_manager, mistaken).answer(question)
    assert not answer.is_refusal
    assert answer.text == "Within 72 hours [S1]."
    assert mistaken.looks == [False, True]

    agreed = _TwoMinds(INSUFFICIENT_CONTEXT_MARKER)
    assert AnswerEngine(index_manager, agreed).answer(question).is_refusal


def test_a_refusal_nobody_could_confirm_is_reported_as_a_failure(
    index_manager: IndexManager,
) -> None:
    class Alone(_TwoMinds):
        def stream(
            self,
            system_prompt: str,
            user_prompt: str,
            second_look: bool = False,
            shorten: Callable[[int], str] | None = None,
        ) -> Iterator[str]:
            if second_look:
                raise ProviderError("down", "Please ask again.")
            yield INSUFFICIENT_CONTEXT_MARKER

    answer = AnswerEngine(index_manager, Alone("")).answer("Who must register?")
    assert not answer.is_refusal
    assert answer.error == "Please ask again."


def test_what_changed_a_document_is_shown_to_the_model_even_when_it_is_in_force(
    index_manager: IndexManager,
) -> None:
    passage = index_manager.search("Tier 1 limit", top_k=1)[0]
    chunk = dataclasses.replace(passage.chunk, status="active", status_note="Limits replaced.")
    prompt = build_user_prompt("Tier 1?", [dataclasses.replace(passage, chunk=chunk)])
    assert "Status: in force" in prompt
    assert "(Note: Limits replaced.)" in prompt


def test_a_prompt_with_a_size_limit_keeps_the_best_passages(index_manager: IndexManager) -> None:
    passages = index_manager.search("data breach", top_k=4)
    whole = build_user_prompt("Who must be told?", passages)
    shorter = build_user_prompt("Who must be told?", passages, max_chars=len(whole) - 1)
    assert "### SOURCE S3 |" in shorter
    assert "### SOURCE S4 |" not in shorter
    assert "Valid citation markers: S1, S2, S3." in shorter
    least = build_user_prompt("Who must be told?", passages, max_chars=10)
    assert "### SOURCE S1 |" in least and "Who must be told?" in least
