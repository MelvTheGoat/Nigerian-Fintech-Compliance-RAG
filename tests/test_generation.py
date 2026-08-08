"""Tests for prompt assembly, the stub provider and the answer engine."""

from __future__ import annotations

import pytest

from src.constants import CONTEXT_BLOCK_PREFIX, INSUFFICIENT_CONTEXT_MARKER
from src.generation.answer import AnswerEngine
from src.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from src.generation.providers import ProviderError, StubProvider, build_provider
from src.retrieval.pipeline import HybridRetriever


@pytest.fixture
def engine(retriever: HybridRetriever) -> AnswerEngine:
    """An answer engine wired to the offline stub provider."""
    return AnswerEngine(retriever=retriever, provider=StubProvider())


# ----------------------------------------------------------------- prompts
def test_system_prompt_demands_grounding_and_refusal() -> None:
    """The refusal contract must be stated explicitly in the system prompt."""
    assert INSUFFICIENT_CONTEXT_MARKER in SYSTEM_PROMPT
    assert "ONLY" in SYSTEM_PROMPT
    assert "legal advice" in SYSTEM_PROMPT


def test_user_prompt_numbers_every_passage(retriever: HybridRetriever) -> None:
    """Each passage gets a marker, and the valid marker list matches."""
    results = retriever.retrieve("breach notification", top_k=3)
    prompt = build_user_prompt("breach notification", results)
    for index in range(1, len(results) + 1):
        assert f"{CONTEXT_BLOCK_PREFIX}S{index} " in prompt
    assert "Valid citation markers: S1" in prompt
    assert "QUESTION: breach notification" in prompt


def test_user_prompt_with_no_results_requests_refusal() -> None:
    """No passages means the model is told to refuse."""
    prompt = build_user_prompt("anything", [])
    assert INSUFFICIENT_CONTEXT_MARKER in prompt


# -------------------------------------------------------------------- stub
def test_stub_refuses_when_no_context_supplied() -> None:
    """An empty context yields the refusal sentinel."""
    output = "".join(StubProvider().stream(SYSTEM_PROMPT, build_user_prompt("q", [])))
    assert INSUFFICIENT_CONTEXT_MARKER in output


def test_stub_block_parsing_stops_at_the_context_terminator(
    retriever: HybridRetriever,
) -> None:
    """Regression: the trailer must not be absorbed into the last block.

    The prompt ends with instructions and the question itself. If the block
    parser runs past the ``=====`` rule, the question's own words land in the
    context and every question looks fully supported by it, which silently
    disables the stub's refusal path.
    """
    results = retriever.retrieve("breach notification", top_k=2)
    prompt = build_user_prompt("What are the KYC tiers in Atlantis?", results)
    blocks = StubProvider._parse_blocks(prompt)

    assert len(blocks) == len(results)
    combined = " ".join(body for _, body in blocks)
    assert "Atlantis" not in combined
    assert "Valid citation markers" not in combined
    assert StubProvider._parse_question(prompt) == "What are the KYC tiers in Atlantis?"


def test_stub_cites_only_supplied_markers(retriever: HybridRetriever) -> None:
    """Every marker the stub emits must be one it was given."""
    results = retriever.retrieve("breach notification", top_k=3)
    prompt = build_user_prompt("breach notification", results)
    output = "".join(StubProvider().stream(SYSTEM_PROMPT, prompt))
    valid = {f"S{i}" for i in range(1, len(results) + 1)}
    for marker in ("S1", "S2", "S3"):
        if f"[{marker}]" in output:
            assert marker in valid


def test_stub_refuses_an_off_topic_question(retriever: HybridRetriever) -> None:
    """The stub's lexical gate catches an obviously off-corpus question."""
    question = "Write me a Python script to scrape a website"
    results = retriever.retrieve(question, top_k=4)
    output = "".join(StubProvider().stream(SYSTEM_PROMPT, build_user_prompt(question, results)))
    assert INSUFFICIENT_CONTEXT_MARKER in output


# ---------------------------------------------------------------- provider
def test_build_provider_requires_a_key_for_real_providers() -> None:
    """A missing key fails with a message safe to show a user."""
    with pytest.raises(ProviderError) as excinfo:
        build_provider(provider="groq", api_key="", model="x")
    assert excinfo.value.user_message


def test_build_provider_rejects_unknown_provider() -> None:
    """An unknown provider name is a configuration error."""
    with pytest.raises(ProviderError, match="unknown LLM_PROVIDER"):
        build_provider(provider="nonesuch", api_key="k", model="m")


def test_openai_provider_requires_base_url() -> None:
    """The generic OpenAI-compatible provider needs an endpoint."""
    with pytest.raises(ProviderError, match="LLM_BASE_URL"):
        build_provider(provider="openai", api_key="k", model="m")


def test_stub_provider_needs_no_key() -> None:
    """The stub is always constructible, which keeps CI offline."""
    assert build_provider(provider="stub", api_key="", model="").name == "stub"


# ------------------------------------------------------------------ engine
def test_engine_answers_with_valid_citations(engine: AnswerEngine) -> None:
    """An end-to-end answer must cite only retrieved sources."""
    answer = engine.answer("What must a controller do when a personal data breach occurs?")
    assert answer.results
    assert not answer.is_refusal
    assert answer.cited_markers
    assert answer.verdict is not None
    assert answer.verdict.invalid_citations == []
    assert set(answer.cited_markers) <= set(answer.markers)


def test_engine_finalize_screens_invented_citations(engine: AnswerEngine) -> None:
    """finalize must strip markers the model invented."""
    results = engine.retrieve("breach notification", top_k=2)
    answer = engine.finalize("q", "Something happens [S7].", results)
    assert answer.verdict is not None
    assert answer.verdict.invalid_citations == ["S7"]
    assert "[S7]" not in answer.text


def test_engine_reports_provider_failure_without_losing_sources(
    retriever: HybridRetriever,
) -> None:
    """A provider outage must still leave the user with the retrieved passages."""

    class BrokenProvider:
        name = "broken"
        model = "broken"

        def stream(self, system_prompt: str, user_prompt: str):  # type: ignore[no-untyped-def]
            raise ProviderError("upstream is down")
            yield  # pragma: no cover - unreachable, makes this a generator

    engine = AnswerEngine(retriever=retriever, provider=BrokenProvider())  # type: ignore[arg-type]
    answer = engine.answer("breach notification")
    assert answer.error
    assert answer.results
    assert answer.text == ""


def test_engine_streams_incrementally(engine: AnswerEngine) -> None:
    """Streaming must yield more than one chunk so the UI can render early."""
    results = engine.retrieve("breach notification", top_k=3)
    deltas = list(engine.stream_answer("breach notification", results=results))
    assert len(deltas) > 1
