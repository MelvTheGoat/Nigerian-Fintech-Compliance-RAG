"""End-to-end answering: understand the question, retrieve, generate, screen.

The streaming path (used by the API) and the blocking path (used by evaluation
and tests) share one implementation, so what is evaluated is what ships.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from src.constants import INSUFFICIENT_CONTEXT_MARKER
from src.generation.prompts import (
    CONDENSE_SYSTEM_PROMPT,
    build_condense_prompt,
    build_system_prompt,
    build_user_prompt,
)
from src.generation.providers import LLMProvider, ProviderError
from src.guardrails.output_guard import OutputVerdict, check_answer
from src.retrieval.index import RetrievedPassage, SearchFilters
from src.retrieval.manager import IndexManager
from src.textutils import RESTART, collect

logger = logging.getLogger(__name__)


@dataclass
class PreparedQuestion:
    """A question ready for generation: what was searched and what was found."""

    question: str
    search_query: str
    passages: list[RetrievedPassage]
    history: list[dict[str, str]] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def markers(self) -> list[str]:
        """Citation markers for the passages, in order."""
        return [f"S{i}" for i in range(1, len(self.passages) + 1)]


@dataclass
class GeneratedAnswer:
    """A complete answer plus everything needed to verify or debug it."""

    question: str
    text: str
    search_query: str = ""
    passages: list[RetrievedPassage] = field(default_factory=list)
    verdict: OutputVerdict | None = None
    error: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def markers(self) -> list[str]:
        """Citation markers that were offered to the model."""
        return [f"S{i}" for i in range(1, len(self.passages) + 1)]

    @property
    def is_refusal(self) -> bool:
        """True when the system declined to answer for lack of support."""
        return bool(self.verdict and self.verdict.is_refusal)

    @property
    def cited_markers(self) -> list[str]:
        """Valid markers the answer cites."""
        return self.verdict.cited_markers if self.verdict else []


class AnswerEngine:
    """Retrieval-augmented answering over the live index."""

    def __init__(
        self,
        index: IndexManager,
        provider: LLMProvider,
        max_history_turns: int = 6,
    ) -> None:
        """Bind the search index to a generation provider.

        Args:
            index: Live index manager.
            provider: Streaming generation provider.
            max_history_turns: Earlier messages kept for follow-up questions.
        """
        self.index = index
        self.provider = provider
        self.max_history_turns = max_history_turns

    # -------------------------------------------------------------- retrieve
    def condense(self, question: str, history: list[dict[str, str]]) -> str:
        """Rewrite a follow-up question so it can be searched on its own.

        Falls back to the previous user question plus this one when the
        provider cannot rewrite (offline stub, or an API error).
        """
        if not history:
            return question
        previous = next((t["content"] for t in reversed(history) if t.get("role") == "user"), "")
        if self.provider.name != "stub":
            try:
                rewritten = collect(
                    self.provider.stream(
                        CONDENSE_SYSTEM_PROMPT, build_condense_prompt(question, history)
                    )
                ).strip()
                rewritten = rewritten.strip('"').splitlines()[0].strip() if rewritten else ""
                if 3 <= len(rewritten) <= 600:
                    return rewritten
            except ProviderError as exc:
                logger.info("question rewrite failed, using fallback: %s", exc)
        return f"{previous} {question}".strip() if previous else question

    def prepare(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
    ) -> PreparedQuestion:
        """Turn a (possibly follow-up) question into retrieved passages."""
        history = (history or [])[-self.max_history_turns :]
        started = time.perf_counter()
        search_query = self.condense(question, history)
        condensed = time.perf_counter()
        passages = self.index.search(
            search_query, top_k=top_k, filters=filters, complete_clauses=True
        )
        searched = time.perf_counter()
        return PreparedQuestion(
            question=question,
            search_query=search_query,
            passages=passages,
            history=history,
            timings={
                "condense_ms": round((condensed - started) * 1000, 1),
                "search_ms": round((searched - condensed) * 1000, 1),
            },
        )

    # -------------------------------------------------------------- generate
    def stream(self, prepared: PreparedQuestion) -> Iterator[str]:
        """Stream raw model output for a prepared question.

        Guardrails are applied by :meth:`finalize` once the whole answer is in,
        since citations can only be checked on the complete text.

        A quick model sometimes says the passages hold no answer when they do.
        So that verdict needs a second opinion: only when another model agrees
        is the question declined.

        Raises:
            ProviderError: Propagated from the provider, also when nobody could
                give the second opinion: a wrong "the library does not say" is
                worse than none.
        """
        system_prompt = build_system_prompt()
        user_prompt = build_user_prompt(prepared.question, prepared.passages, prepared.history)

        def shorten(max_chars: int) -> str:
            return build_user_prompt(
                prepared.question, prepared.passages, prepared.history, max_chars
            )

        text = ""
        for delta in self.provider.stream(system_prompt, user_prompt, shorten=shorten):
            text = "" if delta is RESTART else text + delta
            yield delta
        if INSUFFICIENT_CONTEXT_MARKER not in text or not prepared.passages:
            return
        second = collect(
            self.provider.stream(system_prompt, user_prompt, second_look=True, shorten=shorten)
        )
        if INSUFFICIENT_CONTEXT_MARKER not in second:
            yield RESTART
            yield second

    def finalize(self, prepared: PreparedQuestion, raw_answer: str) -> GeneratedAnswer:
        """Screen a fully generated answer."""
        verdict = check_answer(raw_answer, prepared.markers)
        return GeneratedAnswer(
            question=prepared.question,
            text=verdict.text,
            search_query=prepared.search_query,
            passages=prepared.passages,
            verdict=verdict,
            meta={
                "provider": self.provider.name,
                "model": self.provider.model,
                **prepared.timings,
            },
        )

    def answer(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
    ) -> GeneratedAnswer:
        """Answer end to end without streaming.

        Provider failures are captured in :attr:`GeneratedAnswer.error` rather
        than raised, so the caller can still show the retrieved sources.
        """
        return self.complete(self.prepare(question, history=history, filters=filters, top_k=top_k))

    def complete(self, prepared: PreparedQuestion) -> GeneratedAnswer:
        """Generate and screen the answer to an already prepared question.

        Provider failures are captured in :attr:`GeneratedAnswer.error`.
        """
        started = time.perf_counter()
        try:
            raw = collect(self.stream(prepared))
        except ProviderError as exc:
            logger.warning("generation failed: %s", exc)
            return GeneratedAnswer(
                question=prepared.question,
                text="",
                search_query=prepared.search_query,
                passages=prepared.passages,
                error=exc.user_message,
                meta={"provider": self.provider.name, "model": self.provider.model},
            )
        result = self.finalize(prepared, raw)
        result.meta["generate_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return result
