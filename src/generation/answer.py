"""End-to-end answer generation: retrieve, prompt, stream, screen.

Exposes both a streaming API (used by the UI) and a blocking one (used by the
evaluation harness), sharing one code path so what is evaluated is what ships.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from src.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from src.generation.providers import LLMProvider, ProviderError
from src.guardrails.output_guard import OutputVerdict, check_answer
from src.retrieval.pipeline import HybridRetriever, RetrievalResult

logger = logging.getLogger(__name__)


@dataclass
class GeneratedAnswer:
    """A complete answer plus everything needed to verify or debug it.

    Attributes:
        question: The sanitised question that was asked.
        text: Display-ready answer text.
        results: Retrieved chunks, in the order they were given to the model.
        verdict: Output guardrail verdict.
        error: User-facing error message when generation failed.
        markers: Valid citation markers for this answer.
        meta: Diagnostics (provider, model, timings).
    """

    question: str
    text: str
    results: list[RetrievalResult] = field(default_factory=list)
    verdict: OutputVerdict | None = None
    error: str = ""
    markers: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def is_refusal(self) -> bool:
        """True when the system declined to answer for lack of support."""
        return bool(self.verdict and self.verdict.is_refusal)

    @property
    def cited_markers(self) -> list[str]:
        """Valid markers the answer cites."""
        return self.verdict.cited_markers if self.verdict else []


class AnswerEngine:
    """Retrieval-augmented answering over a built index.

    Attributes:
        retriever: The hybrid retriever.
        provider: The generation provider.
    """

    def __init__(self, retriever: HybridRetriever, provider: LLMProvider) -> None:
        """Bind a retriever to a generation provider.

        Args:
            retriever: Hybrid retriever over the built index.
            provider: Streaming generation provider.
        """
        self.retriever = retriever
        self.provider = provider

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievalResult]:
        """Retrieve supporting passages for a question.

        Args:
            question: Sanitised question.
            top_k: Override the configured number of passages.

        Returns:
            Retrieved results, best first.
        """
        return self.retriever.retrieve(question, top_k=top_k)

    def stream_answer(
        self,
        question: str,
        results: list[RetrievalResult] | None = None,
        top_k: int | None = None,
    ) -> Iterator[str]:
        """Stream raw model output for a question.

        Guardrails are *not* applied to the stream itself - they need the whole
        answer to check citations. The UI streams this for responsiveness and
        then replaces the text with :meth:`finalize` output.

        Args:
            question: Sanitised question.
            results: Pre-retrieved passages; retrieved here when omitted.
            top_k: Override the configured number of passages.

        Yields:
            Raw text deltas.

        Raises:
            ProviderError: Propagated from the provider.
        """
        if results is None:
            results = self.retrieve(question, top_k=top_k)
        user_prompt = build_user_prompt(question, results)
        yield from self.provider.stream(SYSTEM_PROMPT, user_prompt)

    def finalize(
        self,
        question: str,
        raw_answer: str,
        results: list[RetrievalResult],
    ) -> GeneratedAnswer:
        """Apply output guardrails to a fully streamed answer.

        Args:
            question: Sanitised question.
            raw_answer: Concatenated model output.
            results: The passages that were supplied to the model.

        Returns:
            The screened :class:`GeneratedAnswer`.
        """
        markers = [f"S{i}" for i in range(1, len(results) + 1)]
        verdict = check_answer(raw_answer, markers)
        return GeneratedAnswer(
            question=question,
            text=verdict.text,
            results=results,
            verdict=verdict,
            markers=markers,
            meta={"provider": self.provider.name, "model": self.provider.model},
        )

    def answer(self, question: str, top_k: int | None = None) -> GeneratedAnswer:
        """Answer a question end to end, without streaming.

        Args:
            question: Sanitised question.
            top_k: Override the configured number of passages.

        Returns:
            The screened answer. Provider failures are captured in
            :attr:`GeneratedAnswer.error` rather than raised, so the caller can
            still show the retrieved sources.
        """
        results = self.retrieve(question, top_k=top_k)
        try:
            raw = "".join(self.stream_answer(question, results=results))
        except ProviderError as exc:
            logger.warning("generation failed: %s", exc)
            return GeneratedAnswer(
                question=question,
                text="",
                results=results,
                error=exc.user_message,
                markers=[f"S{i}" for i in range(1, len(results) + 1)],
                meta={"provider": self.provider.name, "model": self.provider.model},
            )
        return self.finalize(question, raw, results)
