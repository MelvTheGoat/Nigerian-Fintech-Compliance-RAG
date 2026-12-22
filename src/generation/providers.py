"""Provider-agnostic streaming chat completion.

Generation is an HTTP call to a hosted model API. Which API is a deployment
decision, not an architectural one, so every provider implements the same
two-method interface and is selected by ``LLM_PROVIDER``.

Providers:
    ``groq``   OpenAI-compatible and fast.
    ``gemini`` Google AI Studio, through its OpenAI-compatible endpoint.
    ``openai`` Any OpenAI-compatible base URL (OpenAI, Together, OpenRouter,
               a self-hosted vLLM or Ollama). Set ``LLM_BASE_URL``.
    ``stub``   No network. Deterministic extractive output, used by tests, CI
               and the evaluation harness so they never need a key.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterator
from typing import Any, Protocol

import httpx

logger = logging.getLogger(__name__)

#: A rule of "=" characters closes the source-passage section of the prompt.
_CONTEXT_TERMINATOR = re.compile(r"^={5,}\s*$")

_USER_FACING_ERROR = (
    "The answer service is unavailable right now (the language-model API did not "
    "respond). The sources below were still found for your question."
)


class ProviderError(RuntimeError):
    """Raised when a generation provider fails.

    Attributes:
        user_message: Text safe to show an end user.
    """

    def __init__(self, message: str, user_message: str = _USER_FACING_ERROR) -> None:
        """Initialise the error.

        Args:
            message: Technical message for logs.
            user_message: Message safe for the UI.
        """
        super().__init__(message)
        self.user_message = user_message


class LLMProvider(Protocol):
    """Streaming chat completion interface."""

    #: Identifier shown in the UI.
    name: str
    #: Model id in use.
    model: str

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Yield answer text incrementally."""
        ...


#: Added when a model stops at the length limit, so that a partial answer is
#: never mistaken for a complete one.
TRUNCATION_NOTICE = (
    "\n\n**This answer is incomplete: it reached the length limit.** Ask a narrower "
    "question, or read the sources in full."
)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

#: Replies that mean "try again" rather than "this request is wrong".
_BUSY_STATUS = {408, 429, 500, 502, 503, 504, 529}
#: How long a model may stay silent before the next one is tried.
_SWITCH_AFTER_SECONDS = 20.0


class _ModelBusyError(Exception):
    """The model did not start answering; another attempt may succeed."""


class OpenAICompatibleProvider:
    """Any endpoint that speaks the OpenAI ``/chat/completions`` protocol."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float,
        max_tokens: int,
        timeout: float,
        reasoning_effort: str = "",
        retry_delay: float = 1.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Configure the provider.

        Args:
            name: Display name.
            base_url: API root, without a trailing slash.
            api_key: Bearer token.
            model: Model id, or several separated by commas. The first is
                used; the others stand in, in order, when it is overloaded.
            temperature: Sampling temperature; 0 for reproducible answers.
            max_tokens: Response cap - also a cost control. For models that
                reason before answering, the reasoning counts towards it.
            timeout: Per-request timeout in seconds.
            reasoning_effort: Sent when set, e.g. ``low``.
            retry_delay: Pause before another attempt, in seconds.
            transport: HTTP transport override, for tests.
        """
        self.name = name
        self.models = [m.strip() for m in model.split(",") if m.strip()] or [""]
        self.model = self.models[0]
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._reasoning_effort = reasoning_effort
        self._retry_delay = retry_delay
        self._transport = transport

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Stream a completion, moving to the next model if one is overloaded.

        Args:
            system_prompt: System instruction.
            user_prompt: User content including retrieved context.

        Yields:
            Text deltas in order.

        Raises:
            ProviderError: On any transport or API error.
        """
        # When every model is overloaded, the first earns one more try: such
        # spikes usually pass in seconds.
        attempts = [*self.models, self.models[0]]
        error = ""
        for number, model in enumerate(attempts):
            last = number == len(attempts) - 1
            has_stand_in = number + 1 < len(self.models)
            timeout = min(self._timeout, _SWITCH_AFTER_SECONDS) if has_stand_in else self._timeout
            try:
                yield from self._stream_model(model, system_prompt, user_prompt, timeout)
                return
            except httpx.TimeoutException as exc:
                error = f"{model} timed out"
                if not has_stand_in:
                    raise ProviderError(f"{self.name}: {error}") from exc
            except _ModelBusyError as exc:
                error = str(exc)
                if last:
                    break
                time.sleep(self._retry_delay if has_stand_in else 3 * self._retry_delay)
            logger.warning("%s: %s; trying %s", self.name, error, attempts[number + 1])
        raise ProviderError(f"{self.name}: {error}")

    def _stream_model(
        self, model: str, system_prompt: str, user_prompt: str, first_wait: float
    ) -> Iterator[str]:
        """One attempt with one model.

        Raises:
            _ModelBusyError: Nothing was written yet and a retry may help.
            httpx.TimeoutException: Nothing was written within ``first_wait``.
            ProviderError: The request failed for good, or stopped part-way.
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "stream": True,
        }
        if self._reasoning_effort:
            payload["reasoning_effort"] = self._reasoning_effort
        headers = {"Authorization": f"Bearer {self._api_key}"}
        url = f"{self._base_url}/chat/completions"
        started = False
        finish = ""
        try:
            with (
                httpx.Client(timeout=first_wait, transport=self._transport) as client,
                client.stream("POST", url, json=payload, headers=headers) as response,
            ):
                if response.status_code >= 400:
                    body = response.read().decode("utf-8", "replace")
                    detail = " ".join(body.split())[:400]  # one log line
                    message = f"{model} returned {response.status_code}: {detail}"
                    # Providers retire models: 404, or 400 "decommissioned".
                    retired = response.status_code == 404 or "decommissioned" in detail
                    if retired or response.status_code in _BUSY_STATUS:
                        raise _ModelBusyError(message)
                    raise ProviderError(f"{self.name}: {message}")
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        break
                    try:
                        choices = json.loads(data).get("choices") or []
                    except (json.JSONDecodeError, AttributeError):
                        continue
                    if not choices:
                        continue
                    finish = choices[0].get("finish_reason") or finish
                    delta = (choices[0].get("delta") or {}).get("content")
                    if delta:
                        started = True
                        yield delta
        except httpx.TimeoutException as exc:
            if started:
                raise ProviderError(f"{self.name}: {model} stalled part-way") from exc
            raise
        except httpx.HTTPError as exc:
            if started:
                raise ProviderError(f"{self.name}: {model} broke off: {exc}") from exc
            raise _ModelBusyError(f"{model} transport error: {exc}") from exc
        if not started:
            # Not the same as "the documents do not say": never show it as such.
            raise _ModelBusyError(f"{model} returned no text (finish reason: {finish or 'none'})")
        if finish == "length":
            logger.warning("%s: answer cut off at %d tokens", model, self._max_tokens)
            yield TRUNCATION_NOTICE


class StubProvider:
    """Offline, deterministic provider used by tests, CI and evaluation.

    It performs no reasoning. It quotes the opening of each retrieved passage
    with its citation marker, which is enough to exercise prompt assembly,
    streaming, guardrails and the groundedness metric with zero network and zero
    cost.

    **Refusal is approximated, not reproduced.** A real model refuses an
    out-of-scope question because it understands that "Kenya" is a different
    country from the one the passages describe. The stub cannot do that, so it
    uses a deliberately simple lexical rule: refuse when fewer than
    ``coverage_threshold`` of the question's content words appear anywhere in the
    retrieved passages. This is a weak proxy and the evaluation report labels it
    as one — measured on the golden set it catches the obviously off-topic
    questions and misses the near-misses. Refusal numbers for the deployed
    configuration must be measured with a real provider
    (``python -m eval.run_eval --generate``).
    """

    name = "stub"

    def __init__(
        self,
        model: str = "stub-extractive",
        max_sentences: int = 2,
        coverage_threshold: float = 0.5,
    ) -> None:
        """Configure the stub.

        Args:
            model: Reported model id.
            max_sentences: Sentences quoted per retrieved passage.
            coverage_threshold: Fraction of the question's content words that
                must appear in the retrieved passages for the stub to attempt an
                answer. A round 0.5 ("half the question's substance is present")
                rather than a value tuned against the golden set.
        """
        self.model = model
        self._max_sentences = max_sentences
        self._coverage_threshold = coverage_threshold

    @staticmethod
    def _parse_blocks(user_prompt: str) -> list[tuple[str, str]]:
        """Extract ``(marker, text)`` pairs from an assembled prompt."""
        from src.constants import CONTEXT_BLOCK_PREFIX

        blocks: list[tuple[str, str]] = []
        marker = ""
        lines: list[str] = []
        for line in user_prompt.splitlines():
            if line.startswith(CONTEXT_BLOCK_PREFIX):
                if marker:
                    blocks.append((marker, "\n".join(lines).strip()))
                # Header format: "### SOURCE S1 | <title> — <section> | p.N"
                marker = line[len(CONTEXT_BLOCK_PREFIX) :].split("|")[0].strip()
                lines = []
            elif marker:
                # The rule of "=" closes the context section. Without this the
                # instructions and the question itself get appended to the last
                # block, which silently makes any question look fully covered by
                # its own context.
                if _CONTEXT_TERMINATOR.match(line):
                    break
                lines.append(line)
        if marker:
            blocks.append((marker, "\n".join(lines).strip()))
        return blocks

    @staticmethod
    def _parse_question(user_prompt: str) -> str:
        """Extract the question from an assembled prompt."""
        for line in user_prompt.splitlines():
            if line.startswith("QUESTION:"):
                return line[len("QUESTION:") :].strip()
        return ""

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Yield a deterministic extractive answer.

        Args:
            system_prompt: Ignored.
            user_prompt: Assembled prompt containing the numbered context blocks.

        Yields:
            Answer text in a few chunks, to exercise the streaming path.
        """
        from src.constants import INSUFFICIENT_CONTEXT_MARKER
        from src.textutils import content_words

        blocks = self._parse_blocks(user_prompt)
        if not blocks:
            yield INSUFFICIENT_CONTEXT_MARKER
            return

        question_words = content_words(self._parse_question(user_prompt))
        if question_words:
            context_words: set[str] = set()
            for _, body in blocks:
                context_words |= content_words(body)
            coverage = len(question_words & context_words) / len(question_words)
            if coverage < self._coverage_threshold:
                yield INSUFFICIENT_CONTEXT_MARKER
                return

        yield "Based on the retrieved provisions:\n\n"
        for marker, body in blocks[:3]:
            sentences = [s.strip() for s in body.replace("\n", " ").split(". ") if s.strip()]
            excerpt = ". ".join(sentences[: self._max_sentences]).strip()
            if excerpt and not excerpt.endswith("."):
                excerpt += "."
            yield f"- {excerpt} [{marker}]\n"


class UnavailableProvider:
    """Stands in when no provider could be configured; every call fails cleanly.

    The API keeps serving search and sources without a language model, and each
    answer explains why there is no written answer.
    """

    name = "unavailable"

    def __init__(self, error: ProviderError) -> None:
        """Remember why the configured provider could not be built."""
        self.error = error
        self.model = ""

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Raise the configuration error."""
        raise self.error
        yield ""  # pragma: no cover - makes this a generator


def build_provider(
    provider: str,
    api_key: str,
    model: str,
    base_url: str = "",
    temperature: float = 0.0,
    max_tokens: int = 4000,
    timeout: float = 60,
    reasoning_effort: str = "",
) -> LLMProvider:
    """Construct the configured provider.

    Args:
        provider: ``groq`` | ``gemini`` | ``openai`` | ``stub``.
        api_key: Provider API key. Unused for ``stub``.
        model: Model id, or several separated by commas (stand-ins).
        base_url: Required for ``openai``, ignored otherwise.
        temperature: Sampling temperature.
        max_tokens: Output token cap.
        timeout: Per-request timeout in seconds.
        reasoning_effort: For models that reason before answering.

    Returns:
        A provider implementing :class:`LLMProvider`.

    Raises:
        ProviderError: If the provider is unknown or misconfigured.
    """
    provider = provider.lower().strip()
    if provider == "stub":
        return StubProvider(model=model or "stub-extractive")

    if not api_key:
        raise ProviderError(
            f"LLM_PROVIDER={provider} but LLM_API_KEY is empty",
            user_message=(
                "No language-model API key is configured, so a written answer cannot be "
                "generated. The sources below were still found for your question."
            ),
        )

    if provider == "openai" and not base_url:
        raise ProviderError("LLM_PROVIDER=openai requires LLM_BASE_URL")
    endpoints = {"groq": GROQ_BASE_URL, "gemini": GEMINI_BASE_URL, "openai": base_url}
    if provider in endpoints:
        return OpenAICompatibleProvider(
            name=provider,
            base_url=endpoints[provider],
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            # Gemini models reason at length by default, which is slow and
            # uses up the response cap; quoting passages does not need it.
            reasoning_effort=reasoning_effort or ("low" if provider == "gemini" else ""),
        )
    raise ProviderError(f"unknown LLM_PROVIDER: {provider!r}")
