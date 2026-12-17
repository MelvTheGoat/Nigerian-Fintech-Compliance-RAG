"""Provider-agnostic streaming chat completion.

Generation is an HTTP call to a hosted model API. Which API is a deployment
decision, not an architectural one, so every provider implements the same
two-method interface and is selected by ``LLM_PROVIDER``.

Providers:
    ``groq``   OpenAI-compatible and fast.
    ``gemini`` Google AI Studio, native ``streamGenerateContent`` protocol.
    ``openai`` Any OpenAI-compatible base URL (OpenAI, Together, OpenRouter,
               a self-hosted vLLM or Ollama). Set ``LLM_BASE_URL``.
    ``stub``   No network. Deterministic extractive output, used by tests, CI
               and the evaluation harness so they never need a key.
"""

from __future__ import annotations

import json
import logging
import re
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


class _OpenAICompatibleProvider:
    """Shared implementation for any OpenAI ``/chat/completions`` endpoint."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
    ) -> None:
        """Configure the provider.

        Args:
            name: Display name.
            base_url: API root, without a trailing slash.
            api_key: Bearer token.
            model: Model id.
            temperature: Sampling temperature; 0 for reproducible answers.
            max_tokens: Response cap - also a cost control.
            timeout: Per-request timeout in seconds.
        """
        self.name = name
        self.model = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Stream a completion as server-sent events.

        Args:
            system_prompt: System instruction.
            user_prompt: User content including retrieved context.

        Yields:
            Text deltas in order.

        Raises:
            ProviderError: On any transport or API error.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "stream": True,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self._base_url}/chat/completions"
        try:
            with (
                httpx.Client(timeout=self._timeout) as client,
                client.stream("POST", url, json=payload, headers=headers) as response,
            ):
                if response.status_code >= 400:
                    detail = response.read().decode("utf-8", "replace")[:400]
                    raise ProviderError(f"{self.name} returned {response.status_code}: {detail}")
                for line in response.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {}).get("content")
                    if delta:
                        yield delta
        except ProviderError:
            raise
        except httpx.HTTPError as exc:
            raise ProviderError(f"{self.name} transport error: {exc}") from exc


class GeminiProvider:
    """Google AI Studio (Gemini) streaming provider.

    Gemini does not speak the OpenAI protocol, so it gets its own small
    implementation rather than a compatibility shim.
    """

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
    ) -> None:
        """Configure the provider.

        Args:
            api_key: Google AI Studio API key.
            model: Model id, e.g. ``gemini-2.0-flash``.
            temperature: Sampling temperature.
            max_tokens: Output token cap.
            timeout: Per-request timeout in seconds.
        """
        self.model = model
        self._api_key = api_key
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Stream a Gemini completion.

        Args:
            system_prompt: System instruction.
            user_prompt: User content including retrieved context.

        Yields:
            Text deltas in order.

        Raises:
            ProviderError: On any transport or API error.
        """
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:streamGenerateContent"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self._temperature,
                "maxOutputTokens": self._max_tokens,
            },
        }
        params = {"alt": "sse", "key": self._api_key}
        try:
            with (
                httpx.Client(timeout=self._timeout) as client,
                client.stream("POST", url, json=payload, params=params) as response,
            ):
                if response.status_code >= 400:
                    detail = response.read().decode("utf-8", "replace")[:400]
                    raise ProviderError(f"gemini returned {response.status_code}: {detail}")
                for line in response.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if not data:
                        continue
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    for candidate in chunk.get("candidates", []):
                        for part in candidate.get("content", {}).get("parts", []):
                            text = part.get("text")
                            if text:
                                yield text
        except ProviderError:
            raise
        except httpx.HTTPError as exc:
            raise ProviderError(f"gemini transport error: {exc}") from exc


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
    (``python eval/run_eval.py --provider groq``).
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
    max_tokens: int = 700,
    timeout: int = 60,
) -> LLMProvider:
    """Construct the configured provider.

    Args:
        provider: ``groq`` | ``gemini`` | ``openai`` | ``stub``.
        api_key: Provider API key. Unused for ``stub``.
        model: Model id.
        base_url: Required for ``openai``, ignored otherwise.
        temperature: Sampling temperature.
        max_tokens: Output token cap.
        timeout: Per-request timeout in seconds.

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

    if provider == "groq":
        return _OpenAICompatibleProvider(
            name="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    if provider == "gemini":
        return GeminiProvider(
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    if provider == "openai":
        if not base_url:
            raise ProviderError("LLM_PROVIDER=openai requires LLM_BASE_URL")
        return _OpenAICompatibleProvider(
            name="openai",
            base_url=base_url,
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    raise ProviderError(f"unknown LLM_PROVIDER: {provider!r}")
