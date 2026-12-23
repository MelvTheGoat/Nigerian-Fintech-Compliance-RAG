"""Provider-agnostic streaming chat completion.

Generation is an HTTP call to a hosted model API. Which API is a deployment
decision, not an architectural one, so every provider implements the same
interface and is selected by ``LLM_PROVIDER``. A second company's models can
stand in for the first's (``LLM_BACKUP_API_KEY``).

Providers:
    ``groq``   OpenAI-compatible and fast.
    ``gemini`` Google AI Studio, through its OpenAI-compatible endpoint.
    ``openai`` Any OpenAI-compatible base URL (OpenAI, Together, OpenRouter,
               a self-hosted vLLM or Ollama). Set ``LLM_BASE_URL``.
    ``stub``   No network. Deterministic extractive output, used by tests, CI
               and the evaluation harness so they never need a key.
"""

from __future__ import annotations

import copy
import json
import logging
import queue
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from src.textutils import RESTART, plain_marks

logger = logging.getLogger(__name__)

#: A rule of "=" characters closes the source-passage section of the prompt.
_CONTEXT_TERMINATOR = re.compile(r"^={5,}\s*$")

_USER_FACING_ERROR = (
    "The answer service is unavailable right now (the language-model API did not "
    "respond). The sources below were still found for your question."
)


_BUSY_ERROR = (
    "Too many questions are being answered at the moment. Please ask again in a "
    "minute. The sources below were still found for your question."
)
_USED_UP_ERROR = (
    "The daily limit for written answers has been reached, so there is no written "
    "answer until it resets. The sources below were still found for your question."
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


#: Writes the user prompt again in at most so many characters, for a model whose
#: allowance the whole one exceeds.
Shorten = Callable[[int], str]


class LLMProvider(Protocol):
    """Streaming chat completion interface."""

    #: Identifier shown in the UI.
    name: str
    #: Model id in use.
    model: str

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        second_look: bool = False,
        shorten: Shorten | None = None,
    ) -> Iterator[str]:
        """Yield answer text incrementally, or :data:`RESTART` to begin again.

        ``second_look`` asks for an opinion independent of the first answer to
        the same prompt, from another model where there is one. ``shorten``
        is used for models that cannot be sent the whole ``user_prompt``.
        """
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
#: The lowest setting every reasoning model accepts, for those that refuse a
#: lower one such as ``minimal``.
_LEAST_EFFORT = "low"
#: The least each company's default models accept, tried first.
_DEFAULT_EFFORTS = {"gemini": "minimal", "groq": "low"}
#: Models that need a setting of their own, by the start of their id. This one can
#: skip reasoning, which would use up most of what it may write in a minute.
_MODEL_EFFORTS = {"qwen/": "none"}
_EFFORT_REFUSED = re.compile(r"thinking.level|reasoning.effort", re.IGNORECASE)
#: How long to leave a model alone after it reports a used-up quota, unless the
#: reply says how long, or that the quota is a daily one.
_REST_SECONDS = 30.0
_DAILY_REST_SECONDS = 900.0
_DAILY_QUOTA = re.compile(r"per ?day", re.IGNORECASE)
_RETRY_IN = re.compile(
    r"(?:retry|again) in (?:(\d+)h ?)?(?:(\d+)m ?(?!s))?(?:([\d.]+) ?(ms|s))", re.IGNORECASE
)
#: Further tries once every model was asked, and the longest wait for one.
_REPEATS = 3
_LONGEST_WAIT_SECONDS = 20.0
#: How long a model may stay silent before a stand-in is asked as well, for
#: providers that are not given a shorter time.
_BACKUP_AFTER_SECONDS = 20.0
#: An answer that stops for this long part-way is not coming back.
_STALLED_SECONDS = 30.0
#: Hosted models that normally start within a second are not waited for longer.
_QUICK_PROVIDERS = {"gemini": 1.0, "groq": 1.0}
#: Nor does a visitor wait longer than this for one of them to start.
_QUICK_LIMIT_SECONDS = 40.0
#: The longest prompt a backup company is sent, in tokens. Groq's free plan allows
#: each model 8,000 a minute, of which one takes only 7,000 of prompt and 1,000 of
#: answer, and refuses a request that exceeds them on its own.
_PROMPT_TOKENS = {"groq": 6200}
#: Characters per token. Measured at 3.9 to 4.2 for these prompts; lower here so
#: that a prompt full of figures and references is not underestimated.
_CHARS_PER_TOKEN = 3.6
#: The longest answer a backup writes. The longest seen took about 520.
_BACKUP_ANSWER_TOKENS = 1000
#: A request that no amount of waiting makes acceptable.
_TOO_LARGE = re.compile(r"request too large", re.IGNORECASE)
#: Reused connections skip a handshake, which is slow on a small server.
_KEEP_CONNECTION_SECONDS = 100.0


class _ModelBusyError(Exception):
    """The model did not start answering; another attempt may succeed."""


class _InterruptedError(Exception):
    """The model stopped part-way through its answer."""


class _EffortRefusedError(Exception):
    """The model cannot reason as little as it was asked to."""


@dataclass(frozen=True)
class _Model:
    """One model, and where and how to ask it."""

    id: str
    company: str
    base_url: str
    api_key: str = field(repr=False)
    max_tokens: int
    #: Tokens a prompt may come to; 0 for no limit.
    prompt_tokens: int = 0

    def __str__(self) -> str:
        return self.id

    def room(self, system_prompt: str) -> int | None:
        """Characters left for the user prompt, ``None`` for any number."""
        if not self.prompt_tokens:
            return None
        return max(0, int(self.prompt_tokens * _CHARS_PER_TOKEN) - len(system_prompt))


class _Race:
    """The attempts at one answer. The first to produce text is the one shown."""

    def __init__(self) -> None:
        self.events: queue.SimpleQueue[tuple[int, str, Any]] = queue.SimpleQueue()
        self.dropped: list[threading.Event] = []
        self.running: set[int] = set()

    def drop(self, keep: int | None = None) -> None:
        """Tell every attempt except ``keep`` to stop."""
        for number, dropped in enumerate(self.dropped):
            if number != keep:
                dropped.set()


def _rest_after(detail: str) -> float:
    """Seconds to leave a model alone, given its reply that a quota is used up."""
    if _DAILY_QUOTA.search(detail):
        return _DAILY_REST_SECONDS
    stated = _RETRY_IN.search(detail)
    if stated is None:
        return _REST_SECONDS
    hours, minutes, seconds = (float(part or 0) for part in stated.groups()[:3])
    if stated.group(4).lower() == "ms":
        seconds /= 1000
    return min(hours * 3600 + minutes * 60 + seconds, _DAILY_REST_SECONDS)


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
        backup_after: float = _BACKUP_AFTER_SECONDS,
        prompt_tokens: int = 0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Configure the provider.

        Args:
            name: Display name.
            base_url: API root, without a trailing slash.
            api_key: Bearer token.
            model: Model id, or several separated by commas. The first is
                used; the others stand in, in order, when it is overloaded
                or slow to start.
            temperature: Sampling temperature; 0 for reproducible answers.
            max_tokens: Response cap - also a cost control. For models that
                reason before answering, the reasoning counts towards it.
            timeout: Per-request timeout in seconds.
            reasoning_effort: Sent when set, e.g. ``low``.
            retry_delay: Pause before asking a busy model again, in seconds.
            backup_after: Seconds without a word before the next model is
                asked too. Whichever starts first writes the answer.
            prompt_tokens: Tokens one prompt may come to; 0 for no limit.
            transport: HTTP transport override, for tests.
        """
        self.name = name
        self.models = [
            _Model(m.strip(), name, base_url.rstrip("/"), api_key, max_tokens, prompt_tokens)
            for m in ([part for part in model.split(",") if part.strip()] or [""])
        ]
        self.model = self.models[0].id
        self._temperature = temperature
        self._efforts = {
            m: next((e for start, e in _MODEL_EFFORTS.items() if m.id.startswith(start)), "")
            or reasoning_effort
            for m in self.models
        }
        self._resting: dict[_Model, float] = {}
        self._retry_delay = retry_delay
        self._backup_after = backup_after
        self._quick = backup_after < _BACKUP_AFTER_SECONDS
        self._give_up_after = _QUICK_LIMIT_SECONDS if self._quick else None
        self._client = httpx.Client(
            timeout=timeout,
            transport=transport,
            limits=httpx.Limits(keepalive_expiry=_KEEP_CONNECTION_SECONDS),
        )

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        second_look: bool = False,
        shorten: Shorten | None = None,
    ) -> Iterator[str]:
        """Stream a completion, writing it again if it breaks off part-way.

        Args:
            system_prompt: System instruction.
            user_prompt: User content including retrieved context.
            second_look: Ask the stand-ins before the first model.
            shorten: Writes ``user_prompt`` again in fewer characters.

        Yields:
            Text deltas in order, and :data:`RESTART` if the answer broke off.

        Raises:
            ProviderError: On any transport or API error.
        """
        # Whoever is first in line now most likely gave, or will give, the first
        # answer, so another opinion or attempt starts with somebody else.
        now = time.monotonic()
        first = next((m for m in self.models if self._resting.get(m, 0.0) <= now), self.models[0])
        others = [*(m for m in self.models if m != first), first]
        models = others if second_look else self.models
        try:
            yield from self._first_to_answer(models, system_prompt, user_prompt, shorten)
            return
        except _InterruptedError as exc:
            logger.warning("%s: %s; writing the answer again", self.name, exc)
        yield RESTART
        try:
            yield from self._first_to_answer(others, system_prompt, user_prompt, shorten)
        except _InterruptedError as exc:
            raise ProviderError(f"{self.name}: {exc}") from exc

    def availability(self) -> list[dict[str, Any]]:
        """Each model, and for how long its used-up quota keeps it out of use."""
        now = time.monotonic()
        return [
            {
                "provider": model.company,
                "model": model.id,
                "resting_seconds": round(max(0.0, self._resting.get(model, 0.0) - now)),
            }
            for model in self.models
        ]

    def with_backup(self, backup: OpenAICompatibleProvider) -> OpenAICompatibleProvider:
        """The same provider, with another company's models as further stand-ins.

        They come after the first stand-in: what slows down or uses up two
        models of a company usually affects its others as well.
        """
        other = copy.copy(self)
        other.models = [*self.models[:2], *backup.models, *self.models[2:]]
        other._efforts = {**self._efforts, **backup._efforts}
        return other

    def hurried(self, give_up_after: float) -> OpenAICompatibleProvider:
        """The same provider, for work not worth waiting for past a time limit.

        It shares the connections and what is known about each model. Of a
        backup company only the last model is asked, so that this work does not
        use up the small allowances of those that should write the answer.
        """
        other = copy.copy(self)
        spared = [m for m in self.models if m.company != self.name][:-1]
        other.models = [m for m in self.models if m not in spared]
        other._give_up_after = give_up_after
        return other

    def _first_to_answer(
        self,
        models: list[_Model],
        system_prompt: str,
        user_prompt: str,
        shorten: Shorten | None,
    ) -> Iterator[str]:
        """Stream a completion from whichever model starts answering first.

        Hosted models sometimes hold a request for ten seconds or more while
        another one, or the same one a moment later, answers at once. So a
        model that fails or stays silent is not waited for: the next is asked
        as well, and the rest are dropped once one of them starts.

        Yields:
            Text deltas in order, all from the same model.

        Raises:
            ProviderError: No model could answer.
            _InterruptedError: The answer broke off part-way.
        """

        def rest_left(model: _Model) -> float:
            return max(0.0, self._resting.get(model, 0.0) - time.monotonic())

        # Models known to be over their quota are left out.
        attempts = [m for m in models if not rest_left(m)] or [min(models, key=rest_left)]
        most = len(attempts) + _REPEATS
        refused: set[_Model] = set()
        race = _Race()

        def free_soonest() -> _Model:
            willing = [model for model in models if model not in refused]
            return min(willing, key=lambda model: (rest_left(model), attempts.count(model)))

        def begin() -> float | None:
            """Start the next attempt; return when to start the one after it."""
            number = len(race.dropped)
            race.dropped.append(threading.Event())
            race.running.add(number)
            threading.Thread(
                target=self._attempt,
                args=(race, number, attempts[number], system_prompt, user_prompt, shorten),
                name=f"{attempts[number].company}-{number}",
                daemon=True,
            ).start()
            if number + 1 == len(attempts):
                # Everyone was asked. A request can hang while the same one
                # sent again is answered at once, so where that is usual, try.
                again = free_soonest()
                if not self._quick or number + 1 >= most or rest_left(again):
                    return None
                attempts.append(again)
            # Later attempts are for bad spells only, so they wait for longer.
            return time.monotonic() + self._backup_after * (1 if number == 0 else 4)

        given_up = None if self._give_up_after is None else time.monotonic() + self._give_up_after
        next_start = begin()
        writer: int | None = None
        try:
            while True:
                if writer is not None:
                    wait: float | None = _STALLED_SECONDS
                else:
                    due = min((t for t in (next_start, given_up) if t is not None), default=None)
                    wait = None if due is None else max(0.0, due - time.monotonic())
                try:
                    number, kind, value = race.events.get(timeout=wait)
                except queue.Empty:
                    if writer is not None:
                        raise _InterruptedError(f"{attempts[writer]} stalled part-way") from None
                    if given_up is not None and time.monotonic() >= given_up:
                        raise ProviderError(
                            f"{self.name}: no model started in time", _BUSY_ERROR
                        ) from None
                    logger.info("%s: asking %s too", self.name, attempts[len(race.dropped)])
                    next_start = begin()
                    continue
                if writer is not None and number != writer:
                    continue
                if kind == "text":
                    if writer is None:
                        writer = number
                        race.drop(keep=writer)
                    yield value
                elif kind == "end":
                    return
                else:
                    race.running.discard(number)
                    error = f"{attempts[number].company}: {value}"
                    begun = len(race.dropped)
                    if writer is not None:
                        raise _InterruptedError(value)
                    if kind == "rejected":
                        # A refusal by the first model is about the request or
                        # the key, so its company has nothing to add; one by a
                        # stand-in may only be about that model.
                        refuser = attempts[number]
                        refused.update(
                            m
                            for m in models
                            if m == refuser or (number == 0 and m.company == refuser.company)
                        )
                        attempts[begun:] = [m for m in attempts[begun:] if m not in refused]
                    if begun < len(attempts) and attempts[begun] not in attempts[:begun]:
                        next_start = time.monotonic()
                    elif race.running:
                        if begun == len(attempts):
                            next_start = None
                    elif kind != "silent" and begun < most and not refused.issuperset(models):
                        # Everyone has failed. Spikes in demand usually pass in
                        # seconds, so ask again whoever is free the soonest.
                        again = free_soonest()
                        wait = max(3 * self._retry_delay, rest_left(again))
                        if wait > _LONGEST_WAIT_SECONDS:
                            used_up = wait > 2 * _REST_SECONDS
                            raise ProviderError(error, _USED_UP_ERROR if used_up else _BUSY_ERROR)
                        attempts[begun:] = [again]
                        next_start = time.monotonic() + wait
                    else:
                        raise ProviderError(error)
                    logger.warning("%s", error)
        finally:
            race.drop()

    def _attempt(
        self,
        race: _Race,
        number: int,
        model: _Model,
        system_prompt: str,
        user_prompt: str,
        shorten: Shorten | None,
    ) -> None:
        """Run one attempt on its own thread and report what happens."""
        report = race.events.put
        dropped = race.dropped[number]
        room = model.room(system_prompt)
        if shorten is not None and room is not None and len(user_prompt) > room:
            user_prompt = shorten(room)
        try:
            try:
                for text in self._stream_model(model, system_prompt, user_prompt, dropped):
                    report((number, "text", text))
            except _EffortRefusedError as exc:
                logger.info("%s; using %s", exc, _LEAST_EFFORT)
                self._efforts[model] = _LEAST_EFFORT
                for text in self._stream_model(model, system_prompt, user_prompt, dropped):
                    report((number, "text", text))
            report((number, "end", None))
        except _ModelBusyError as exc:
            report((number, "busy", exc))
        except httpx.TimeoutException:
            report((number, "silent", f"{model} timed out"))
        except Exception as exc:
            report((number, "rejected", exc))

    def _stream_model(
        self, model: _Model, system_prompt: str, user_prompt: str, dropped: threading.Event
    ) -> Iterator[str]:
        """One attempt with one model, abandoned when ``dropped`` is set.

        Raises:
            _ModelBusyError: Nothing was written yet and a retry may help.
            httpx.TimeoutException: The model went silent.
            ProviderError: The request failed for good, or stopped part-way.
        """
        payload: dict[str, Any] = {
            "model": model.id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self._temperature,
            "max_tokens": model.max_tokens,
            "stream": True,
        }
        effort = self._efforts[model]
        if effort:
            payload["reasoning_effort"] = effort
        headers = {"Authorization": f"Bearer {model.api_key}"}
        url = f"{model.base_url}/chat/completions"
        started = False
        finish = ""
        broken = ""
        try:
            with self._client.stream("POST", url, json=payload, headers=headers) as response:
                if response.status_code >= 400:
                    body = response.read().decode("utf-8", "replace")
                    # One log line, long enough to name the quota that ran out.
                    detail = " ".join(body.split())[:700]
                    message = f"{model} returned {response.status_code}: {detail}"
                    reducible = response.status_code == 400 and effort not in ("", _LEAST_EFFORT)
                    if reducible and _EFFORT_REFUSED.search(detail):
                        raise _EffortRefusedError(message)
                    if _TOO_LARGE.search(detail):
                        raise ProviderError(message)
                    if response.status_code == 429:
                        self._resting[model] = time.monotonic() + _rest_after(detail)
                    # Providers retire models: 404, or 400 "decommissioned".
                    retired = response.status_code == 404 or "decommissioned" in detail
                    if retired or response.status_code in _BUSY_STATUS:
                        raise _ModelBusyError(message)
                    raise ProviderError(message)
                for line in response.iter_lines():
                    if dropped.is_set():
                        return
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                        choices = event.get("choices") or []
                    except (json.JSONDecodeError, AttributeError):
                        continue
                    if event.get("error"):
                        broken = " ".join(str(event["error"]).split())[:300]
                    if not choices:
                        continue
                    finish = choices[0].get("finish_reason") or finish
                    delta = plain_marks((choices[0].get("delta") or {}).get("content") or "")
                    if delta:
                        started = True
                        yield delta
        except httpx.TimeoutException:
            raise
        except httpx.HTTPError as exc:
            if started:
                raise ProviderError(f"{model} broke off: {exc}") from exc
            raise _ModelBusyError(f"{model} transport error: {exc}") from exc
        if not started:
            # Not the same as "the documents do not say": never show it as such.
            reason = broken or f"finish reason: {finish or 'none'}"
            raise _ModelBusyError(f"{model} returned no text ({reason})")
        if not finish or broken:
            # The connection closed quietly part-way. Half a sentence must not
            # pass for the whole rule.
            raise ProviderError(f"{model} broke off: {broken or 'no finish reason'}")
        if finish == "length":
            logger.warning("%s: answer cut off at %d tokens", model, model.max_tokens)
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

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        second_look: bool = False,
        shorten: Shorten | None = None,
    ) -> Iterator[str]:
        """Yield a deterministic extractive answer.

        Args:
            system_prompt: Ignored.
            user_prompt: Assembled prompt containing the numbered context blocks.
            second_look: Ignored.
            shorten: Ignored.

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

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        second_look: bool = False,
        shorten: Shorten | None = None,
    ) -> Iterator[str]:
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
    backup_after: float | None = None,
    prompt_tokens: int = 0,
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
        backup_after: Seconds of silence before a stand-in is asked as well;
            ``None`` for the provider's usual time.
        prompt_tokens: Tokens one prompt may come to; 0 for no limit.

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
            # Gemini models reason before answering by default, which delays
            # the first word by seconds; quoting passages does not need it.
            reasoning_effort=reasoning_effort or _DEFAULT_EFFORTS.get(provider, ""),
            prompt_tokens=prompt_tokens,
            backup_after=_QUICK_PROVIDERS.get(provider, _BACKUP_AFTER_SECONDS)
            if backup_after is None
            else backup_after,
        )
    raise ProviderError(f"unknown LLM_PROVIDER: {provider!r}")


def build_backup(
    provider: str,
    api_key: str,
    model: str,
    base_url: str = "",
    temperature: float = 0.0,
    timeout: float = 60,
) -> LLMProvider:
    """Construct the provider that stands in, within the size its free plan takes.

    Raises:
        ProviderError: If the provider is unknown or misconfigured.
    """
    return build_provider(
        provider,
        api_key,
        model,
        base_url=base_url,
        temperature=temperature,
        max_tokens=_BACKUP_ANSWER_TOKENS,
        timeout=timeout,
        prompt_tokens=_PROMPT_TOKENS.get(provider.lower().strip(), 0),
    )
