"""The language-model client: overload, stand-ins, cut-offs, key handling."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from src.generation.providers import (
    TRUNCATION_NOTICE,
    OpenAICompatibleProvider,
    ProviderError,
    _rest_after,
    build_backup,
    build_provider,
)
from src.textutils import RESTART, collect

Handler = Callable[[httpx.Request], httpx.Response]


def reply(text: str, finish: str = "stop") -> httpx.Response:
    chunks = [{"choices": [{"delta": {"content": part}}]} for part in text.split("|") if part]
    chunks.append({"choices": [{"delta": {}, "finish_reason": finish}]})
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, text=body)


def provider(
    handler: Handler, model: str = "main,spare", backup_after: float = 5, effort: str = "low"
) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        name="test",
        base_url="https://llm.test/v1",
        api_key="secret-key",
        model=model,
        temperature=0,
        max_tokens=100,
        timeout=5,
        reasoning_effort=effort,
        retry_delay=0,
        backup_after=backup_after,
        transport=httpx.MockTransport(handler),
    )


def test_streams_text_and_keeps_the_key_out_of_the_url() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return reply("Within |24 hours [S1].")

    assert list(provider(handler).stream("s", "u")) == ["Within ", "24 hours [S1]."]
    assert "secret-key" not in str(seen[0].url)
    assert seen[0].headers["authorization"] == "Bearer secret-key"
    assert json.loads(seen[0].content)["reasoning_effort"] == "low"


@pytest.mark.parametrize("failure", ["busy", "timeout", "empty", "retired"])
def test_stand_in_model_answers_when_the_first_cannot(failure: str) -> None:
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        asked.append(model)
        if model == "spare":
            return reply("Answer [S1].")
        if failure == "timeout":
            raise httpx.ReadTimeout("silent", request=request)
        if failure == "retired":
            return httpx.Response(404, text="no longer available")
        return httpx.Response(503, text="high demand") if failure == "busy" else reply("", "length")

    assert "".join(provider(handler).stream("s", "u")) == "Answer [S1]."
    assert asked == ["main", "spare"]


def test_a_busy_model_is_asked_a_few_times_then_reported() -> None:
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(503, text="high demand")

    with pytest.raises(ProviderError, match="503"):
        list(provider(handler, "main").stream("s", "u"))
    assert len(calls) == 4


@pytest.mark.parametrize(
    ("reply_text", "shown"),
    [("requests per day limit exceeded", "daily limit"), ("retry in 40s", "ask again in a minute")],
)
def test_a_used_up_quota_is_reported_at_once_and_explained(reply_text: str, shown: str) -> None:
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429, text=reply_text)

    with pytest.raises(ProviderError) as error:
        list(provider(handler).stream("s", "u"))
    assert shown in error.value.user_message
    assert len(calls) == 2  # each model once


def test_the_busy_model_is_asked_again_rather_than_the_used_up_one() -> None:
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(json.loads(request.content)["model"])
        if asked[-1] == "main":
            return httpx.Response(429, text="requests per day limit exceeded")
        return httpx.Response(503, text="high demand") if len(asked) == 2 else reply("Yes [S1].")

    client = provider(handler)
    assert "".join(client.stream("s", "u")) == "Yes [S1]."
    assert asked == ["main", "spare", "spare"]
    assert "".join(client.hurried(5).stream("s", "u")) == "Yes [S1]."  # what is known is shared
    assert asked[3:] == ["spare"]


def test_the_first_model_is_asked_again_when_all_are_busy() -> None:
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(json.loads(request.content)["model"])
        if len(asked) == 1:
            return httpx.Response(503, text="high demand, try again later")
        return httpx.Response(429, text="quota") if len(asked) == 2 else reply("Answer [S1].")

    assert "".join(provider(handler).stream("s", "u")) == "Answer [S1]."
    assert asked == ["main", "spare", "main"]


def test_a_silent_model_does_not_hold_up_the_answer() -> None:
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        asked.append(model)
        if model == "main":
            time.sleep(1.0)
            return reply("Slow answer.")
        return reply("Quick |answer [S1].")

    started = time.perf_counter()
    text = "".join(provider(handler, backup_after=0.05).stream("s", "u"))
    assert text == "Quick answer [S1]."  # never a mix of the two
    assert time.perf_counter() - started < 0.8
    assert asked == ["main", "spare"]


def test_a_backup_that_fails_leaves_the_slow_model_to_finish() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["model"] == "main":
            time.sleep(0.3)
            return reply("Slow answer [S1].")
        return httpx.Response(400, text="unknown model")

    assert "".join(provider(handler, backup_after=0.05).stream("s", "u")) == "Slow answer [S1]."


def test_a_hanging_request_is_sent_again_when_there_is_no_other_model() -> None:
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            time.sleep(1.0)
            return reply("Too late.")
        return reply("Answer [S1].")

    started = time.perf_counter()
    assert "".join(provider(handler, "main", backup_after=0.05).stream("s", "u")) == "Answer [S1]."
    assert time.perf_counter() - started < 0.8
    assert len(calls) == 2


def test_a_quick_model_is_the_only_one_asked() -> None:
    asked: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        asked.append(1)
        return reply("Answer [S1].")

    assert "".join(provider(handler, backup_after=0.5).stream("s", "u")) == "Answer [S1]."
    assert len(asked) == 1


def test_a_model_that_must_reason_is_asked_for_as_little_as_it_accepts() -> None:
    efforts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        efforts.append(json.loads(request.content)["reasoning_effort"])
        if efforts[-1] == "minimal":
            return httpx.Response(400, text="Thinking level MINIMAL is not supported")
        return reply("Answer [S1].")

    client = provider(handler, "main", effort="minimal")
    assert "".join(client.stream("s", "u")) == "Answer [S1]."
    assert "".join(client.stream("s", "u")) == "Answer [S1]."
    assert efforts == ["minimal", "low", "low"]  # remembered


def test_an_empty_reply_is_an_error_not_a_refusal() -> None:
    with pytest.raises(ProviderError, match="no text"):
        list(provider(lambda _r: reply("", "length")).stream("s", "u"))


def test_a_rejected_request_is_not_retried() -> None:
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401, text="bad key")

    with pytest.raises(ProviderError, match="401"):
        list(provider(handler).stream("s", "u"))
    assert len(calls) == 1


def test_nobody_is_waited_for_past_the_time_limit() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        time.sleep(1.0)
        return reply("Too late.")

    client = provider(handler, backup_after=0.05).hurried(0.2)
    started = time.perf_counter()
    with pytest.raises(ProviderError, match="in time"):
        list(client.stream("s", "u"))
    assert time.perf_counter() - started < 0.8


def test_a_second_look_is_taken_by_another_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return reply(json.loads(request.content)["model"])

    assert "".join(provider(handler).stream("s", "u")) == "main"
    assert "".join(provider(handler).stream("s", "u", second_look=True)) == "spare"


def test_a_model_over_its_quota_is_left_alone_for_a_while() -> None:
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(json.loads(request.content)["model"])
        if asked[-1] == "main":
            return httpx.Response(429, text="requests per day limit exceeded. Retry in 5s.")
        return reply("Answer [S1].")

    client = provider(handler)
    for _ in range(3):
        assert "".join(client.stream("s", "u")) == "Answer [S1]."
    assert asked == ["main", "spare", "spare", "spare"]
    main, spare = client.availability()
    assert main["model"] == "main" and main["resting_seconds"] > 60
    assert spare == {"provider": "test", "model": "spare", "resting_seconds": 0}


@pytest.mark.parametrize(
    ("detail", "seconds"),
    [
        ("limit: 15, requests per minute. Please retry in 15.04s.", 15.04),
        ("limit: 500, requests per day. Please retry in 42.1s.", 900),
        ("too many requests", 30),
        ("on tokens per minute (TPM): Limit 8000. Please try again in 7.66s.", 7.66),
        ("on requests per hour. Please try again in 1m2.5s.", 62.5),
        ("on tokens per minute (TPM): Limit 8000. Please try again in 870ms.", 0.87),
    ],
)
def test_the_rest_a_model_gets_depends_on_the_quota(detail: str, seconds: float) -> None:
    assert _rest_after(detail) == seconds


def test_an_answer_that_breaks_off_is_written_again() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["model"] == "main":
            half = {"choices": [{"delta": {"content": "A data controller or data"}}]}
            error = {"error": {"code": 503, "message": "high demand"}}
            body = f"data: {json.dumps(half)}\n\ndata: {json.dumps(error)}\n\n"
            return httpx.Response(200, text=body)
        return reply("Within |72 hours [S1].")

    parts = list(provider(handler).stream("s", "u"))
    assert parts == ["A data controller or data", RESTART, "Within ", "72 hours [S1]."]
    assert parts[1] is RESTART
    assert collect(iter(parts)) == "Within 72 hours [S1]."


def test_half_an_answer_is_never_passed_off_as_the_whole() -> None:
    half = f"data: {json.dumps({'choices': [{'delta': {'content': 'Banks must'}}]})}\n\n"
    with pytest.raises(ProviderError, match="broke off"):
        list(provider(lambda _r: httpx.Response(200, text=half)).stream("s", "u"))


def test_a_cut_off_answer_says_so() -> None:
    text = "".join(provider(lambda _r: reply("Banks must", "length")).stream("s", "u"))
    assert text == "Banks must" + TRUNCATION_NOTICE


def test_every_hosted_provider_can_be_built() -> None:
    for name in ("groq", "gemini"):
        assert build_provider(name, "key", "a, b").model == "a"
    with pytest.raises(ProviderError, match="LLM_BASE_URL"):
        build_provider("openai", "key", "m")
    with pytest.raises(ProviderError, match="LLM_API_KEY"):
        build_provider("gemini", "", "m")


# ---------------------------------------------------------- a second company
def two_companies(handler: Handler, main: str = "g1,g2,g3") -> OpenAICompatibleProvider:
    """Gemini, with Groq as backup, both answered by ``handler``."""
    backup = build_backup("groq", "groq-key", "q-large,q-small")
    assert isinstance(backup, OpenAICompatibleProvider)
    client = build_provider("gemini", "gemini-key", main)
    assert isinstance(client, OpenAICompatibleProvider)
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    client._retry_delay = 0
    return client.with_backup(backup)


def asked_for(request: httpx.Request) -> tuple[str, str, str]:
    key = request.headers["authorization"].removeprefix("Bearer ")
    return request.url.host, key, json.loads(request.content)["model"]


def test_the_other_company_answers_when_the_first_is_used_up() -> None:
    asked: list[tuple[str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(asked_for(request))
        if "googleapis" in request.url.host:
            return httpx.Response(429, text="requests per day limit exceeded")
        return reply("Answer [S1].")

    client = two_companies(handler)
    assert "".join(client.stream("s", "u")) == "Answer [S1]."
    google, groq = "generativelanguage.googleapis.com", "api.groq.com"
    assert asked == [
        (google, "gemini-key", "g1"),
        (google, "gemini-key", "g2"),
        (groq, "groq-key", "q-large"),
    ]
    # The third Gemini model is still tried before the question is given up.
    assert [m["model"] for m in client.availability()] == ["g1", "g2", "q-large", "q-small", "g3"]


def test_a_rejected_key_leaves_the_question_to_the_other_company() -> None:
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(asked_for(request)[2])
        if "googleapis" in request.url.host:
            return httpx.Response(401, text="API key not valid")
        return reply("Answer [S1].")

    assert "".join(two_companies(handler).stream("s", "u")) == "Answer [S1]."
    assert asked == ["g1", "q-large"]


def test_both_companies_refusing_is_reported() -> None:
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(asked_for(request)[2])
        return httpx.Response(401, text="API key not valid")

    with pytest.raises(ProviderError, match="401"):
        list(two_companies(handler).stream("s", "u"))
    assert asked == ["g1", "q-large", "q-small"]


def test_only_the_backup_gets_a_shortened_request() -> None:
    sent: dict[str, dict[str, Any]] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent[body["model"]] = body
        return httpx.Response(503) if body["model"] != "q-large" else reply("Answer [S1].")

    long = "x" * 60_000
    client = two_companies(handler)
    assert "".join(client.stream("s", long, shorten=lambda n: "y" * n)) == "Answer [S1]."
    assert sent["g1"]["messages"][1]["content"] == long
    assert sent["g1"]["reasoning_effort"] == "minimal"
    groq = sent["q-large"]
    prompt = sum(len(m["content"]) for m in groq["messages"])
    assert set(groq["messages"][1]["content"]) == {"y"}
    assert prompt / 3.6 + groq["max_tokens"] < 8000  # Groq's free allowance per minute
    assert groq["reasoning_effort"] == "low"


def test_side_jobs_leave_the_backup_models_that_write_alone() -> None:
    client = two_companies(lambda _request: reply("x"))
    order = [m["model"] for m in client.hurried(5).availability()]
    assert order == ["g1", "g2", "q-small", "g3"]
    assert [m["model"] for m in client.availability()] == ["g1", "g2", "q-large", "q-small", "g3"]


def test_a_request_too_large_for_one_model_does_not_put_it_out_of_use() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if asked_for(request)[2] == "q-small":
            return reply("Answer [S1].")
        if "googleapis" in request.url.host:
            return httpx.Response(429, text="requests per day limit exceeded")
        return httpx.Response(429, text="Request too large on input tokens per minute: Limit 7000")

    client = two_companies(handler, "g1")
    assert "".join(client.stream("s", "u")) == "Answer [S1]."
    resting = {m["model"]: m["resting_seconds"] for m in client.availability()}
    assert resting["g1"] > 60
    assert resting["q-large"] == 0


def test_typographic_marks_are_made_plain() -> None:
    client = provider(
        lambda _request: reply("2\u202f% \u3010S1|\u3011[\u200bS2\u3011 e\u2011money")
    )
    assert "".join(client.stream("s", "u")) == "2 % [S1][S2] e-money"


def test_the_second_opinion_comes_from_another_model_of_the_backup_too() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "googleapis" in request.url.host:
            return httpx.Response(429, text="requests per day limit exceeded")
        return reply(asked_for(request)[2])

    client = two_companies(handler)
    assert "".join(client.stream("s", "u")) == "q-large"
    assert "".join(client.stream("s", "u", second_look=True)) == "q-small"
