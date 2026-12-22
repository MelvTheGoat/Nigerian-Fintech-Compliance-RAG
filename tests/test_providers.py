"""The language-model client: overload, stand-ins, cut-offs, key handling."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from src.generation.providers import (
    TRUNCATION_NOTICE,
    OpenAICompatibleProvider,
    ProviderError,
    build_provider,
)

Handler = Callable[[httpx.Request], httpx.Response]


def reply(text: str, finish: str = "stop") -> httpx.Response:
    chunks = [{"choices": [{"delta": {"content": part}}]} for part in text.split("|") if part]
    chunks.append({"choices": [{"delta": {}, "finish_reason": finish}]})
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, text=body)


def provider(handler: Handler, model: str = "main,spare") -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        name="test",
        base_url="https://llm.test/v1",
        api_key="secret-key",
        model=model,
        temperature=0,
        max_tokens=100,
        timeout=5,
        reasoning_effort="low",
        retry_delay=0,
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


def test_single_model_is_retried_once_then_reported() -> None:
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429, text="slow down")

    with pytest.raises(ProviderError, match="429"):
        list(provider(handler, "main").stream("s", "u"))
    assert len(calls) == 2


def test_the_first_model_is_asked_again_when_all_are_busy() -> None:
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(json.loads(request.content)["model"])
        if len(asked) == 1:
            return httpx.Response(503, text="high demand, try again later")
        return httpx.Response(429, text="quota") if len(asked) == 2 else reply("Answer [S1].")

    assert "".join(provider(handler).stream("s", "u")) == "Answer [S1]."
    assert asked == ["main", "spare", "main"]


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
