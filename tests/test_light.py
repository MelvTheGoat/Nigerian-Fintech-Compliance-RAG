"""The small image: ranking by the language model, and its settings."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from src.api.main import Services
from src.config import Settings
from src.db.session import Database
from src.generation.providers import (
    OpenAICompatibleProvider,
    ProviderError,
    StubProvider,
    UnavailableProvider,
    build_provider,
)
from src.retrieval.embedder import HashingEmbedder, embedder_id_for
from src.retrieval.index import CorpusIndex
from src.retrieval.rerank import LanguageModelReranker

ROOT = Path(__file__).resolve().parent.parent


class Ranker:
    """A language model that always gives the same reply."""

    model = "ranker"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        second_look: bool = False,
        shorten: Callable[[int], str] | None = None,
    ) -> Iterator[str]:
        self.prompts.append(user_prompt)
        yield from (self.reply[:5], self.reply[5:])


def test_marks_become_scores_in_passage_order() -> None:
    ranker = Ranker('```json\n{"3": 10, "1": 7, "2": 7, "9": 10}\n```')
    scores = LanguageModelReranker(ranker).score("q", ["a", "b", "c", "d"])
    assert sorted(range(4), key=lambda i: -scores[i]) == [2, 0, 1, 3]  # ties keep its order
    assert scores[3] == pytest.approx(-6.0)  # left out: not useful
    assert "[3] c" in ranker.prompts[0]
    assert LanguageModelReranker(ranker).score("q", []) == []


@pytest.mark.parametrize("reply", ["I cannot do that.", "", '{"1": "high"}'])
def test_a_reply_that_is_not_a_ranking_is_an_error(reply: str) -> None:
    with pytest.raises(ValueError):
        LanguageModelReranker(Ranker(reply)).score("q", ["a"])


def test_search_uses_the_ranking_and_survives_losing_it(synced_db: Database) -> None:
    embedder = HashingEmbedder()
    index = CorpusIndex.load(synced_db, embedder.embedder_id)
    query = "personal data breach"
    plain = index.search(query, embedder)
    last = len(plain)
    ranked = index.search(
        query, embedder, reranker=LanguageModelReranker(Ranker(f'{{"{last}": 10}}'))
    )
    assert ranked[0].rerank_score == pytest.approx(6.0)
    assert ranked[0].chunk != plain[0].chunk
    broken = index.search(query, embedder, reranker=LanguageModelReranker(Ranker("busy")))
    assert [r.chunk for r in broken] == [r.chunk for r in plain]


def test_the_language_model_ranks_only_when_there_is_one(settings: Settings) -> None:
    light = dataclasses.replace(settings, reranker_backend="llm", enable_reranker=True)
    hosted = dataclasses.replace(light, llm_provider="gemini", llm_api_key="key", llm_model="")
    provider = build_provider("gemini", "key", "a,b")
    assert isinstance(Services._reranker(hosted, provider), LanguageModelReranker)
    assert Services._reranker(hosted, StubProvider()) is None
    assert Services._reranker(hosted, UnavailableProvider(ProviderError("no key"))) is None
    off = dataclasses.replace(hosted, enable_reranker=False)
    assert Services._reranker(off, provider) is None


def test_the_compact_model_searches_the_full_models_vectors() -> None:
    name = "BAAI/bge-base-en-v1.5"
    assert embedder_id_for("compact", name) == embedder_id_for("fastembed", name)


def test_both_images_run_the_same_versions() -> None:
    def pins(path: Path) -> dict[str, str]:
        lines = (line.split("#")[0].strip() for line in path.read_text().splitlines())
        return dict(line.split("==", 1) for line in lines if "==" in line)

    full, light = pins(ROOT / "requirements.txt"), pins(ROOT / "requirements-light.txt")
    assert {k: v for k, v in light.items() if k in full and full[k] != v} == {}
    # tokenizers comes with fastembed in the full image.
    assert set(light) - set(full) == {"tokenizers"}


def test_ranking_for_a_small_allowance_shortens_every_passage_alike() -> None:
    class Small(Ranker):
        def stream(
            self,
            system_prompt: str,
            user_prompt: str,
            second_look: bool = False,
            shorten: Callable[[int], str] | None = None,
        ) -> Iterator[str]:
            assert shorten is not None
            yield from super().stream(system_prompt, shorten(3000))

    model = Small('{"2": 9}')
    LanguageModelReranker(model).score("Who?", ["a" * 5000, "b" * 5000, "c" * 5000])
    (prompt,) = model.prompts
    assert 2900 < len(prompt) <= 3000
    assert prompt.count("a" * 900) == prompt.count("b" * 900) == prompt.count("c" * 900) == 1


def test_the_backup_company_needs_only_its_key(settings: Settings) -> None:
    def models(**changes: str) -> list[str]:
        chosen = {"llm_provider": "gemini", "llm_api_key": "g", "llm_backup_api_key": "b"}
        provider = Services._provider(dataclasses.replace(settings, **{**chosen, **changes}))
        if not isinstance(provider, OpenAICompatibleProvider):
            return [provider.name]
        return [f"{m['provider']}:{m['model'].split('-')[0]}" for m in provider.availability()]

    both = models()
    assert both[0].startswith("gemini:") and "groq:openai/gpt" in both
    assert all(m.startswith("gemini:") for m in models(llm_backup_api_key=""))
    assert all(m.startswith("groq:") for m in models(llm_api_key=""))
    assert all(m.startswith("gemini:") for m in models(llm_backup_provider="unheard-of"))
    assert models(llm_api_key="", llm_backup_api_key="") == ["unavailable"]
    assert models(llm_provider="stub") == ["stub"]
