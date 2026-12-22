"""Remembering answers: what is kept, and when it is worked out afresh."""

from __future__ import annotations

from typing import Any

from src.generation.cache import AnswerCache
from src.generation.providers import TRUNCATION_NOTICE
from src.retrieval.index import SearchFilters


def _answer(**changes: Any) -> dict[str, Any]:
    answer = {"answer": "72 hours [S1].", "cited": ["S1"], "error": "", "refusal": False}
    return {**answer, "invalid_citations": [], **changes}


def test_the_same_question_is_recognised() -> None:
    cache = AnswerCache()
    cache.put(cache.key("How soon?", None, None, 1), _answer())
    assert cache.get(cache.key("  how   SOON ", None, None, 1)) == _answer()


def test_a_new_library_or_another_filter_is_another_question() -> None:
    cache = AnswerCache()
    cache.put(cache.key("How soon?", None, None, 1), _answer())
    assert cache.get(cache.key("How soon?", None, None, 2)) is None
    assert cache.get(cache.key("How soon?", SearchFilters(issuers=["CBN"]), None, 1)) is None


def test_only_good_answers_are_kept() -> None:
    cache = AnswerCache()
    key = cache.key("How soon?", None, None, 1)
    for poor in (
        _answer(error="busy"),
        _answer(refusal=True),
        _answer(cited=[]),
        _answer(invalid_citations=["S9"]),
        _answer(answer="Banks must" + TRUNCATION_NOTICE),
    ):
        cache.put(key, poor)
        assert cache.get(key) is None


def test_the_oldest_answer_makes_room_and_a_bad_one_can_be_dropped() -> None:
    cache = AnswerCache(size=2)
    keys = [cache.key(q, None, None, 1) for q in ("a?", "b?", "c?")]
    for key in keys:
        cache.put(key, _answer())
    assert [cache.get(k) is not None for k in keys] == [False, True, True]
    cache.forget("C")
    assert cache.get(keys[2]) is None
