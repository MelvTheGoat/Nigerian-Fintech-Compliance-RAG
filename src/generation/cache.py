"""Answers already written, for when the same question is asked again.

A repeated question gets the answer that was generated for it earlier instead
of waiting for, and paying for, the same work twice. Entries belong to one
version of the library and one day, so a new publication or a passed date is
never answered from memory. Nothing is written to disk.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from datetime import date
from typing import Any

from src.generation.providers import TRUNCATION_NOTICE
from src.retrieval.index import SearchFilters

Key = tuple[str, str, int | None, int, date]


class AnswerCache:
    """The most recently used answers, up to ``size`` of them."""

    def __init__(self, size: int = 200) -> None:
        """Keep at most ``size`` answers; 0 keeps none."""
        self._size = size
        self._answers: OrderedDict[Key, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _plain(question: str) -> str:
        return " ".join(question.lower().split()).rstrip(" ?.!")

    def key(
        self, question: str, filters: SearchFilters | None, top_k: int | None, version: int
    ) -> Key:
        """Identify a question asked of one version of the library."""
        return (self._plain(question), repr(filters), top_k, version, date.today())

    def get(self, key: Key) -> dict[str, Any] | None:
        """The answer given to this question before, if any."""
        with self._lock:
            answer = self._answers.get(key)
            if answer is not None:
                self._answers.move_to_end(key)
            return answer

    def put(self, key: Key, answer: dict[str, Any]) -> None:
        """Remember an answer, unless asking again might give a better one."""
        if (
            answer["error"]
            or answer["refusal"]
            or answer["invalid_citations"]
            or not answer["cited"]
            or TRUNCATION_NOTICE in answer["answer"]
        ):
            return
        with self._lock:
            self._answers[key] = answer
            while len(self._answers) > self._size:
                self._answers.popitem(last=False)

    def forget(self, question: str) -> None:
        """Drop the answers to a question, so that it is worked out afresh."""
        plain = self._plain(question)
        with self._lock:
            for key in [k for k in self._answers if k[0] == plain]:
                del self._answers[key]
