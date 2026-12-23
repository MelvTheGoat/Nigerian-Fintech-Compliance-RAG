"""Shared text helpers.

The lexical ones are used by the offline stub provider and by the offline judge. Both need the same
notion of "content word" so that their thresholds mean the same thing.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9,./%-]*")

#: Function words and question words carry no evidence about topic or grounding.
STOPWORDS = frozenset(
    """a an the of to in for on at by with and or as is are was were be been being
    it its this that these those from which who whom what when where how why shall
    may must not no if then than there their they them his her our your you we i he
    she but so such any all each other more most can could would should will do does
    did have has had also under over into within upon per about above below between
    need needs required require does do get got make made take taken use used using
    my me mine ours yours am like want""".split()
)


def content_words(text: str, min_length: int = 3) -> set[str]:
    """Extract lowercase content words from text.

    Args:
        text: Input text.
        min_length: Minimum token length to keep.

    Returns:
        The set of content words, stripped of trailing punctuation.
    """
    words = set()
    for raw in _WORD_RE.findall(text.lower()):
        token = raw.strip(",./-")
        if len(token) >= min_length and token not in STOPWORDS:
            words.add(token)
    return words


#: Characters some models write for plain ones. Source markers are only
#: recognised in square brackets, and an invisible character inside one, or
#: inside a figure, keeps it from being found or copied.
_PLAIN = str.maketrans(
    {
        "\u3010": "[",
        "\u3011": "]",
        "\u200b": None,
        "\u2060": None,
        "\ufeff": None,
        "\u00a0": " ",
        "\u202f": " ",
        "\u2011": "-",
    }
)


def plain_marks(text: str) -> str:
    """``text`` with ordinary brackets, spaces and hyphens."""
    return text.translate(_PLAIN)


class _Restart(str):
    """See :data:`RESTART`."""


#: Yielded when an answer broke off part-way and is being written again: the
#: text so far is void, and what follows is the answer from its beginning.
RESTART = _Restart()


def collect(deltas: Iterator[str]) -> str:
    """Join a streamed completion, leaving out anything that was restarted."""
    parts: list[str] = []
    for delta in deltas:
        if delta is RESTART:
            parts.clear()
        parts.append(delta)
    return "".join(parts)
