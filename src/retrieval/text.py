"""Tokenisation for the keyword (BM25) index.

Regulatory text is full of tokens a generic tokenizer mangles: reference
numbers (``PSP/DIR/PUB/CIR/001/004``), clause numbers (``4.2``, ``40(2)``),
amounts written two ways (``N50,000`` and ``₦50,000``) and acronyms (``BVN``,
``KYC``). Compound tokens are kept whole *and* split into their parts, so both
an exact reference number and a single part of it match.
"""

from __future__ import annotations

import re
from functools import lru_cache

from src.textutils import STOPWORDS

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")
_SEPARATORS = re.compile(r"[./-]")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
_NAIRA = re.compile(r"(?:₦|\bn(?=\d))")
_MAX_COMPOUND = 40


@lru_cache(maxsize=1)
def _stemmer():  # type: ignore[no-untyped-def]
    from py_rust_stemmers import SnowballStemmer

    return SnowballStemmer("english")


def _keep(part: str) -> bool:
    if part in STOPWORDS:
        return False
    return len(part) >= 2 or part.isdigit()


def tokenize(text: str) -> list[str]:
    """Turn text into stemmed keyword tokens.

    Args:
        text: Any text: a passage, a title or a query.

    Returns:
        Tokens in document order (repeats kept, since BM25 counts them).
    """
    text = _THOUSANDS.sub("", text.lower())
    text = _NAIRA.sub(" n ", text)
    words: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        if _SEPARATORS.search(raw):
            if len(raw) <= _MAX_COMPOUND:
                words.append(raw)
            words.extend(part for part in _SEPARATORS.split(raw) if _keep(part))
        elif _keep(raw):
            words.append(raw)
    stemmer = _stemmer()
    return [w if not w.isalpha() else stemmer.stem_word(w) for w in words]
