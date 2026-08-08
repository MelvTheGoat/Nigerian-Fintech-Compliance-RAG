"""PII detection and redaction.

Users of a KYC/data-protection tool will paste customer records into the box -
that is exactly the population most likely to do it. Anything identified here
is redacted before the text reaches the LLM provider and before it is written
to the feedback log.

The patterns are deliberately Nigeria-aware: BVN (11 digits), NIN (11 digits),
NUBAN account numbers (10 digits) and +234 phone numbers are the identifiers
that actually show up in this domain. Regex PII detection is imprecise by
nature; it is a reduction in exposure, not a guarantee, and the README says so.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Ordered most specific first: a labelled BVN should be reported as a BVN
# rather than as a generic 11-digit run.
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]{2,}\b")),
    (
        "BVN",
        re.compile(r"\b(?:bvn|bank verification number)\D{0,10}(\d{11})\b", re.I),
    ),
    ("NIN", re.compile(r"\b(?:nin|national identity number)\D{0,10}(\d{11})\b", re.I)),
    # PHONE must be tried before CARD: a +234 number is 13 digits and would
    # otherwise be claimed by the 13-19 digit card pattern and mislabelled.
    # The trailing \b keeps this from claiming the front of a longer card number.
    ("PHONE", re.compile(r"(?:\+234|\b0)[789]\d{9}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("ACCOUNT", re.compile(r"\b\d{10}\b")),
    ("ID_NUMBER", re.compile(r"\b\d{11}\b")),
]

_REDACTION = "[REDACTED-{kind}]"


@dataclass(frozen=True)
class PIIMatch:
    """A single detected identifier.

    Attributes:
        kind: Detector name, e.g. ``"BVN"``.
        start: Start offset in the original text.
        end: End offset in the original text.
    """

    kind: str
    start: int
    end: int


def redact_pii(text: str) -> tuple[str, list[PIIMatch]]:
    """Redact personal identifiers from text.

    Args:
        text: Raw text, typically a user question or a generated answer.

    Returns:
        A ``(redacted_text, matches)`` pair. ``matches`` offsets refer to the
        *original* text.
    """
    matches: list[PIIMatch] = []
    claimed: list[tuple[int, int]] = []

    def overlaps(start: int, end: int) -> bool:
        return any(start < c_end and end > c_start for c_start, c_end in claimed)

    for kind, pattern in _PATTERNS:
        for hit in pattern.finditer(text):
            start, end = hit.span()
            if overlaps(start, end):
                continue
            claimed.append((start, end))
            matches.append(PIIMatch(kind=kind, start=start, end=end))

    if not matches:
        return text, []

    # Rebuild right-to-left so earlier offsets stay valid.
    redacted = text
    for found in sorted(matches, key=lambda m: -m.start):
        redacted = (
            redacted[: found.start] + _REDACTION.format(kind=found.kind) + redacted[found.end :]
        )
    return redacted, sorted(matches, key=lambda m: m.start)
