"""Output guardrails: citation validity, PII scrub, refusal normalisation.

The important check here is cheap and specific: **an answer may only cite
markers that were actually in the retrieved set**. It does not verify that the
cited passage supports the claim - that needs a judge model - but it catches
the most damaging and most common failure mode, which is a model inventing
``[S9]`` or a section number that was never retrieved. A citation the user
cannot verify is worse than no citation, because it looks verifiable.

Behaviour on a bad citation is to strip the invalid marker and append a
visible warning rather than to discard the answer: silently dropping the
answer teaches the user nothing, and the retrieved sources are still shown.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.constants import INSUFFICIENT_CONTEXT_MARKER
from src.guardrails.pii import redact_pii

_CITATION_RE = re.compile(r"\[(S\d{1,2})\]")
#: Line numbers some models add to a marker: "[S3†L1-L7]".
_LINES_RE = re.compile(r"(\bS\d{1,2})\s*†[^\],;]*")
_GROUPED_RE = re.compile(r"\[S\d{1,2}(?:\s*[,;]\s*S\d{1,2})+\]")

REFUSAL_MESSAGE = (
    "The CBN and NDPC publications in this library do not answer that question.\n\n"
    "It may fall outside what these two regulators publish, or the rule may be "
    "worded differently. Try asking it another way. The closest passages found are "
    "listed below so you can judge for yourself."
)

_UNVERIFIED_NOTE = (
    "\n\n> **Citation check:** this answer referenced {bad} source(s) that were "
    "not in the retrieved set ({markers}). Those markers were removed. Treat the "
    "affected statements as unverified and check the passages below."
)


@dataclass
class OutputVerdict:
    """Outcome of screening a generated answer.

    Attributes:
        text: The answer to display, after scrubbing.
        is_refusal: True when the model declined for lack of support.
        invalid_citations: Markers cited but never retrieved.
        cited_markers: Valid markers the answer actually cites.
        pii_redacted: Whether PII was scrubbed from the answer.
        flags: Non-blocking observations, for logging.
    """

    text: str
    is_refusal: bool = False
    invalid_citations: list[str] = field(default_factory=list)
    cited_markers: list[str] = field(default_factory=list)
    pii_redacted: bool = False
    flags: list[str] = field(default_factory=list)

    @property
    def is_grounded(self) -> bool:
        """True when the answer cites at least one valid source, or refuses."""
        return self.is_refusal or bool(self.cited_markers)


def check_answer(answer: str, valid_markers: list[str]) -> OutputVerdict:
    """Screen a generated answer before it is shown to the user.

    Args:
        answer: Raw model output.
        valid_markers: Markers supplied in the prompt, e.g. ``["S1", "S2"]``.

    Returns:
        An :class:`OutputVerdict` whose ``text`` is safe to display.
    """
    text = answer.strip()

    if not text:
        return OutputVerdict(text=REFUSAL_MESSAGE, is_refusal=True, flags=["empty_response"])

    # The model was told to emit the sentinel alone; accept it anywhere in a
    # short response, since models often wrap it in a sentence.
    if INSUFFICIENT_CONTEXT_MARKER in text:
        return OutputVerdict(text=REFUSAL_MESSAGE, is_refusal=True, flags=["refusal"])

    text = _LINES_RE.sub(r"\1", text)
    # Models often group markers ("[S1, S3]"); split them so each is checked.
    text = _GROUPED_RE.sub(lambda m: "".join(f"[{x}]" for x in re.findall(r"S\d{1,2}", m[0])), text)

    valid = set(valid_markers)
    found = _CITATION_RE.findall(text)
    invalid = sorted({marker for marker in found if marker not in valid})
    cited = sorted({marker for marker in found if marker in valid})

    flags: list[str] = []
    if invalid:
        flags.append("invalid_citation")
        for marker in invalid:
            text = text.replace(f"[{marker}]", "")
        text = re.sub(r"[ \t]{2,}", " ", text).strip()
        text += _UNVERIFIED_NOTE.format(bad=len(invalid), markers=", ".join(invalid))

    if not found:
        flags.append("uncited")

    text, pii = redact_pii(text)
    if pii:
        flags.append("pii_in_output")

    return OutputVerdict(
        text=text,
        is_refusal=False,
        invalid_citations=invalid,
        cited_markers=cited,
        pii_redacted=bool(pii),
        flags=flags,
    )
