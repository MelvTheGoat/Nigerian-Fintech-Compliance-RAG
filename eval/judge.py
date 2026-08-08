"""Groundedness judging.

The default judge is **deterministic and offline**. CI must be able to score the
system with no API key, no network and no variance between runs, which rules out
an LLM judge as the default. The trade-off is real and worth stating plainly: a
lexical-overlap judge measures whether a claim's content words actually appear in
the passage it cites. That catches the failure that matters most here - a
sentence citing a passage that says nothing of the kind - and misses faithful
paraphrase that shares few words, which it will score as ungrounded. Read the
groundedness number as a conservative lower bound.

Claims are segmented **by citation marker, not by sentence**. In real answers a
marker terminates the claim it supports ("...within 72 hours [S1]."), and a
claim regularly spans several sentences before its citation. Splitting on
sentence boundaries first strands the marker in a fragment of its own and scores
every claim as uncited, which is a measurement bug rather than a finding.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.retrieval.pipeline import RetrievalResult
from src.textutils import content_words

# A run of one or more adjacent markers: "[S1]" or "[S2][S4]".
_MARKER_RUN_RE = re.compile(r"(?:\[S\d{1,2}\]\s*)+")
_MARKER_RE = re.compile(r"\[(S\d{1,2})\]")

#: Claims shorter than this are list bullets, headers or connective tissue.
MIN_CLAIM_CHARS = 25


@dataclass
class ClaimJudgement:
    """Grounding assessment for one cited claim.

    Attributes:
        claim: The claim text, with markers stripped.
        markers: Citation markers supporting it.
        overlap: Best content-word overlap against any cited passage.
        grounded: Whether the overlap cleared the threshold.
    """

    claim: str
    markers: list[str]
    overlap: float
    grounded: bool


@dataclass
class GroundednessResult:
    """Groundedness assessment for a whole answer.

    Attributes:
        grounded: True when every cited claim cleared the threshold and no
            invented marker was used.
        n_cited_claims: Claims that carried at least one citation.
        n_uncited_claims: Substantive text with no citation at all.
        invalid_markers: Markers cited that were not in the retrieved set.
        mean_overlap: Mean overlap across cited claims.
        claims: Per-claim detail.
    """

    grounded: bool
    n_cited_claims: int
    n_uncited_claims: int
    invalid_markers: list[str]
    mean_overlap: float
    claims: list[ClaimJudgement]


class StubJudge:
    """Deterministic lexical-overlap groundedness judge.

    Attributes:
        threshold: Minimum fraction of a claim's content words that must appear
            in a passage it cites for the claim to count as grounded.
    """

    name = "stub-lexical"

    def __init__(self, threshold: float = 0.45) -> None:
        """Configure the judge.

        Args:
            threshold: Overlap threshold in ``[0, 1]``. 0.45 is chosen so a close
                paraphrase passes while a claim sharing only topic words fails.
        """
        self.threshold = threshold

    def judge(self, answer: str, results: list[RetrievalResult]) -> GroundednessResult:
        """Assess whether an answer is supported by the passages it cites.

        Args:
            answer: The generated answer text.
            results: The passages supplied to the model, in prompt order.

        Returns:
            The groundedness assessment.
        """
        passages = {
            f"S{i}": content_words(result.chunk.text) for i, result in enumerate(results, start=1)
        }

        judgements: list[ClaimJudgement] = []
        invalid: set[str] = set()
        uncited = 0
        cursor = 0

        for run in _MARKER_RUN_RE.finditer(answer):
            claim = answer[cursor : run.start()]
            cursor = run.end()
            markers = _MARKER_RE.findall(run.group(0))

            # Keep only the trailing paragraph/bullet: a marker supports the
            # claim immediately before it, not everything since the last one.
            claim = claim.split("\n")[-1].strip(" -*·\t\n")
            if len(claim) < MIN_CLAIM_CHARS:
                continue
            words = content_words(claim)
            if not words:
                continue

            best = 0.0
            for marker in markers:
                if marker not in passages:
                    invalid.add(marker)
                    continue
                best = max(best, len(words & passages[marker]) / len(words))

            judgements.append(
                ClaimJudgement(
                    claim=claim,
                    markers=markers,
                    overlap=best,
                    grounded=best >= self.threshold,
                )
            )

        # Substantive text after the final citation is an uncited claim.
        for leftover in answer[cursor:].split("\n"):
            stripped = leftover.strip(" -*·\t")
            if len(stripped) >= MIN_CLAIM_CHARS and content_words(stripped):
                uncited += 1

        mean_overlap = sum(j.overlap for j in judgements) / len(judgements) if judgements else 0.0
        grounded = bool(judgements) and all(j.grounded for j in judgements) and not invalid

        return GroundednessResult(
            grounded=grounded,
            n_cited_claims=len(judgements),
            n_uncited_claims=uncited,
            invalid_markers=sorted(invalid),
            mean_overlap=mean_overlap,
            claims=judgements,
        )
