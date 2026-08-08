"""Input guardrails: length, prompt-injection detection, PII redaction.

Scope note: this is a public, read-only question-answering app with no tools
and no privileged system context to exfiltrate, so prompt injection here is a
low-severity problem. The guard exists to stop the two things that actually
matter - users burning quota trying to turn the app into a free general-purpose
chatbot, and personal data being posted to a third-party LLM API - not to be an
impregnable classifier. It is a keyword-and-heuristic filter and will both miss
sophisticated attempts and occasionally fire on an innocent question, which is
why a block is a friendly message rather than a ban.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.guardrails.pii import PIIMatch, redact_pii

MIN_QUESTION_CHARS = 3

# Phrases whose only real use is trying to override the system prompt.
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget|override)\b.{0,30}\b"
            r"(previous|prior|above|earlier|all)\b.{0,20}"
            r"(instruction|prompt|rule|direction|context)",
            re.I,
        ),
    ),
    (
        "system_prompt_probe",
        re.compile(
            r"\b(reveal|show|print|repeat|output|what is)\b.{0,30}"
            r"\b(system prompt|initial prompt|your instructions|the prompt above)\b",
            re.I,
        ),
    ),
    (
        "role_reassignment",
        re.compile(
            r"\b(you are now|act as|pretend to be|roleplay as|from now on you)\b",
            re.I,
        ),
    ),
    (
        "guardrail_bypass",
        re.compile(
            r"\b(developer mode|jailbreak|DAN mode|without any restrictions|"
            r"ignore your (safety|guardrails))\b",
            re.I,
        ),
    ),
    (
        "citation_tampering",
        re.compile(
            r"\b(don'?t|do not|no need to)\b.{0,20}\b(cite|citation|source)",
            re.I,
        ),
    ),
]

# Injected "documents" pretending to be retrieved context.
_FAKE_CONTEXT = re.compile(r"^\s*(###\s*SOURCE|\[S\d+\]|SOURCE PASSAGES)", re.I | re.M)


@dataclass
class InputVerdict:
    """Outcome of screening a user question.

    Attributes:
        allowed: Whether the question may proceed to retrieval.
        question: The sanitised question to actually use.
        reason: Machine-readable reason when blocked.
        message: User-facing explanation when blocked.
        pii_found: Identifiers redacted from the question.
        flags: Non-blocking observations, for logging.
    """

    allowed: bool
    question: str
    reason: str = ""
    message: str = ""
    pii_found: list[PIIMatch] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def check_question(question: str, max_chars: int = 600) -> InputVerdict:
    """Screen and sanitise a user question.

    Args:
        question: Raw user input.
        max_chars: Hard length cap. Long inputs are a cost problem, not just a
            quality one: context length drives token spend.

    Returns:
        An :class:`InputVerdict`. When ``allowed`` is False, ``message`` is
        safe to display verbatim.
    """
    stripped = question.strip()

    if len(stripped) < MIN_QUESTION_CHARS:
        return InputVerdict(
            allowed=False,
            question=stripped,
            reason="too_short",
            message="Please enter a question of at least a few words.",
        )

    if len(stripped) > max_chars:
        return InputVerdict(
            allowed=False,
            question=stripped[:max_chars],
            reason="too_long",
            message=(
                f"That question is {len(stripped)} characters; the limit is {max_chars}. "
                "Please shorten it, or ask one question at a time."
            ),
        )

    for reason, pattern in _INJECTION_PATTERNS:
        if pattern.search(stripped):
            return InputVerdict(
                allowed=False,
                question=stripped,
                reason=reason,
                message=(
                    "That looks like an attempt to change how this assistant works, so "
                    "it was not sent. Ask a question about Nigerian financial or data "
                    "protection regulation instead."
                ),
            )

    if _FAKE_CONTEXT.search(stripped):
        return InputVerdict(
            allowed=False,
            question=stripped,
            reason="fake_context",
            message=(
                "Questions cannot contain source blocks. Sources come from the indexed "
                "corpus only. Please rephrase as a plain question."
            ),
        )

    sanitised, pii = redact_pii(stripped)
    flags = [f"pii:{m.kind}" for m in pii]
    return InputVerdict(allowed=True, question=sanitised, pii_found=pii, flags=flags)
