"""Sentinels shared between prompt construction and guardrails.

These live in their own module because both :mod:`src.generation.prompts` (which
tells the model to emit them) and :mod:`src.guardrails.output_guard` (which
detects them) need them. Putting them in either package makes generation and
guardrails import each other, which is a genuine import cycle.
"""

from __future__ import annotations

#: Emitted verbatim by the model when the retrieved context cannot support an
#: answer. The UI replaces it with a friendlier message; the evaluation harness
#: uses it to score refusal correctness.
INSUFFICIENT_CONTEXT_MARKER = "INSUFFICIENT_CONTEXT"

#: Prefix of each context block header in the assembled prompt.
CONTEXT_BLOCK_PREFIX = "### SOURCE "
