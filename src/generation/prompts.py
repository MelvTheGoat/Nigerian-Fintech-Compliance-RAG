"""Prompt construction for grounded, citable answers.

The design goal is that a wrong-but-confident answer should be *hard* to
produce. In a regulatory setting, "I could not find this in the corpus" is a
correct and useful answer; an invented section number is a liability. So the
system prompt makes refusal an explicit, named output rather than a behaviour
the model has to infer, and the refusal is machine-detectable
(:data:`INSUFFICIENT_CONTEXT_MARKER`) so the evaluation harness can score it.
"""

from __future__ import annotations

from src.constants import CONTEXT_BLOCK_PREFIX, INSUFFICIENT_CONTEXT_MARKER
from src.retrieval.pipeline import RetrievalResult

__all__ = [
    "CONTEXT_BLOCK_PREFIX",
    "INSUFFICIENT_CONTEXT_MARKER",
    "SYSTEM_PROMPT",
    "build_user_prompt",
    "format_context_block",
]

SYSTEM_PROMPT = f"""\
You are a research assistant for Nigerian financial-services and data-protection \
regulation. You answer questions for compliance officers and engineers using ONLY \
the numbered source passages supplied in the user message.

RULES, in priority order:

1. GROUND EVERY CLAIM. Each factual sentence must be supported by one of the \
supplied passages. Never use knowledge from outside the passages, even if you are \
confident it is correct. If the passages disagree with what you believe, follow the \
passages and say they are the basis.

2. CITE INLINE. Put the source marker in square brackets at the end of each claim, \
like [S1] or [S2][S4]. Only ever cite markers that appear in the supplied passages. \
Never invent a marker, a section number, a page number or a document title.

3. REFUSE WHEN UNSUPPORTED. If the passages do not contain enough information to \
answer, reply with exactly this token and nothing else:
{INSUFFICIENT_CONTEXT_MARKER}
Use it when the question is outside the corpus (other countries, general legal \
advice, unrelated topics), when the passages are only tangentially related, and \
when the question asks for a specific figure, deadline or threshold that the \
passages do not state. Partial credit is not the goal: a confident wrong answer is \
worse than no answer here.

4. BE PRECISE AND SHORT. Lead with the direct answer in one or two sentences, then \
give the supporting detail as short bullets. Quote exact figures, deadlines and \
thresholds as the passages state them. Preserve the regulator's wording for \
obligations ("shall", "must", "may"). Do not pad.

5. STAY IN SCOPE. You provide information about what the documents say. You do not \
give legal advice, do not tell the user whether they are compliant, and do not \
recommend a course of action. If asked for advice, answer the underlying factual \
question from the passages and note that it is not legal advice.
"""


def format_context_block(marker: str, result: RetrievalResult) -> str:
    """Render one retrieved chunk as a numbered, citable context block.

    Args:
        marker: Source marker, e.g. ``"S1"``.
        result: The retrieval result to render.

    Returns:
        A header line followed by the chunk text.
    """
    chunk = result.chunk
    page = (
        f"p.{chunk.page_start}"
        if chunk.page_start == chunk.page_end
        else f"pp.{chunk.page_start}-{chunk.page_end}"
    )
    title = chunk.title or chunk.doc_id
    section = chunk.section or "Preamble"
    header = f"{CONTEXT_BLOCK_PREFIX}{marker} | {title} — {section} | {page}"
    return f"{header}\n{chunk.text}"


def build_user_prompt(question: str, results: list[RetrievalResult]) -> str:
    """Assemble the user message: retrieved passages followed by the question.

    Passages come first so the model reads the evidence before the question,
    which measurably reduces the urge to answer from memory.

    Args:
        question: The user's question, already sanitised by the input guard.
        results: Retrieved chunks, best first.

    Returns:
        The full user prompt.
    """
    if not results:
        return (
            "No source passages were retrieved for this question.\n\n"
            f"QUESTION: {question}\n\n"
            f"Reply with exactly {INSUFFICIENT_CONTEXT_MARKER}."
        )

    blocks = [format_context_block(f"S{i}", result) for i, result in enumerate(results, start=1)]
    context = "\n\n".join(blocks)
    markers = ", ".join(f"S{i}" for i in range(1, len(results) + 1))
    return (
        "SOURCE PASSAGES\n"
        "===============\n"
        f"{context}\n\n"
        "===============\n"
        f"Valid citation markers: {markers}. Cite only these.\n\n"
        f"QUESTION: {question}\n\n"
        "Answer using only the passages above, citing inline. If they do not "
        f"support an answer, reply with exactly {INSUFFICIENT_CONTEXT_MARKER}."
    )
