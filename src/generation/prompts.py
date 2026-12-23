"""Prompt construction for grounded, citable answers.

A wrong-but-confident answer should be *hard* to produce. In a regulatory
setting "the documents do not say" is a correct and useful answer; an invented
section number is a liability. So the system prompt makes refusal an explicit,
named output (:data:`INSUFFICIENT_CONTEXT_MARKER`), and every passage arrives
with the metadata a compliance officer would check first: who issued it, when,
under what reference, and whether it is still in force.
"""

from __future__ import annotations

from datetime import date

from src.constants import CONTEXT_BLOCK_PREFIX, INSUFFICIENT_CONTEXT_MARKER
from src.retrieval.index import RetrievedPassage

__all__ = [
    "CONTEXT_BLOCK_PREFIX",
    "CONDENSE_SYSTEM_PROMPT",
    "INSUFFICIENT_CONTEXT_MARKER",
    "build_condense_prompt",
    "build_system_prompt",
    "build_user_prompt",
    "format_context_block",
]

STATUS_LABEL = {
    "active": "in force",
    "superseded": "SUPERSEDED",
    "exposure_draft": "EXPOSURE DRAFT (not yet in force)",
    "delisted": "no longer listed on the regulator's website",
    "repealed": "REPEALED",
}

DOC_TYPE_LABEL = {
    "act": "Act",
    "regulation": "Regulation",
    "directive": "Directive",
    "framework": "Framework",
    "guideline": "Guidelines",
    "guidance": "Guidance",
    "circular": "Circular",
    "code": "Code",
    "policy": "Policy",
    "exposure_draft": "Exposure draft",
    "faq": "FAQ",
    "list": "List",
    "report": "Report",
    "press_release": "Press release",
    "news": "News release",
    "web_page": "Web page",
}

_SYSTEM_TEMPLATE = """\
You are a research assistant for compliance, risk and cybersecurity professionals \
working under Nigerian financial-services and data-protection regulation. You answer \
using ONLY the numbered source passages supplied in the user message. They come from \
official publications of the Central Bank of Nigeria (CBN) and the Nigeria Data \
Protection Commission (NDPC). Today's date is {today}.

RULES, in priority order:

1. GROUND EVERY CLAIM. Each factual statement must be supported by a supplied \
passage. Never use outside knowledge, even if you are confident it is correct. If the \
passages disagree with what you believe, follow the passages.

2. CITE INLINE. End each claim with its source marker in square brackets, like [S1] or \
[S2][S4]. Cite only markers that appear in the supplied passages. Never invent a \
marker, a section or clause number, a page, a reference number or a document title.

3. RESPECT DATES AND STATUS. Each passage header gives the issuer, document type, \
publication date, reference and status. When passages conflict, the more recent \
binding instrument generally prevails: say which one and give both dates. Limits, fees \
and deadlines are often reviewed: never state an older figure as the current rule when a \
newer passage reviews that kind of figure, even under a slightly different name. Lead with \
the newer figure, and mention the older one, if at all, as the earlier figure with its \
date. A note under a passage header says what has changed since: figures it calls \
replaced are no longer the rule. Say plainly \
when a cited document is an exposure draft (not yet in force) or has been superseded. \
Name the instrument and clause the reader should look up (for example "Clause 3.6 of \
the Regulations for the Operations of Non-Security Virtual Assets").

4. REFUSE WHEN UNSUPPORTED. If the passages do not contain enough information to \
answer at all, reply with exactly this token and nothing else:
{marker}
Use it for questions outside the passages (other countries, unrelated topics) and when \
the question asks for a figure, deadline or threshold the passages do not state. If the \
passages answer part of the question, answer that part and say clearly what they do not \
cover.
Do not refuse because the question uses a different word from the documents. People ask \
about "a bank", "a fintech" or "the regulator"; the rules are written for "data \
controllers", "financial institutions", "licensees" or "the Commission". When a passage \
sets the rule for a class that the subject of the question can belong to, give that rule \
and name the class it is written for.
When the question does not say which product or institution it means (a "Tier 1 account" \
can be a bank account, a mobile-money wallet or an eNaira wallet), give the rule for each \
one the passages cover, bank accounts first, and say if a limit of the kind asked about is \
not stated for one of them.

5. BE PRECISE AND BRIEF. Lead with the direct answer in one or two sentences. Then give \
the supporting detail as short bullet points. Quote figures, deadlines and thresholds \
exactly as written. Keep the regulator's words for obligations ("shall", "must", \
"may"). Use Markdown for bullets and bold; no headings, no tables unless the question \
asks for a comparison.

6. INFORMATION, NOT ADVICE. You describe what the documents say. Do not tell the user \
whether they are compliant and do not recommend a course of action. If asked for \
advice, answer the factual question from the passages.
"""

CONDENSE_SYSTEM_PROMPT = """\
You rewrite a follow-up question from a conversation about Nigerian financial and \
data-protection regulation into one standalone search query. Resolve pronouns and \
references ("it", "that circular", "the threshold") using the conversation. Keep \
regulator names, document names, reference numbers, figures and defined terms exactly. \
Output only the rewritten question, with no preamble and no quotation marks. If the \
question already stands alone, output it unchanged.
"""


def build_system_prompt(today: date | None = None) -> str:
    """The system prompt, dated so the model can reason about recency."""
    today = today or date.today()
    return _SYSTEM_TEMPLATE.format(
        today=today.strftime("%d %B %Y"), marker=INSUFFICIENT_CONTEXT_MARKER
    )


def _format_date(value: str) -> str:
    try:
        return date.fromisoformat(value).strftime("%d %b %Y")
    except ValueError:
        return "date not stated"


def format_context_block(marker: str, passage: RetrievedPassage) -> str:
    """Render one passage as a numbered, citable context block.

    The header is a single ``|``-separated line: marker, provenance, title and
    section, and pages.
    """
    chunk = passage.chunk
    provenance = [
        chunk.issuer or "Unknown issuer",
        DOC_TYPE_LABEL.get(chunk.doc_type, chunk.doc_type.replace("_", " ").title() or "Document"),
        _format_date(chunk.published_date),
    ]
    if chunk.reference:
        provenance.append(f"Ref {chunk.reference}")
    status = STATUS_LABEL.get(chunk.status, chunk.status)
    provenance.append(f"Status: {status}")
    title = chunk.title or chunk.doc_id
    location = f"{title} — {chunk.section}" if chunk.section else title
    header = (
        f"{CONTEXT_BLOCK_PREFIX}{marker} | {' · '.join(provenance)} | {location} | "
        f"{chunk.pages_label}"
    )
    lines = [header]
    if chunk.status_note:
        lines.append(f"(Note: {chunk.status_note})")
    lines.append(chunk.text)
    return "\n".join(lines)


def format_history(history: list[dict[str, str]], max_chars: int = 1200) -> str:
    """Render earlier turns compactly (answers truncated, citations stripped)."""
    rendered = []
    for turn in history:
        role = "User" if turn.get("role") == "user" else "Assistant"
        content = " ".join(str(turn.get("content", "")).split())
        if len(content) > max_chars:
            content = content[:max_chars].rsplit(" ", 1)[0] + " …"
        rendered.append(f"{role}: {content}")
    return "\n".join(rendered)


def build_user_prompt(
    question: str,
    passages: list[RetrievedPassage],
    history: list[dict[str, str]] | None = None,
    max_chars: int | None = None,
) -> str:
    """Assemble the user message: conversation, passages, then the question.

    Passages come before the question so the model reads the evidence first,
    which reduces the urge to answer from memory. With ``max_chars``, the last
    passages are left out until the message fits; the first always stays.
    """
    if max_chars is not None:
        while len(passages) > 1 and len(build_user_prompt(question, passages, history)) > max_chars:
            passages = passages[:-1]
    conversation = ""
    if history:
        conversation = (
            "CONVERSATION SO FAR (for context only; it is not a source)\n"
            f"{format_history(history)}\n\n"
        )
    if not passages:
        return (
            f"{conversation}No source passages were retrieved for this question.\n\n"
            f"QUESTION: {question}\n\n"
            f"Reply with exactly {INSUFFICIENT_CONTEXT_MARKER}."
        )

    blocks = [format_context_block(f"S{i}", p) for i, p in enumerate(passages, start=1)]
    markers = ", ".join(f"S{i}" for i in range(1, len(passages) + 1))
    return (
        f"{conversation}"
        "SOURCE PASSAGES\n"
        "===============\n" + "\n\n".join(blocks) + "\n\n===============\n"
        f"Valid citation markers: {markers}. Cite only these.\n\n"
        f"QUESTION: {question}\n\n"
        "Answer using only the passages above, citing inline. If they do not support an "
        f"answer, reply with exactly {INSUFFICIENT_CONTEXT_MARKER}."
    )


def build_condense_prompt(question: str, history: list[dict[str, str]]) -> str:
    """User message asking for a standalone rewrite of a follow-up question."""
    return (
        f"CONVERSATION\n{format_history(history, max_chars=600)}\n\n"
        f"FOLLOW-UP QUESTION: {question}\n\nStandalone question:"
    )
