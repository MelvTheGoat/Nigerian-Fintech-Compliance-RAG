"""Everyday words and the terms regulations use for them.

People ask what to do when "customer data was leaked"; the Act says "where a
personal data breach is likely to result in a high risk ... communicate the
personal data breach to the data subject". The two share almost no words, so
neither keyword nor semantic search reliably puts them together.

:func:`regulator_wording` names the regulator's terms for the everyday ones in a
question. The search then looks for both, and the question itself is untouched.
Add a line to the glossary when a question misses a rule that is in the library.
Leave out words the rules use themselves ("stablecoin", "outsourcing"): those
questions already find their rule, and extra terms only blur the search.
"""

from __future__ import annotations

import re

#: What a find through these terms counts for, next to 1 for the question's own.
WORDING_WEIGHT = 0.5

_PERSONAL_DATA = (
    r"data|information|details|info|records?|privacy|personal|photos?|numbers?|contacts?|bvn|nin"
)


def _with_data(said: str) -> str:
    """Match ``said`` only in a question that is about personal data."""
    return rf"(?=.*\b({_PERSONAL_DATA})\b).*\b({said})\b"


#: Each entry: what a person writes, and what the rule is likely to say.
_GLOSSARY: list[tuple[str, str]] = [
    # --- data protection
    (
        rf"(?=.*\b({_PERSONAL_DATA}|customers?|users?)\b).*\b(leak\w*|stole|stolen|steal\w*|"
        r"lost|los(e|ing)|got out|hack\w*)\b",
        "personal data breach notify the Commission communicate to the data subject",
    ),
    (r"\b(hack\w*|broke into|break into|attacked|ransom\w*|virus)\b", "cyber incident report"),
    (
        _with_data(r"delet\w+|wip\w+|get rid|throw away|forget"),
        "erasure of personal data, storage limitation, retention",
    ),
    (
        _with_data(
            r"abroad|overseas|another country|other countries|america|usa?|uk|europe|china"
            r"|cloud|servers?"
        ),
        "cross-border transfer of personal data to another country, adequate level of protection",
    ),
    (
        _with_data(r"permission|agree|say yes|ok|okay"),
        "consent of the data subject, lawful basis for processing personal data",
    ),
    (_with_data(r"fix|wrong|mistakes?|out of date"), "rectification of inaccurate personal data"),
    (
        _with_data(r"see|copy|copies|look at|ask for|find out|download"),
        "right of access, data portability, data subject request",
    ),
    (
        _with_data(r"sell\w*|sold|give|giving|pass|hand over|another company|partner"),
        "disclosure to third parties, data processor, data processing agreement",
    ),
    (
        r"\b(privacy|data( protection)?) (person|guy|expert|boss|manager|lead)\b|\bdpo\b",
        "designate a data protection officer",
    ),
    (r"\b(kids?|teen\w*|under ?-?(age|18))\b", "child, parental consent"),
    (r"\b(spam|adverts?|ads|promo\w*|text messages)\b", "direct marketing, right to object"),
    (
        r"\b(robots?|computers?|algorithms?|machines?|ai|software)\b.*\bdeci\w+"
        r"|\bdeci\w+.*\b(robots?|computers?|algorithms?|machines?|ai|software)\b",
        "automated decision-making, profiling",
    ),
    (r"\b(sign up|enrol\w*)\b.*\b(ndpc|data|privacy)\b", "registration, major importance"),
    # --- consequences and complaints
    (
        r"\b(punish\w*|fined|trouble|what happens if|break(ing)? the (law|rules?)|broke the"
        r" (law|rules?)|ignor(e|ed|ing)|don'?t (do|follow|comply))\b",
        "penalty, sanction, contravention, enforcement order, maximum amount",
    ),
    (r"\b(complain(s|ed|ing)?|unhappy|angry)\b", "complaint handling, redress, resolution time"),
    # --- accounts and money
    (
        r"\b(level|tier) ?(one|1|i)\b(?! capital)|\b(basic|simple|smallest) (account|wallet)\b",
        "Tier 1, Level 1, low-value account, three-tiered KYC requirements",
    ),
    (
        r"\b(level|tier) ?(two|2|ii)\b(?! capital)",
        "Tier 2, Level 2, medium-value account, three-tiered KYC requirements",
    ),
    (
        r"\b(level|tier) ?(three|3|iii)\b(?! capital)",
        "Tier 3, Level 3, high-value account, three-tiered KYC requirements",
    ),
    (
        r"\b(how much|most|biggest|highest)\b.*\b(keep|hold|save|store|leave|sit)\b",
        "maximum cumulative balance limit",
    ),
    (
        r"\b(how much|most|biggest|highest)\b.*\b(send|spend|pay|move|take out)\b",
        "daily cumulative transaction limit, maximum single transaction",
    ),
    (
        r"\b(papers?|ids?)\b.*\b(account|wallet)\b|\b(account|wallet)\b.*\b(papers?|ids?)\b",
        "customer identification and verification, customer due diligence",
    ),
    (
        r"\b(dodgy|shady|strange|weird|dirty money|crooks?|criminals?)\b",
        "suspicious transaction report, NFIU, money laundering, terrorism financing",
    ),
    (r"\b(politicians?|governors?|senators?)\b", "politically exposed persons"),
    (
        r"\b(scam\w*|trick\w*|conned|wrong (person|account|number)|by mistake)\b",
        "fraud, unauthorised or erroneous transaction, refund, authorised push payment",
    ),
    (r"\b(real owners?|who (really )?owns)\b", "beneficial ownership, significant control"),
    # --- businesses
    (
        r"\b(start|set ?up|launch|permission to)\b.*"
        r"\b(company|business|bank|fintech|startup|app|shop|branch)\b",
        "licence, approval of the CBN, licensing requirements",
    ),
    (
        r"\bhow much (money|cash)\b.*\b(start|need|begin|set ?up)\b",
        "minimum capital, shareholders' funds",
    ),
    (r"\b(crypto|bitcoin)\b", "virtual assets, digital assets, VASP"),
    (r"\b(card machines?|kiosks?)\b", "point of sale terminal, agent banking"),
    (r"\b(dollars?|change money)\b", "foreign exchange, bureau de change"),
    (
        r"\b((is|are|goes|go|went) (down|offline)|crash\w*|not working|stops? working)\b",
        "downtime, service availability, business continuity, disaster recovery",
    ),
    (r"\b(freelanc\w+|contractors?)\b", "outsourcing, third-party service provider"),
    (r"\b(boss(es)?|top people|ceo)\b", "board of directors, senior management"),
    (r"\b(check|inspect|look into|visit)(s|ing)? (us|our)\b", "audit, examination, inspection"),
]

_COMPILED = [(re.compile(said, re.IGNORECASE | re.DOTALL), meant) for said, meant in _GLOSSARY]


def regulator_wording(question: str) -> str:
    """The regulators' terms for the everyday words in ``question``.

    Args:
        question: The question as asked.

    Returns:
        Search terms, or an empty string when nothing in the glossary applies.
    """
    return ". ".join(meant for said, meant in _COMPILED if said.search(question))
