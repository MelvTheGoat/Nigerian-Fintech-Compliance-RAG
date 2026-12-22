"""Everyday questions reach rules written in the regulators' terms."""

from __future__ import annotations

import pytest

from src.retrieval.manager import IndexManager
from src.retrieval.wording import regulator_wording


@pytest.mark.parametrize(
    ("question", "term"),
    [
        ("When must we tell customers their data was leaked?", "personal data breach"),
        ("We got hacked, who do we tell?", "cyber incident"),
        ("Can people ask us to delete their information?", "erasure"),
        ("Can we keep customer details on a server in America?", "cross-border transfer"),
        ("How much can someone keep in a level one wallet?", "maximum cumulative balance"),
        ("What happens if we break the law?", "penalty"),
        ("Do we need a privacy person?", "data protection officer"),
    ],
)
def test_everyday_words_bring_the_regulators_terms(question: str, term: str) -> None:
    assert term in regulator_wording(question)


def test_other_questions_are_left_alone() -> None:
    assert regulator_wording("What is the cash reserve ratio for merchant banks?") == ""


def test_a_rule_is_found_from_everyday_words(index_manager: IndexManager) -> None:
    results = index_manager.search("Someone stole our users' details, what now?", top_k=3)
    assert any("breach" in r.chunk.text.lower() for r in results)
