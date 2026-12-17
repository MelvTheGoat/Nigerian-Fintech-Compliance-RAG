"""The evaluation harness runs end to end on a small corpus."""

from __future__ import annotations

from eval.run_eval import _contains, evaluate, load_golden, to_markdown
from src.api.main import Services
from src.config import Settings
from src.db.session import Database
from src.generation.providers import build_provider
from src.retrieval.embedder import HashingEmbedder
from src.retrieval.manager import IndexManager


def test_golden_set_is_well_formed() -> None:
    questions = load_golden()
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids))
    for q in questions:
        assert q["type"] in {"in_scope", "out_of_scope"}
        if q["type"] == "in_scope":
            assert q["expect_docs"] and q["expect_facts"]
        else:
            assert not q["expect_docs"]


def test_fact_alternatives() -> None:
    assert _contains("Notify within 72  hours.", "72 hours|seventy-two hours")
    assert not _contains("Notify promptly.", "72 hours")


def test_evaluate_scores_retrieval_and_answers(
    synced_db: Database, settings: Settings, embedder: HashingEmbedder
) -> None:
    index = IndexManager(synced_db, settings, embedder=embedder)
    provider = build_provider("stub", "", "stub-extractive")
    services = Services(settings, synced_db, index, provider, run_scheduler=False)
    questions = [
        {
            "id": "breach",
            "type": "in_scope",
            "question": "Within how many hours must a data breach be notified to the Commission?",
            "expect_docs": ["Data Protection Act"],
            "expect_facts": ["72 hours"],
        },
        {"id": "football", "type": "out_of_scope", "question": "Who won the World Cup?"},
    ]
    report = evaluate(questions, services, generate=True)
    summary = report["summary"]
    assert summary["in_scope"] == 1
    assert summary["hit@8"] == 1.0
    assert summary["evidence_recall"] == 1.0
    assert "answer_fact_recall" in summary
    assert "| breach |" in to_markdown(report)
