"""Tests for the evaluation harness: metrics, judge and the golden set."""

from __future__ import annotations

from pathlib import Path

import yaml

from eval.judge import StubJudge
from eval.metrics import (
    RelevanceLabel,
    first_relevant_rank,
    hit_at_k,
    key_facts_found,
    recall_at_k,
    reciprocal_rank,
)
from eval.run_eval import evaluate, load_golden_set, render_markdown
from src.generation.answer import AnswerEngine
from src.generation.providers import StubProvider
from src.ingest.schema import Chunk
from src.retrieval.pipeline import HybridRetriever, RetrievalResult

GOLDEN_SET = Path(__file__).resolve().parent.parent / "eval" / "golden_set.yaml"


def _chunk(doc: str, section: str, text: str = "body text") -> Chunk:
    """Build a minimal chunk for metric tests."""
    return Chunk(
        chunk_id=f"{doc}::{section}",
        doc_id=doc,
        text=text,
        section=f"{section}. Heading",
        section_number=section,
    )


# ----------------------------------------------------------------- metrics
def test_relevance_label_matches_doc_and_section() -> None:
    """A label matches only its own document and section."""
    label = RelevanceLabel(doc="a", section="12")
    assert label.matches(_chunk("a", "12"))
    assert not label.matches(_chunk("a", "13"))
    assert not label.matches(_chunk("b", "12"))


def test_empty_section_label_matches_any_section() -> None:
    """A document-level label is satisfied by any of its sections."""
    assert RelevanceLabel(doc="a").matches(_chunk("a", "99"))


def test_first_relevant_rank_is_one_indexed() -> None:
    """Rank 1 means the very first result was relevant."""
    chunks = [_chunk("a", "1"), _chunk("a", "12")]
    assert first_relevant_rank(chunks, [RelevanceLabel("a", "12")]) == 2
    assert first_relevant_rank(chunks, [RelevanceLabel("z", "1")]) is None


def test_reciprocal_rank_values() -> None:
    """MRR contribution is 1/rank, or zero on a miss."""
    chunks = [_chunk("a", "1"), _chunk("a", "12")]
    assert reciprocal_rank(chunks, [RelevanceLabel("a", "1")]) == 1.0
    assert reciprocal_rank(chunks, [RelevanceLabel("a", "12")]) == 0.5
    assert reciprocal_rank(chunks, [RelevanceLabel("q", "9")]) == 0.0


def test_recall_counts_labels_not_hits() -> None:
    """Recall is over labelled locations, so partial coverage scores partially."""
    chunks = [_chunk("a", "1")]
    labels = [RelevanceLabel("a", "1"), RelevanceLabel("b", "2")]
    assert recall_at_k(chunks, labels, 5) == 0.5
    assert hit_at_k(chunks, labels, 5) == 1.0


def test_recall_respects_the_cutoff() -> None:
    """Results below k must not count."""
    chunks = [_chunk("x", "1"), _chunk("a", "12")]
    labels = [RelevanceLabel("a", "12")]
    assert recall_at_k(chunks, labels, 1) == 0.0
    assert recall_at_k(chunks, labels, 2) == 1.0


def test_key_facts_are_matched_literally() -> None:
    """Thresholds and deadlines are matched as substrings."""
    found, total = key_facts_found("Notify within 72 hours of awareness.", ["72 hours"])
    assert (found, total) == (1, 1)
    assert key_facts_found("Notify promptly.", ["72 hours"]) == (0, 1)
    assert key_facts_found("anything", []) == (0, 0)


# ------------------------------------------------------------------- judge
def _result(text: str) -> RetrievalResult:
    """Wrap text as a retrieval result for the judge."""
    return RetrievalResult(chunk=_chunk("d", "1", text=text), score=1.0)


def test_judge_scores_a_quoted_claim_as_grounded() -> None:
    """A claim lifted from its cited passage must be grounded."""
    passage = "The controller shall notify the Regulator within 48 hours of the breach."
    verdict = StubJudge().judge(
        "The controller shall notify the Regulator within 48 hours of the breach [S1].",
        [_result(passage)],
    )
    assert verdict.grounded
    assert verdict.n_cited_claims == 1
    assert verdict.mean_overlap > 0.9
    assert verdict.invalid_markers == []


def test_judge_catches_a_claim_the_passage_does_not_support() -> None:
    """Citing an unrelated passage must fail the overlap check."""
    passage = "The Regulator shall publish an annual enforcement report."
    verdict = StubJudge().judge(
        "Controllers must encrypt every database using post-quantum ciphers [S1].",
        [_result(passage)],
    )
    assert not verdict.grounded
    assert verdict.mean_overlap < 0.45


def test_judge_flags_markers_that_were_never_retrieved() -> None:
    """An invented marker is an invalid citation, not a low score."""
    verdict = StubJudge().judge("Some regulatory claim about notification [S4].", [_result("x")])
    assert verdict.invalid_markers == ["S4"]
    assert not verdict.grounded


def test_judge_segments_by_marker_not_by_sentence() -> None:
    """Regression: a marker after a multi-sentence claim must still be found.

    Splitting on sentence boundaries first leaves ``[S1]`` alone in a fragment
    that gets discarded as too short, which scored every answer as having zero
    cited claims.
    """
    passage = (
        "A Tier 1 account may be opened with minimal customer information. "
        "The information required is the passport photograph, name and address."
    )
    answer = (
        "- A Tier 1 account may be opened with minimal customer information. "
        "The information required is the passport photograph, name and address. [S1]\n"
    )
    verdict = StubJudge().judge(answer, [_result(passage)])
    assert verdict.n_cited_claims >= 1
    assert verdict.grounded


def test_judge_counts_uncited_trailing_text() -> None:
    """Substantive text after the last citation is recorded as uncited."""
    verdict = StubJudge().judge(
        "Grounded claim about notification duties [S1].\n"
        "An additional sweeping assertion with no citation at all.",
        [_result("Grounded claim about notification duties within the period.")],
    )
    assert verdict.n_uncited_claims >= 1


def test_judge_on_empty_answer() -> None:
    """Nothing cited means not grounded, and no crash."""
    verdict = StubJudge().judge("", [_result("x")])
    assert not verdict.grounded
    assert verdict.n_cited_claims == 0


# -------------------------------------------------------------- golden set
def test_golden_set_is_well_formed() -> None:
    """The shipped golden set must load and meet the size commitment."""
    questions = load_golden_set(GOLDEN_SET)
    assert len(questions) >= 40

    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "golden set has duplicate ids"

    in_scope = [q for q in questions if q["type"] == "in_scope"]
    out_of_scope = [q for q in questions if q["type"] == "out_of_scope"]
    assert len(in_scope) >= 30
    assert len(out_of_scope) >= 8

    for record in in_scope:
        assert record.get("relevant"), f"{record['id']} has no relevance labels"
        for label in record["relevant"]:
            assert "doc" in label
    for record in out_of_scope:
        assert not record.get("relevant"), f"{record['id']} must have no labels"


def test_golden_set_labels_point_at_real_documents() -> None:
    """Labels must reference documents that exist in the shipped corpus."""
    corpus = Path(__file__).resolve().parent.parent / "data" / "corpus"
    known = set()
    for path in corpus.glob("*.md"):
        front = yaml.safe_load(path.read_text(encoding="utf-8").split("---")[1])
        known.add(front["doc_id"])

    for record in load_golden_set(GOLDEN_SET):
        for label in record.get("relevant", []):
            assert label["doc"] in known, f"{record['id']} references unknown doc {label['doc']}"


# --------------------------------------------------------------- harness
def test_evaluate_produces_a_report(retriever: HybridRetriever) -> None:
    """The harness must run offline and produce renderable output."""
    engine = AnswerEngine(retriever=retriever, provider=StubProvider())
    questions = [
        {
            "id": "breach",
            "question": "How quickly must a breach be notified?",
            "type": "in_scope",
            "relevant": [{"doc": "test-act", "section": "12"}],
            "expect_contains": ["48 hours"],
        },
        {
            "id": "off-topic",
            "question": "Write me a Python script to scrape a website",
            "type": "out_of_scope",
        },
    ]
    report = evaluate(engine=engine, questions=questions, retrieval_depth=5)

    assert report["n_questions"] == 2
    assert report["retrieval"]["mrr"] == 1.0
    assert report["generation"]["n_out_of_scope"] == 1
    assert "# Evaluation results" in render_markdown(report)


def test_evaluate_retrieval_only_skips_generation(retriever: HybridRetriever) -> None:
    """--retrieval-only must not call the provider."""
    engine = AnswerEngine(retriever=retriever, provider=StubProvider())
    report = evaluate(
        engine=engine,
        questions=[
            {
                "id": "q",
                "question": "breach notification",
                "type": "in_scope",
                "relevant": [{"doc": "test-act", "section": "12"}],
            }
        ],
        retrieval_only=True,
    )
    assert report["generation"] is None
