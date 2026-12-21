"""Evaluate search (and optionally answers) against the live corpus.

    python -m eval.run_eval                  # search quality only, no language model
    python -m eval.run_eval --generate       # also write answers with LLM_PROVIDER
    python -m eval.run_eval --no-rerank      # ablation without the cross-encoder
    python -m eval.run_eval --markdown eval/RESULTS.md --json eval/results.json

Metrics, for in-scope questions:

* **hit@k / MRR**: whether, and how high, a passage from an expected
  document appears in the results.
* **evidence recall**: whether every expected fact appears somewhere in the
  retrieved passages, i.e. whether a model *could* answer from them.
* with ``--generate``: **answer fact recall**, **citation validity** (no
  invented markers) and **false refusals**; for out-of-scope questions,
  **correct refusals**.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api.main import Services  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.generation.answer import PreparedQuestion  # noqa: E402
from src.retrieval.index import RetrievedPassage  # noqa: E402

GOLDEN = Path(__file__).with_name("golden_set.yaml")
CUTOFFS = (1, 3, 8)


def _contains(text: str, fact: str) -> bool:
    """True when any ``|``-separated alternative of ``fact`` is in ``text``."""
    lowered = " ".join(text.lower().split())
    return any(alt.strip().lower() in lowered for alt in fact.split("|"))


def _relevant(passage: RetrievedPassage, expect_docs: list[str]) -> bool:
    title = passage.chunk.title.lower()
    return any(fragment.lower() in title for fragment in expect_docs)


@dataclass
class QuestionResult:
    """Outcome for one question."""

    id: str
    type: str
    question: str
    first_relevant_rank: int | None = None
    evidence_found: list[bool] = field(default_factory=list)
    search_ms: float = 0.0
    top_titles: list[str] = field(default_factory=list)
    answer: str = ""
    answer_ms: float = 0.0
    answer_facts_found: list[bool] = field(default_factory=list)
    refused: bool | None = None
    invalid_citations: list[str] = field(default_factory=list)
    error: str = ""

    @property
    def evidence_recall(self) -> float:
        return 1.0 if all(self.evidence_found) else 0.0


def load_golden(path: Path = GOLDEN) -> list[dict[str, Any]]:
    """Read the question set."""
    questions: list[dict[str, Any]] = yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]
    return questions


def evaluate(
    questions: list[dict[str, Any]],
    services: Services,
    generate: bool = False,
    workers: int = 4,
    per_minute: float = 0,
) -> dict[str, Any]:
    """Run every question against ``services`` and aggregate the metrics.

    Searches run one at a time, so their timings mean something; answers are
    then written ``workers`` at a time, starting at most ``per_minute`` a
    minute when a provider's quota calls for it (0 = no limit).
    """
    settings = services.settings
    index = services.index
    index.reload(force=True)
    _ = index.reranker  # load the models before timing
    index.search("warm up")
    engine = services.engine

    results: list[QuestionResult] = []
    prepared: list[PreparedQuestion] = []
    for q in questions:
        result = QuestionResult(id=q["id"], type=q["type"], question=q["question"])
        # The passages the assistant would be given, not a separate search.
        prepared.append(engine.prepare(q["question"], top_k=max(CUTOFFS)))
        passages = prepared[-1].passages
        result.search_ms = prepared[-1].timings["search_ms"]
        result.top_titles = [p.chunk.title for p in passages[:3]]
        if q["type"] == "in_scope":
            for rank, passage in enumerate(passages, start=1):
                if _relevant(passage, q["expect_docs"]):
                    result.first_relevant_rank = rank
                    break
            context = "\n".join(p.chunk.text for p in passages)
            result.evidence_found = [_contains(context, f) for f in q["expect_facts"]]
        results.append(result)
        print(
            f"{result.id:38s} rank={result.first_relevant_rank} "
            f"evidence={result.evidence_found} {result.search_ms:.0f}ms",
            flush=True,
        )

    if generate:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            pending = []
            for number, item in enumerate(prepared):
                if per_minute and number:
                    time.sleep(60 / per_minute)
                pending.append(pool.submit(engine.complete, item))
            answers = [future.result() for future in pending]
        for q, result, answer in zip(questions, results, answers, strict=True):
            result.answer = answer.text
            result.error = answer.error
            result.refused = answer.is_refusal
            result.answer_ms = answer.meta.get("generate_ms", 0.0)
            result.invalid_citations = answer.verdict.invalid_citations if answer.verdict else []
            if q["type"] == "in_scope":
                result.answer_facts_found = [_contains(answer.text, f) for f in q["expect_facts"]]

    in_scope = [r for r in results if r.type == "in_scope"]
    ranks = [r.first_relevant_rank for r in in_scope]
    summary: dict[str, Any] = {
        "questions": len(results),
        "in_scope": len(in_scope),
        "reranker": settings.enable_reranker and index.reranker is not None,
        "embedding_model": settings.embedding_model,
        "corpus": {"documents": len(index.index.documents), "passages": len(index.index)},
        "mrr": round(statistics.mean(1 / r if r else 0 for r in ranks), 3),
        **{
            f"hit@{k}": round(statistics.mean(1 if r and r <= k else 0 for r in ranks), 3)
            for k in CUTOFFS
        },
        "evidence_recall": round(statistics.mean(r.evidence_recall for r in in_scope), 3),
        "search_ms_p50": round(statistics.median(r.search_ms for r in results), 1),
        "search_ms_max": round(max(r.search_ms for r in results), 1),
    }
    if generate:
        answered = [r for r in in_scope if not r.error]
        out_scope = [r for r in results if r.type == "out_of_scope"]
        times = [r.answer_ms for r in results if not r.error]
        summary.update(
            {
                "provider": f"{engine.provider.name}/{engine.provider.model}",
                "answer_fact_recall": round(
                    statistics.mean(1.0 if all(r.answer_facts_found) else 0.0 for r in answered),
                    3,
                )
                if answered
                else None,
                "false_refusals": sum(1 for r in answered if r.refused),
                "correct_refusals": f"{sum(1 for r in out_scope if r.refused)}/{len(out_scope)}",
                "answers_with_invalid_citations": sum(1 for r in results if r.invalid_citations),
                "answers_failed": sum(1 for r in results if r.error),
                "answer_ms_p50": round(statistics.median(times), 1) if times else None,
            }
        )
    return {"summary": summary, "results": [dataclasses.asdict(r) for r in results]}


def _answer_grade(result: dict[str, Any]) -> str:
    """One word on the written answer, for the results table."""
    if result["refused"] is None:
        return "not run"
    if result["error"]:
        return "failed"
    if result["type"] == "out_of_scope":
        return "declined" if result["refused"] else "should have declined"
    if result["refused"]:
        return "wrongly declined"
    return "all facts" if all(result["answer_facts_found"]) else "facts missing"


def to_markdown(report: dict[str, Any]) -> str:
    """Render the report as Markdown."""
    s = report["summary"]
    lines = [
        "# Evaluation results",
        "",
        f"Corpus: {s['corpus']['documents']} documents, {s['corpus']['passages']} passages. "
        f"Embeddings: `{s['embedding_model']}`. Reranker: {'on' if s['reranker'] else 'off'}.",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for key, value in s.items():
        if key in {"corpus", "embedding_model", "reranker"}:
            continue
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "| Question | Type | First relevant rank | Evidence found | Search ms | Answer |",
        "|---|---|---|---|---|---|",
    ]
    for r in report["results"]:
        evidence = "n/a"
        if r["type"] == "in_scope":
            evidence = "yes" if all(r["evidence_found"]) else "no"
        lines.append(
            f"| {r['id']} | {r['type']} | {r['first_relevant_rank'] or '-'} | {evidence} "
            f"| {r['search_ms']:.0f} | {_answer_grade(r)} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--generate", action="store_true", help="also generate answers")
    parser.add_argument("--workers", type=int, default=4, help="answers written at once")
    parser.add_argument(
        "--per-minute", type=float, default=0, help="most answers to start a minute (free keys)"
    )
    parser.add_argument("--no-rerank", action="store_true", help="disable the cross-encoder")
    parser.add_argument("--json", type=Path, help="write the full report as JSON")
    parser.add_argument("--markdown", type=Path, help="write a Markdown summary")
    args = parser.parse_args(argv)

    settings = get_settings()
    if args.no_rerank:
        settings = dataclasses.replace(settings, enable_reranker=False)
    report = evaluate(
        load_golden(),
        Services.from_settings(settings),
        generate=args.generate,
        workers=args.workers,
        per_minute=args.per_minute,
    )
    print(json.dumps(report["summary"], indent=2))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(to_markdown(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
