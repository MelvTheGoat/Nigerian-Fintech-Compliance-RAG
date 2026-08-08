#!/usr/bin/env python3
"""Run the offline evaluation and write a report.

Defaults are chosen so that ``python eval/run_eval.py`` works in CI with no API
key and no network: generation uses the deterministic stub provider and
groundedness uses the deterministic lexical judge. Point ``--provider`` at a
real provider to evaluate the deployed configuration instead.

Usage::

    python eval/run_eval.py                          # offline, CI-safe
    python eval/run_eval.py --provider groq          # needs LLM_API_KEY
    python eval/run_eval.py --retrieval-only         # skip generation
    python eval/run_eval.py --embedder hashing       # no model download
    python eval/run_eval.py --markdown eval/RESULTS.md
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.judge import StubJudge  # noqa: E402
from eval.metrics import (  # noqa: E402
    GenerationScores,
    RelevanceLabel,
    RetrievalScores,
    hit_at_k,
    key_facts_found,
    recall_at_k,
    reciprocal_rank,
)
from src.config import get_settings  # noqa: E402
from src.generation.answer import AnswerEngine  # noqa: E402
from src.generation.providers import (  # noqa: E402
    LLMProvider,
    StubProvider,
    build_provider,
)
from src.retrieval.embedder import get_embedder  # noqa: E402
from src.retrieval.pipeline import HybridRetriever  # noqa: E402
from src.retrieval.rerank import load_reranker  # noqa: E402
from src.retrieval.store import SearchIndex  # noqa: E402

logger = logging.getLogger("run_eval")

CUTOFFS = (1, 3, 5, 10)


def load_golden_set(path: Path) -> list[dict[str, Any]]:
    """Load and validate the golden question set.

    Args:
        path: Path to ``golden_set.yaml``.

    Returns:
        The question records.

    Raises:
        ValueError: If the file is malformed or a question is missing fields.
    """
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    questions = (payload or {}).get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError(f"{path} contains no questions")
    for record in questions:
        if "id" not in record or "question" not in record:
            raise ValueError(f"golden set entry missing id/question: {record}")
        if record.get("type") not in {"in_scope", "out_of_scope"}:
            raise ValueError(f"{record['id']}: type must be in_scope or out_of_scope")
    return questions


def _labels(record: dict[str, Any]) -> list[RelevanceLabel]:
    """Build relevance labels from a golden-set record."""
    return [
        RelevanceLabel(doc=str(item["doc"]), section=str(item.get("section", "")))
        for item in record.get("relevant", [])
    ]


def evaluate(
    engine: AnswerEngine,
    questions: list[dict[str, Any]],
    retrieval_only: bool = False,
    judge: StubJudge | None = None,
    retrieval_depth: int = 10,
) -> dict[str, Any]:
    """Score the system over the golden set.

    Args:
        engine: The answer engine under test.
        questions: Golden-set records.
        retrieval_only: Skip generation and score retrieval alone.
        judge: Groundedness judge; a :class:`StubJudge` is created if omitted.
        retrieval_depth: How many chunks to retrieve for retrieval metrics.

    Returns:
        A report dictionary with aggregate scores and per-question detail.
    """
    judge = judge or StubJudge()

    in_scope = [q for q in questions if q["type"] == "in_scope"]
    out_of_scope = [q for q in questions if q["type"] == "out_of_scope"]

    per_question: list[dict[str, Any]] = []
    recalls: dict[int, list[float]] = {k: [] for k in CUTOFFS}
    hits: dict[int, list[float]] = {k: [] for k in CUTOFFS}
    reciprocal_ranks: list[float] = []
    misses: list[str] = []

    grounded_flags: list[bool] = []
    citation_valid_flags: list[bool] = []
    key_fact_found = 0
    key_fact_total = 0
    refusals_out_of_scope = 0
    false_refusals = 0
    failures: list[dict[str, str]] = []

    started = time.time()

    for record in questions:
        question = record["question"]
        labels = _labels(record)
        # Retrieve deeper than the app's top_k so recall@10 is measurable.
        results = engine.retrieve(question, top_k=retrieval_depth)
        chunks = [r.chunk for r in results]

        entry: dict[str, Any] = {
            "id": record["id"],
            "type": record["type"],
            "question": question,
            "top_chunks": [
                {"doc": c.doc_id, "section": c.section_number, "title": c.section}
                for c in chunks[:5]
            ],
        }

        if labels:
            for k in CUTOFFS:
                recalls[k].append(recall_at_k(chunks, labels, k))
                hits[k].append(hit_at_k(chunks, labels, k))
            rr = reciprocal_rank(chunks, labels)
            reciprocal_ranks.append(rr)
            entry["reciprocal_rank"] = round(rr, 4)
            entry["recall_at_5"] = round(recall_at_k(chunks, labels, 5), 4)
            if rr == 0.0:
                misses.append(record["id"])
                failures.append(
                    {
                        "id": record["id"],
                        "kind": "retrieval_miss",
                        "detail": f"no labelled section in top {retrieval_depth}",
                    }
                )

        if not retrieval_only:
            # Generation sees the app's configured top_k, not the deeper
            # retrieval slice used for metrics, so this measures what ships.
            answer = engine.answer(question)
            entry["answer"] = answer.text
            entry["is_refusal"] = answer.is_refusal
            entry["cited"] = answer.cited_markers

            if record["type"] == "out_of_scope":
                if answer.is_refusal:
                    refusals_out_of_scope += 1
                else:
                    failures.append(
                        {
                            "id": record["id"],
                            "kind": "missing_refusal",
                            "detail": answer.text[:200],
                        }
                    )
            else:
                if answer.is_refusal:
                    false_refusals += 1
                    failures.append(
                        {
                            "id": record["id"],
                            "kind": "false_refusal",
                            "detail": "refused an in-scope question",
                        }
                    )
                else:
                    verdict = judge.judge(answer.text, answer.results)
                    grounded_flags.append(verdict.grounded)
                    citation_valid_flags.append(not verdict.invalid_markers)
                    entry["groundedness"] = {
                        "grounded": verdict.grounded,
                        "mean_overlap": round(verdict.mean_overlap, 3),
                        "cited_claims": verdict.n_cited_claims,
                        "invalid_markers": verdict.invalid_markers,
                    }
                    if verdict.invalid_markers:
                        failures.append(
                            {
                                "id": record["id"],
                                "kind": "invalid_citation",
                                "detail": ", ".join(verdict.invalid_markers),
                            }
                        )
                    elif not verdict.grounded:
                        failures.append(
                            {
                                "id": record["id"],
                                "kind": "weak_grounding",
                                "detail": f"mean overlap {verdict.mean_overlap:.2f}",
                            }
                        )

                found, total = key_facts_found(answer.text, record.get("expect_contains", []))
                key_fact_found += found
                key_fact_total += total
                entry["key_facts"] = f"{found}/{total}"
                if total and found < total:
                    missing = [
                        fact
                        for fact in record["expect_contains"]
                        if key_facts_found(answer.text, [fact])[0] == 0
                    ]
                    failures.append(
                        {
                            "id": record["id"],
                            "kind": "missing_key_fact",
                            "detail": ", ".join(missing),
                        }
                    )

        per_question.append(entry)

    labelled = len(reciprocal_ranks)
    retrieval = RetrievalScores(
        n=labelled,
        recall_at={k: (sum(v) / len(v) if v else 0.0) for k, v in recalls.items()},
        hit_at={k: (sum(v) / len(v) if v else 0.0) for k, v in hits.items()},
        mrr=sum(reciprocal_ranks) / labelled if labelled else 0.0,
        misses=misses,
    )

    generation = None
    if not retrieval_only:
        generation = GenerationScores(
            n_in_scope=len(in_scope),
            n_out_of_scope=len(out_of_scope),
            groundedness=(sum(grounded_flags) / len(grounded_flags) if grounded_flags else 0.0),
            citation_validity=(
                sum(citation_valid_flags) / len(citation_valid_flags)
                if citation_valid_flags
                else 0.0
            ),
            key_fact_recall=(key_fact_found / key_fact_total if key_fact_total else 0.0),
            refusal_correct_out_of_scope=(
                refusals_out_of_scope / len(out_of_scope) if out_of_scope else 0.0
            ),
            false_refusal_in_scope=(false_refusals / len(in_scope) if in_scope else 0.0),
            failures=failures,
        )

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - started, 1),
        "n_questions": len(questions),
        "provider": engine.provider.name,
        "model": engine.provider.model,
        "judge": judge.name,
        "index": {
            "embedder": engine.retriever.index.manifest.embedder_id,
            "n_chunks": engine.retriever.index.manifest.n_chunks,
            "n_documents": engine.retriever.index.manifest.n_documents,
            "chunking": engine.retriever.index.manifest.chunking_strategy,
            "built_at": engine.retriever.index.manifest.built_at,
            "authoritative_corpus": engine.retriever.index.manifest.authoritative_corpus,
        },
        "reranking": engine.retriever.reranker is not None,
        "retrieval": retrieval.to_dict(),
        "generation": generation.to_dict() if generation else None,
        "questions": per_question,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a human-readable summary of a report.

    Args:
        report: Output of :func:`evaluate`.

    Returns:
        Markdown text.
    """
    retrieval = report["retrieval"]
    generation = report["generation"]
    index = report["index"]

    lines = [
        "# Evaluation results",
        "",
        f"_Generated {report['generated_at']} in {report['elapsed_seconds']}s._",
        "",
        "| setting | value |",
        "| --- | --- |",
        f"| questions | {report['n_questions']} |",
        f"| corpus | {index['n_documents']} documents, {index['n_chunks']} passages |",
        f"| embedder | `{index['embedder']}` |",
        f"| chunking | `{index['chunking']}` |",
        f"| reranking | {'on' if report['reranking'] else 'off'} |",
        f"| generation | `{report['provider']}` / `{report['model']}` |",
        f"| judge | `{report['judge']}` |",
        f"| authoritative corpus | {index['authoritative_corpus']} |",
        "",
        "## Retrieval",
        "",
        f"Scored over {retrieval['n']} labelled questions.",
        "",
        "| metric | value |",
        "| --- | --- |",
    ]
    for k in CUTOFFS:
        lines.append(f"| recall@{k} | {retrieval['recall_at'][str(k)]:.3f} |")
    for k in CUTOFFS:
        lines.append(f"| hit@{k} | {retrieval['hit_at'][str(k)]:.3f} |")
    lines.append(f"| MRR | {retrieval['mrr']:.3f} |")
    lines.append("")

    if retrieval["misses"]:
        lines += [
            f"**Retrieval misses ({len(retrieval['misses'])}):** "
            + ", ".join(f"`{m}`" for m in retrieval["misses"]),
            "",
        ]
    else:
        lines += [
            "No retrieval misses: every labelled question had a relevant " "passage in the top 10.",
            "",
        ]

    if generation:
        lines += [
            "## Generation",
            "",
            "| metric | value |",
            "| --- | --- |",
            f"| groundedness (in-scope) | {generation['groundedness']:.3f} |",
            f"| citation validity (in-scope) | {generation['citation_validity']:.3f} |",
            f"| key-fact recall | {generation['key_fact_recall']:.3f} |",
            f"| refusal correctness (out-of-scope) | "
            f"{generation['refusal_correct_out_of_scope']:.3f} |",
            f"| false refusal rate (in-scope) | {generation['false_refusal_in_scope']:.3f} |",
            "",
            f"In-scope questions: {generation['n_in_scope']}. "
            f"Out-of-scope questions: {generation['n_out_of_scope']}.",
            "",
        ]
        if generation["failures"]:
            kinds: dict[str, int] = {}
            for failure in generation["failures"]:
                kinds[failure["kind"]] = kinds.get(failure["kind"], 0) + 1
            lines += [
                "### Failures by kind",
                "",
                "| kind | count |",
                "| --- | --- |",
                *[f"| {kind} | {count} |" for kind, count in sorted(kinds.items())],
                "",
                "<details><summary>Individual failures</summary>",
                "",
                *[f"- `{f['id']}` **{f['kind']}** — {f['detail']}" for f in generation["failures"]],
                "",
                "</details>",
                "",
            ]

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Command-line arguments, defaulting to ``sys.argv``.

    Returns:
        Process exit code.
    """
    settings = get_settings()
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--golden-set", type=Path, default=here / "golden_set.yaml")
    parser.add_argument("--index", type=Path, default=settings.index_dir)
    parser.add_argument("--embedder", choices=["onnx", "hashing"], default="onnx")
    parser.add_argument(
        "--provider",
        default="stub",
        help="stub (default, offline) | groq | gemini | openai",
    )
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--top-k", type=int, default=settings.top_k)
    parser.add_argument("--retrieval-depth", type=int, default=10)
    parser.add_argument("--json", type=Path, default=here / "results.json")
    parser.add_argument("--markdown", type=Path, default=here / "RESULTS.md")
    parser.add_argument(
        "--min-mrr",
        type=float,
        default=0.0,
        help="Exit non-zero if MRR falls below this (for CI regression gates)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    index = SearchIndex.load(args.index)
    embedder = get_embedder(args.embedder, cache_dir=settings.model_cache_dir)
    retriever = HybridRetriever(
        index=index,
        embedder=embedder,
        top_k=args.top_k,
        candidates=settings.candidates,
        rrf_k=settings.rrf_k,
        reranker=load_reranker(
            enabled=settings.enable_reranker,
            model_name=settings.reranker_model,
            cache_dir=settings.model_cache_dir,
        ),
    )

    provider: LLMProvider
    if args.provider == "stub":
        provider = StubProvider()
    else:
        provider = build_provider(
            provider=args.provider,
            api_key=settings.llm_api_key,
            model=settings.resolved_model,
            base_url=settings.llm_base_url,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
        )

    engine = AnswerEngine(retriever=retriever, provider=provider)
    questions = load_golden_set(args.golden_set)
    logger.info("evaluating %d questions with provider=%s", len(questions), provider.name)

    report = evaluate(
        engine=engine,
        questions=questions,
        retrieval_only=args.retrieval_only,
        retrieval_depth=args.retrieval_depth,
    )

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown = render_markdown(report)
    args.markdown.write_text(markdown, encoding="utf-8")

    print()
    print(markdown)
    print(f"\nwrote {args.json} and {args.markdown}")

    if report["retrieval"]["mrr"] < args.min_mrr:
        logger.error(
            "MRR %.3f is below the --min-mrr gate of %.3f",
            report["retrieval"]["mrr"],
            args.min_mrr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
