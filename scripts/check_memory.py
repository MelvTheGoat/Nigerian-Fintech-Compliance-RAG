#!/usr/bin/env python3
"""Measure peak resident memory against the Hugging Face free-tier budget.

The free tier gives 2GB of RAM to a single container. Streamlit runs the app
script inside its own server process, so the number that matters is the peak RSS
of *one* Python process that has imported Streamlit, loaded the index, loaded the
embedder and served a query. This script reproduces that process shape and
reports the high-water mark stage by stage, so it is obvious what to cut if the
budget is blown.

The cross-encoder measurement is a deliberate approximation and is labelled as
one: ``ms-marco-MiniLM-L-6-v2`` shares its backbone with the bi-encoder (6
layers, 384 hidden, 22.7M parameters; it differs only in the classification
head), so loading a second ONNX session of the bi-encoder measures the marginal
cost of adding a cross-encoder to within a few MB.

Usage::

    python scripts/check_memory.py
    python scripts/check_memory.py --skip-streamlit   # library stack only
    python scripts/check_memory.py --json             # machine-readable
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings  # noqa: E402

# Hugging Face Spaces free tier ("CPU basic"): 2 vCPU, 16GB disk, 2GB RAM.
HARD_LIMIT_MB = 2048
# Leave headroom for request handling, the OS page cache and Streamlit's
# per-session state; going over this is a warning, not a hard failure.
TARGET_MB = 1536


def current_rss_mb() -> float:
    """Return the process's current resident set size in MB."""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def peak_rss_mb() -> float:
    """Return the process's peak resident set size (high-water mark) in MB."""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class Stages:
    """Accumulates stage-by-stage memory readings."""

    def __init__(self) -> None:
        """Start recording from the current baseline."""
        self.rows: list[tuple[str, float, float, float]] = []
        self._previous = current_rss_mb()
        self.record("baseline python interpreter")

    def record(self, label: str) -> None:
        """Record a reading.

        Args:
            label: Name of the stage that just completed.
        """
        gc.collect()
        current = current_rss_mb()
        self.rows.append((label, current, current - self._previous, peak_rss_mb()))
        self._previous = current

    def render(self) -> str:
        """Format the readings as a table."""
        lines = [
            f"{'stage':<44}{'RSS MB':>10}{'delta':>10}{'peak':>10}",
            "-" * 74,
        ]
        for label, rss, delta, peak in self.rows:
            lines.append(f"{label:<44}{rss:>10.1f}{delta:>+10.1f}{peak:>10.1f}")
        return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Command-line arguments, defaulting to ``sys.argv``.

    Returns:
        0 when peak RSS is within :data:`TARGET_MB`, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--skip-streamlit",
        action="store_true",
        help="Do not import Streamlit (measures the library stack only)",
    )
    parser.add_argument(
        "--measure-reranker",
        action="store_true",
        default=True,
        help="Estimate the cross-encoder's marginal cost (default: on)",
    )
    parser.add_argument("--no-measure-reranker", dest="measure_reranker", action="store_false")
    parser.add_argument("--json", action="store_true", help="Emit JSON only")
    args = parser.parse_args(argv)

    settings = get_settings()
    stages = Stages()

    if not args.skip_streamlit:
        import streamlit  # noqa: F401

        stages.record("import streamlit")

    import numpy  # noqa: F401

    stages.record("import numpy")

    import onnxruntime  # noqa: F401

    stages.record("import onnxruntime")

    from src.retrieval.store import SearchIndex

    index = SearchIndex.load(settings.index_dir)
    stages.record(f"load index ({len(index)} chunks)")

    from src.retrieval.embedder import get_embedder

    embedder = get_embedder("onnx", cache_dir=settings.model_cache_dir)
    stages.record("load all-MiniLM-L6-v2 (onnx)")

    from src.generation.answer import AnswerEngine
    from src.generation.providers import StubProvider
    from src.retrieval.pipeline import HybridRetriever

    retriever = HybridRetriever(
        index=index,
        embedder=embedder,
        top_k=settings.top_k,
        candidates=settings.candidates,
        rrf_k=settings.rrf_k,
    )
    engine = AnswerEngine(retriever=retriever, provider=StubProvider())
    stages.record("build retriever + answer engine")

    questions = [
        "What are the KYC requirements for a Tier 1 account?",
        "What must be reported to the Commission after a personal data breach?",
        "What is the minimum capital for a payment service bank?",
    ]
    for question in questions:
        engine.answer(question)
    stages.record(f"serve {len(questions)} queries")

    peak_without_reranker = peak_rss_mb()

    reranker_delta = None
    if args.measure_reranker:
        before = current_rss_mb()
        # Same architecture as ms-marco-MiniLM-L-6-v2; see the module docstring.
        second = get_embedder("onnx", cache_dir=settings.model_cache_dir)
        second.encode(["warm the session so its arenas are actually allocated"])
        stages.record("load 2nd MiniLM session (cross-encoder proxy)")
        reranker_delta = current_rss_mb() - before
        del second

    peak = peak_rss_mb()
    verdict = "OK" if peak <= TARGET_MB else "OVER BUDGET"

    payload = {
        "peak_rss_mb": round(peak, 1),
        "peak_rss_mb_without_reranker": round(peak_without_reranker, 1),
        "reranker_marginal_mb": round(reranker_delta, 1) if reranker_delta else None,
        "target_mb": TARGET_MB,
        "hard_limit_mb": HARD_LIMIT_MB,
        "streamlit_included": not args.skip_streamlit,
        "n_chunks": len(index),
        "verdict": verdict,
        "stages": [
            {"stage": label, "rss_mb": round(rss, 1), "delta_mb": round(delta, 1)}
            for label, rss, delta, _ in stages.rows
        ],
    }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0 if peak <= TARGET_MB else 1

    print(stages.render())
    print()
    print("=" * 74)
    print(f"peak RSS, retrieval + generation stack : {peak_without_reranker:7.1f} MB")
    if reranker_delta is not None:
        with_reranker = peak_without_reranker + reranker_delta
        print(f"cross-encoder marginal cost (measured) : {reranker_delta:+7.1f} MB")
        print(f"peak RSS with reranking enabled        : {with_reranker:7.1f} MB")
    print(f"target (leaves request headroom)       : {TARGET_MB:7.1f} MB")
    print(f"hard limit (HF Spaces free tier)       : {HARD_LIMIT_MB:7.1f} MB")
    print(f"verdict                                : {verdict}")
    print("=" * 74)
    if not args.skip_streamlit:
        print("Streamlit is included in these numbers, matching the deployed process shape.")
    return 0 if peak <= TARGET_MB else 1


if __name__ == "__main__":
    raise SystemExit(main())
