#!/usr/bin/env python3
"""Export the cross-encoder reranker to ONNX so it can be enabled.

Reranking is off by default, but **not because of memory**:
``scripts/check_memory.py`` measures its marginal cost at roughly 140MB on top
of a ~235MB baseline, which fits the 2GB free tier comfortably. It is off
because the repository does not ship the cross-encoder weights, and a Space
should not download a second model on a cold start unless you have decided you
want it.

Run this once on a machine with network access to Hugging Face, then set
``ENABLE_RERANKER=1``. It needs ``transformers``, ``torch`` and ``optimum``,
which are development-only dependencies — none of them end up on the Space,
because the exported artifact runs on onnxruntime like the bi-encoder.

Usage::

    pip install "optimum[exporters]" transformers torch --extra-index-url \\
        https://download.pytorch.org/whl/cpu
    python scripts/export_reranker.py
    ENABLE_RERANKER=1 streamlit run app.py
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings  # noqa: E402

logger = logging.getLogger("export_reranker")

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def export(model_name: str, output_dir: Path) -> Path:
    """Export a sequence-classification cross-encoder to ONNX.

    Args:
        model_name: Hugging Face model id.
        output_dir: Directory to write ``model.onnx`` and tokenizer files into.

    Returns:
        The output directory.

    Raises:
        SystemExit: If the export dependencies are not installed.
    """
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "missing export dependencies. Install them with:\n"
            '  pip install "optimum[exporters]" transformers torch '
            "--extra-index-url https://download.pytorch.org/whl/cpu\n"
            f"(original error: {exc})"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("exporting %s -> %s", model_name, output_dir)

    model = ORTModelForSequenceClassification.from_pretrained(model_name, export=True)
    model.save_pretrained(output_dir)
    AutoTokenizer.from_pretrained(model_name).save_pretrained(output_dir)

    # optimum names the graph model.onnx already, but older versions emit a
    # different filename; normalise so src/retrieval/rerank.py finds it.
    if not (output_dir / "model.onnx").exists():
        candidates = sorted(output_dir.glob("*.onnx"))
        if not candidates:
            raise SystemExit(f"export produced no .onnx file in {output_dir}")
        shutil.move(str(candidates[0]), str(output_dir / "model.onnx"))

    return output_dir


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Command-line arguments, defaulting to ``sys.argv``.

    Returns:
        Process exit code.
    """
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=settings.reranker_model or DEFAULT_MODEL)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: MODEL_CACHE_DIR/<model basename>)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    output = args.output or settings.model_cache_dir / args.model.split("/")[-1]
    export(args.model, output)

    size_mb = sum(f.stat().st_size for f in output.glob("*")) / (1024 * 1024)
    print()
    print(f"exported to {output} ({size_mb:.0f} MB on disk)")
    print("enable it with:  ENABLE_RERANKER=1")
    print("then re-measure: python scripts/check_memory.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
