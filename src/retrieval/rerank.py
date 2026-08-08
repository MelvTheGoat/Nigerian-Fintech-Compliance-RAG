"""Optional cross-encoder reranking, off by default.

A cross-encoder scores the (query, passage) pair jointly instead of comparing
two independently-computed vectors, and it reliably beats a bi-encoder at
ordering a candidate list. It is not enabled by default here because of
constraint, not taste: see the measured numbers in ``scripts/check_memory.py``
and the README. Reranking is a local/large-instance feature, gated on
``ENABLE_RERANKER``.

The implementation runs ONNX, like the bi-encoder, so enabling it does not drag
torch into the image. It needs an ONNX export of the cross-encoder in
``MODEL_CACHE_DIR/<model-name>``; when that is absent the reranker reports
itself unavailable and the pipeline silently keeps the RRF ordering rather than
failing a user's question.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_REQUIRED_FILES = ("model.onnx", "tokenizer.json")


class CrossEncoderReranker:
    """ONNX cross-encoder that rescores (query, passage) pairs.

    Attributes:
        model_dir: Directory holding ``model.onnx`` and ``tokenizer.json``.
        max_tokens: Truncation length for the concatenated pair.
    """

    def __init__(self, model_dir: Path, max_tokens: int = 256, num_threads: int = 1) -> None:
        """Load the cross-encoder.

        Args:
            model_dir: Directory containing the ONNX export.
            max_tokens: Truncation length for the query/passage pair.
            num_threads: onnxruntime intra-op threads.

        Raises:
            FileNotFoundError: If the ONNX export is not present.
        """
        import onnxruntime as ort
        from tokenizers import Tokenizer

        missing = [name for name in _REQUIRED_FILES if not (model_dir / name).exists()]
        if missing:
            raise FileNotFoundError(
                f"cross-encoder export incomplete in {model_dir}: missing {', '.join(missing)}"
            )
        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(
            str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._input_names = {i.name for i in self._session.get_inputs()}
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=max_tokens)
        self._tokenizer.enable_padding()
        self.model_dir = model_dir
        self.max_tokens = max_tokens

    def score(self, query: str, passages: list[str], batch_size: int = 8) -> list[float]:
        """Score each passage against the query.

        Args:
            query: User question.
            passages: Candidate passage texts.
            batch_size: Pairs per forward pass.

        Returns:
            One relevance score per passage, higher is better.
        """
        if not passages:
            return []
        scores: list[float] = []
        for start in range(0, len(passages), batch_size):
            batch = passages[start : start + batch_size]
            encoded = self._tokenizer.encode_batch([(query, p) for p in batch])
            input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
            attention = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            feed: dict[str, np.ndarray] = {"input_ids": input_ids, "attention_mask": attention}
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.array([e.type_ids for e in encoded], dtype=np.int64)
            logits = self._session.run(None, feed)[0]
            flat = logits.reshape(logits.shape[0], -1)
            # Single-logit regression head (ms-marco style) vs 2-class head.
            column = flat[:, 0] if flat.shape[1] == 1 else flat[:, -1]
            scores.extend(float(v) for v in column)
        return scores


def load_reranker(
    enabled: bool,
    model_name: str,
    cache_dir: Path,
) -> CrossEncoderReranker | None:
    """Load the reranker if it is both enabled and available.

    Args:
        enabled: Value of the ``ENABLE_RERANKER`` flag.
        model_name: Model identifier, e.g. ``cross-encoder/ms-marco-MiniLM-L-6-v2``.
            Only the final path component is used to locate the export.
        cache_dir: Model cache root.

    Returns:
        A loaded reranker, or ``None`` when disabled or unavailable. Returning
        ``None`` is not an error: retrieval degrades to plain RRF.
    """
    if not enabled:
        return None
    model_dir = cache_dir / model_name.split("/")[-1]
    try:
        reranker = CrossEncoderReranker(model_dir)
    except Exception as exc:
        logger.warning(
            "ENABLE_RERANKER is set but the cross-encoder could not be loaded (%s); "
            "continuing with RRF ordering only",
            exc,
        )
        return None
    logger.info("cross-encoder reranking enabled from %s", model_dir)
    return reranker
