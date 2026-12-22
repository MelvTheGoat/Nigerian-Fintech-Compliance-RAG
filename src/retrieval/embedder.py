"""Sentence embedding backends.

Production uses ``BAAI/bge-base-en-v1.5`` (768 dimensions) through fastembed,
which runs the ONNX export on onnxruntime: the quality of a full
sentence-transformers stack without PyTorch in the image. Any model fastembed
supports can be swapped in with ``EMBEDDING_MODEL``; the index records which
model produced each vector, and a change triggers re-embedding on the next sync.

:class:`HashingEmbedder` is a dependency-free stand-in for tests and CI.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

#: BGE v1.5 retrieves best when the *query* (not the passage) carries this prefix.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns text into unit-norm vectors."""

    #: Stable identifier stored with every vector so a model change is detectable.
    embedder_id: str
    #: Output dimensionality.
    dim: int

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """Embed passages into an ``(n, dim)`` float32 array of unit vectors."""
        ...

    def encode_query(self, text: str) -> np.ndarray:
        """Embed one search query into a ``(dim,)`` unit vector."""
        ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.clip(norms, 1e-12, None)).astype(np.float32)


class FastEmbedEmbedder:
    """Any fastembed text model; BGE by default."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        cache_dir: Path | None = None,
        threads: int | None = None,
        batch_size: int = 32,
    ) -> None:
        """Load (and on first use, download) the model.

        Args:
            model_name: fastembed model id.
            cache_dir: Where weights are cached.
            threads: onnxruntime threads; ``None`` lets it use every core.
            batch_size: Passages per forward pass.
        """
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.embedder_id = embedder_id_for("fastembed", model_name)
        self.batch_size = batch_size
        self._model = TextEmbedding(
            model_name=model_name,
            cache_dir=str(cache_dir) if cache_dir else None,
            threads=threads or None,
        )
        self.dim = int(self._model.embedding_size)
        self._query_prefix = BGE_QUERY_INSTRUCTION if "bge" in model_name.lower() else ""

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """Embed passages."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = list(self._model.embed(texts, batch_size=self.batch_size))
        return _normalise(np.vstack(vectors).astype(np.float32))

    def encode_query(self, text: str) -> np.ndarray:
        """Embed a search query (with the model's query instruction)."""
        vector = next(iter(self._model.embed([self._query_prefix + text], batch_size=1)))
        return _normalise(np.asarray(vector, dtype=np.float32)[None, :])[0]


class CompactEmbedder:
    """The BGE model with 8-bit weights, for servers with little memory.

    Made by :mod:`src.retrieval.compress`. It embeds questions closely enough to
    the full model to search the full model's vectors (cosine 0.98), so it
    carries the same id. It runs without fastembed.
    """

    def __init__(self, folder: Path, model_name: str, threads: int | None = None) -> None:
        """Load ``model.onnx`` and ``tokenizer.json`` from ``folder``."""
        import onnxruntime
        from tokenizers import Tokenizer

        options = onnxruntime.SessionOptions()
        options.enable_cpu_mem_arena = False  # give memory back after each question
        options.intra_op_num_threads = threads or 1
        self._session = onnxruntime.InferenceSession(
            str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.enable_truncation(512)
        self._tokenizer.no_padding()
        self.embedder_id = embedder_id_for("compact", model_name)
        self.dim = 768

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """Embed texts one at a time."""
        rows = []
        for text in texts:
            encoded = self._tokenizer.encode(text)
            outputs = self._session.run(
                None,
                {
                    "input_ids": np.array([encoded.ids], dtype=np.int64),
                    "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
                    "token_type_ids": np.array([encoded.type_ids], dtype=np.int64),
                },
            )
            rows.append(np.asarray(outputs[0])[0, 0])
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(np.vstack(rows).astype(np.float32))

    def encode_query(self, text: str) -> np.ndarray:
        """Embed a search query (with the model's query instruction)."""
        return self.encode_documents([BGE_QUERY_INSTRUCTION + text])[0]


class HashingEmbedder:
    """Deterministic, download-free embedder for tests and offline evaluation.

    Hashes word unigrams, bigrams and character 4-grams into a signed feature
    space. It has no semantic generalisation at all, so numbers produced with
    it are a floor, never a prediction of the real model.
    """

    embedder_id = "hashing:v1"

    def __init__(self, dim: int = 384) -> None:
        """Initialise the embedder.

        Args:
            dim: Output dimensionality.
        """
        self.dim = dim

    @staticmethod
    def _features(text: str) -> list[str]:
        lowered = "".join(ch if ch.isalnum() else " " for ch in text.lower())
        words = lowered.split()
        features = list(words)
        features += [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
        compact = " ".join(words)
        features += [compact[i : i + 4] for i in range(0, max(len(compact) - 3, 0))]
        return features

    def _hash(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        return value % self.dim, 1.0 if (value >> 63) & 1 else -1.0

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """Embed texts into unit-norm hashed feature vectors."""
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts: dict[str, int] = {}
            for feature in self._features(text):
                counts[feature] = counts.get(feature, 0) + 1
            for feature, count in counts.items():
                bucket, sign = self._hash(feature)
                matrix[row, bucket] += sign * (1.0 + np.log(count))
        return _normalise(matrix)

    def encode_query(self, text: str) -> np.ndarray:
        """Embed a query exactly like a document."""
        return self.encode_documents([text])[0]


def embedder_id_for(backend: str, model_name: str) -> str:
    """The id stored with vectors from this backend and model, without loading it."""
    # The compact model searches the vectors of the full one.
    return HashingEmbedder.embedder_id if backend == "hashing" else f"fastembed:{model_name}"


def build_embedder(
    backend: str,
    model_name: str,
    cache_dir: Path | None = None,
    threads: int = 0,
    batch_size: int = 32,
    compact_dir: Path | None = None,
) -> Embedder:
    """Construct an embedder by backend name.

    Args:
        backend: ``fastembed`` (production), ``compact`` (little memory) or
            ``hashing`` (tests/offline).
        model_name: Model id for ``fastembed``.
        cache_dir: Model cache directory.
        threads: onnxruntime threads, 0 for all cores.
        batch_size: Passages per forward pass.
        compact_dir: Folder of the ``compact`` model.

    Returns:
        An object satisfying :class:`Embedder`.

    Raises:
        ValueError: If ``backend`` is unknown.
    """
    if backend == "hashing":
        return HashingEmbedder()
    if backend == "compact":
        return CompactEmbedder(compact_dir or Path(), model_name, threads=threads or None)
    if backend == "fastembed":
        return FastEmbedEmbedder(
            model_name=model_name,
            cache_dir=cache_dir,
            threads=threads or None,
            batch_size=batch_size,
        )
    raise ValueError(f"unknown embedding backend: {backend!r}")
