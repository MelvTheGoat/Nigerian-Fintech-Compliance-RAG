"""Sentence embedding backends.

Production uses **all-MiniLM-L6-v2 run through onnxruntime**, not
sentence-transformers. The model is identical; the runtime is not. Importing
torch costs roughly 350-450MB of resident memory before a single vector is
computed, which on a 2GB box is most of the budget spent on a dependency we
only use for a 22.7M-parameter forward pass. onnxruntime loads the same weights
in a fraction of that (measured numbers are in the README).

A second, dependency-free :class:`HashingEmbedder` exists so that tests, CI and
the evaluation harness can run with no network access and no model download. It
is genuinely worse at retrieval and is never the default outside tests.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from src.config import EMBEDDING_DIM, EMBEDDING_MAX_TOKENS, EMBEDDING_MODEL_NAME

logger = logging.getLogger(__name__)

# Public mirror of the official all-MiniLM-L6-v2 ONNX export (fp32, 90MB).
# Overridable so an air-gapped deployment can point at its own artifact store.
DEFAULT_ONNX_URL = os.environ.get(
    "EMBEDDING_ONNX_URL",
    "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz",
)

_REQUIRED_FILES = ("model.onnx", "tokenizer.json")


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns text into unit-norm vectors."""

    #: Stable identifier recorded in the index so a mismatch can be detected.
    embedder_id: str
    #: Output dimensionality.
    dim: int

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Embed ``texts`` into an ``(n, dim)`` float32 array of unit vectors."""
        ...


def _download_onnx_bundle(target_dir: Path, url: str = DEFAULT_ONNX_URL) -> None:
    """Download and unpack the ONNX model bundle into ``target_dir``.

    Args:
        target_dir: Directory that will contain ``model.onnx`` and tokenizer files.
        url: Tarball URL.

    Raises:
        RuntimeError: If the download or extraction fails.
    """
    import httpx

    logger.info("downloading embedding model from %s", url)
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "onnx.tar.gz"
            with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as response:
                response.raise_for_status()
                with archive.open("wb") as handle:
                    for block in response.iter_bytes(chunk_size=1 << 20):
                        handle.write(block)
            extract_dir = Path(tmp) / "extracted"
            with tarfile.open(archive, "r:gz") as tar:
                # Guard against path traversal in an archive we do not control.
                for member in tar.getmembers():
                    resolved = (extract_dir / member.name).resolve()
                    if not str(resolved).startswith(str(extract_dir.resolve())):
                        raise RuntimeError(f"unsafe path in archive: {member.name}")
                tar.extractall(extract_dir)  # noqa: S202 - members validated above
            for source in extract_dir.rglob("*"):
                if source.is_file():
                    shutil.copy2(source, target_dir / source.name)
    except Exception as exc:  # pragma: no cover - network dependent
        raise RuntimeError(
            f"could not download the embedding model from {url}: {exc}. "
            "Download it manually and point MODEL_CACHE_DIR at the directory."
        ) from exc


def ensure_model_files(cache_dir: Path, url: str = DEFAULT_ONNX_URL) -> Path:
    """Return a directory holding the ONNX model, downloading it if needed.

    Args:
        cache_dir: Root cache directory (``MODEL_CACHE_DIR``).
        url: Tarball URL used when the model is absent.

    Returns:
        Directory containing ``model.onnx`` and ``tokenizer.json``.
    """
    model_dir = cache_dir / EMBEDDING_MODEL_NAME
    if all((model_dir / name).exists() for name in _REQUIRED_FILES):
        return model_dir
    _download_onnx_bundle(model_dir, url=url)
    missing = [name for name in _REQUIRED_FILES if not (model_dir / name).exists()]
    if missing:
        raise RuntimeError(f"model bundle is missing {missing} in {model_dir}")
    return model_dir


class OnnxEmbedder:
    """all-MiniLM-L6-v2 bi-encoder running on onnxruntime.

    Attributes:
        embedder_id: ``"onnx:all-MiniLM-L6-v2"``.
        dim: 384.
    """

    embedder_id = f"onnx:{EMBEDDING_MODEL_NAME}"
    dim = EMBEDDING_DIM

    def __init__(
        self,
        cache_dir: Path,
        max_tokens: int = EMBEDDING_MAX_TOKENS,
        num_threads: int = 1,
    ) -> None:
        """Load the model, downloading it on first use.

        Args:
            cache_dir: Where model weights are cached.
            max_tokens: Truncation length. 256 covers a 1200-character chunk.
            num_threads: onnxruntime intra-op threads. One thread is the right
                default on a 2-vCPU Space: extra threads add arenas and memory
                for no throughput gain at batch size 1.
        """
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = ensure_model_files(cache_dir)
        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        # Sequential execution keeps onnxruntime from allocating a second arena.
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(
            str(model_dir / "model.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {i.name for i in self._session.get_inputs()}
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=max_tokens)
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.max_tokens = max_tokens

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Embed texts with mean pooling over the last hidden state.

        Args:
            texts: Input strings.
            batch_size: Batch size. Small batches keep peak RSS flat, which
                matters more than throughput on the free tier.

        Returns:
            ``(len(texts), 384)`` float32 array of L2-normalised vectors.
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        outputs: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = [t if t.strip() else " " for t in texts[start : start + batch_size]]
            encoded = self._tokenizer.encode_batch(batch)
            input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
            attention = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            feed: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attention,
            }
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.zeros_like(input_ids)
            hidden = self._session.run(None, feed)[0]

            mask = attention[..., None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
            outputs.append(pooled.astype(np.float32))

        matrix = np.vstack(outputs)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return (matrix / np.clip(norms, 1e-12, None)).astype(np.float32)


class HashingEmbedder:
    """Deterministic, download-free embedder for tests and offline evaluation.

    Hashes word unigrams, word bigrams and character 4-grams into a fixed
    signed feature space with sublinear term weighting. It has no semantic
    generalisation whatsoever - it is lexical overlap wearing a vector costume -
    so treat any evaluation number produced with it as a *floor*, not as a
    prediction of MiniLM's behaviour.

    Attributes:
        embedder_id: ``"hashing:v1"``.
        dim: Output dimensionality, 384 by default to match MiniLM.
    """

    embedder_id = "hashing:v1"

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        """Initialise the embedder.

        Args:
            dim: Output dimensionality.
        """
        self.dim = dim

    @staticmethod
    def _tokens(text: str) -> list[str]:
        """Extract the hashed feature vocabulary for one string."""
        lowered = "".join(ch if ch.isalnum() else " " for ch in text.lower())
        words = lowered.split()
        features = list(words)
        features += [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
        compact = " ".join(words)
        features += [compact[i : i + 4] for i in range(0, max(len(compact) - 3, 0))]
        return features

    def _hash(self, feature: str) -> tuple[int, float]:
        """Map a feature to a bucket index and a sign."""
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        return value % self.dim, 1.0 if (value >> 63) & 1 else -1.0

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Embed texts into unit-norm hashed feature vectors.

        Args:
            texts: Input strings.
            batch_size: Ignored; present to satisfy the :class:`Embedder` protocol.

        Returns:
            ``(len(texts), dim)`` float32 array of L2-normalised vectors.
        """
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts: dict[str, int] = {}
            for feature in self._tokens(text):
                counts[feature] = counts.get(feature, 0) + 1
            for feature, count in counts.items():
                bucket, sign = self._hash(feature)
                matrix[row, bucket] += sign * (1.0 + np.log(count))
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return (matrix / np.clip(norms, 1e-12, None)).astype(np.float32)


def get_embedder(kind: str = "onnx", cache_dir: Path | None = None) -> Embedder:
    """Construct an embedder by name.

    Args:
        kind: ``"onnx"`` for production MiniLM, ``"hashing"`` for the offline
            fallback.
        cache_dir: Model cache directory, required for ``"onnx"``.

    Returns:
        An object satisfying the :class:`Embedder` protocol.

    Raises:
        ValueError: If ``kind`` is unknown or ``cache_dir`` is missing.
    """
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "onnx":
        if cache_dir is None:
            raise ValueError("cache_dir is required for the onnx embedder")
        return OnnxEmbedder(cache_dir=cache_dir)
    raise ValueError(f"unknown embedder kind: {kind!r}")
