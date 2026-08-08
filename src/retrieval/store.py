"""On-disk search index: chunk metadata, dense vectors and the BM25 index.

The index is built offline by ``scripts/build_index.py`` and **committed**. The
app only ever loads it. Building at startup would download the corpus, run the
embedder over every chunk and blow through the Space's boot timeout, so the
loader here is deliberately dumb: read three files, done.

The dense side is a plain float32 matrix searched by brute force. With a few
thousand chunks a matrix multiply against 384 dimensions takes single-digit
milliseconds and costs ``4 * 384 * n_chunks`` bytes - about 6MB for 4,000
chunks. An ANN index (FAISS, hnswlib) would add a dependency, a build artifact
and a recall/latency trade-off to buy back time we are not spending.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.ingest.schema import Chunk
from src.retrieval.bm25 import BM25Index

CHUNKS_FILE = "chunks.jsonl"
VECTORS_FILE = "vectors.npy"
BM25_FILE = "bm25.json"
MANIFEST_FILE = "manifest.json"


@dataclass
class IndexManifest:
    """Provenance for a built index, surfaced in the UI's "how this works" panel.

    Attributes:
        built_at: ISO-8601 UTC timestamp of the build.
        embedder_id: Which embedder produced the vectors.
        embedding_dim: Vector dimensionality.
        chunking_strategy: Strategy name used at build time.
        chunk_max_chars: Chunk size ceiling used at build time.
        chunk_overlap_chars: Overlap used at build time.
        n_chunks: Number of indexed chunks.
        n_documents: Number of source documents.
        documents: Per-document summary for display.
        corpus_dir: Corpus directory the build read from.
        authoritative_corpus: True only when every document is a real
            regulator publication rather than the shipped sample text.
    """

    built_at: str
    embedder_id: str
    embedding_dim: int
    chunking_strategy: str
    chunk_max_chars: int
    chunk_overlap_chars: int
    n_chunks: int
    n_documents: int
    documents: list[dict[str, Any]]
    corpus_dir: str
    authoritative_corpus: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialise the manifest."""
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> IndexManifest:
        """Rebuild a manifest, tolerating fields added in later versions."""
        known = {k: payload[k] for k in cls.__dataclass_fields__ if k in payload}
        known.setdefault("authoritative_corpus", False)
        known.setdefault("documents", [])
        return cls(**known)

    @staticmethod
    def now() -> str:
        """Current UTC timestamp in ISO-8601."""
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class SearchIndex:
    """Chunks + dense vectors + BM25, persisted to and loaded from a directory.

    Attributes:
        chunks: Indexed chunks in vector-row order.
        vectors: ``(n_chunks, dim)`` float32 matrix of unit vectors.
        bm25: Sparse index over the same chunks, same ordering.
        manifest: Build provenance.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        vectors: np.ndarray,
        bm25: BM25Index,
        manifest: IndexManifest,
    ) -> None:
        """Bind the three index components together.

        Args:
            chunks: Indexed chunks.
            vectors: Unit-norm embedding matrix aligned with ``chunks``.
            bm25: Sparse index aligned with ``chunks``.
            manifest: Build provenance.

        Raises:
            ValueError: If the components disagree on length.
        """
        if len(chunks) != vectors.shape[0]:
            raise ValueError(
                f"index is inconsistent: {len(chunks)} chunks but {vectors.shape[0]} vectors"
            )
        self.chunks = chunks
        self.vectors = vectors
        self.bm25 = bm25
        self.manifest = manifest

    def __len__(self) -> int:
        """Number of indexed chunks."""
        return len(self.chunks)

    def dense_search(self, query_vector: np.ndarray, top_k: int = 30) -> list[tuple[int, float]]:
        """Exact cosine search over the dense matrix.

        Args:
            query_vector: ``(dim,)`` unit-norm query embedding.
            top_k: Number of results to return.

        Returns:
            ``(chunk_index, cosine_similarity)`` pairs, best first.
        """
        if len(self.chunks) == 0:
            return []
        # Vectors are already L2-normalised, so a dot product is the cosine.
        scores = self.vectors @ query_vector.astype(np.float32)
        top_k = min(top_k, scores.shape[0])
        # argpartition avoids a full sort of the whole collection.
        candidate_idx = np.argpartition(-scores, top_k - 1)[:top_k]
        ordered = candidate_idx[np.argsort(-scores[candidate_idx])]
        return [(int(i), float(scores[i])) for i in ordered]

    def save(self, index_dir: Path) -> None:
        """Persist the index to ``index_dir``.

        Args:
            index_dir: Destination directory, created if absent.
        """
        index_dir.mkdir(parents=True, exist_ok=True)
        with (index_dir / CHUNKS_FILE).open("w", encoding="utf-8") as handle:
            for chunk in self.chunks:
                handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        np.save(index_dir / VECTORS_FILE, self.vectors.astype(np.float32))
        (index_dir / BM25_FILE).write_text(
            json.dumps(self.bm25.to_dict(), ensure_ascii=False), encoding="utf-8"
        )
        (index_dir / MANIFEST_FILE).write_text(
            json.dumps(self.manifest.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, index_dir: Path) -> SearchIndex:
        """Load a previously built index.

        Args:
            index_dir: Directory written by :meth:`save`.

        Returns:
            The loaded index.

        Raises:
            FileNotFoundError: If the directory or any component is missing.
                The message names ``scripts/build_index.py`` because that is
                always the fix.
        """
        required = [CHUNKS_FILE, VECTORS_FILE, BM25_FILE, MANIFEST_FILE]
        missing = [name for name in required if not (index_dir / name).exists()]
        if missing:
            raise FileNotFoundError(
                f"index at {index_dir} is missing {', '.join(missing)}. "
                "Build it first: python scripts/build_index.py"
            )

        chunks: list[Chunk] = []
        with (index_dir / CHUNKS_FILE).open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    chunks.append(Chunk.from_dict(json.loads(line)))

        vectors = np.load(index_dir / VECTORS_FILE).astype(np.float32)
        bm25 = BM25Index.from_dict(json.loads((index_dir / BM25_FILE).read_text(encoding="utf-8")))
        manifest = IndexManifest.from_dict(
            json.loads((index_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
        )
        return cls(chunks=chunks, vectors=vectors, bm25=bm25, manifest=manifest)
