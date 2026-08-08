#!/usr/bin/env python3
"""Build the persisted search index. Runs on your machine, never on the Space.

The Space loads ``index/`` at startup and never builds it: embedding a corpus
takes minutes and the platform's boot timeout is short, so a Space that indexes
on boot fails to start. Commit the output of this script.

Usage::

    python scripts/build_index.py                          # data/corpus -> index/
    python scripts/build_index.py --corpus /path/to/pdfs    # swap the corpus
    python scripts/build_index.py --strategy fixed          # baseline chunker
    python scripts/build_index.py --embedder hashing        # offline, for tests
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings  # noqa: E402
from src.ingest.chunking import (  # noqa: E402
    CHUNKING_STRATEGIES,
    DEFAULT_MAX_CHARS,
    DEFAULT_MIN_CHARS,
    DEFAULT_OVERLAP_CHARS,
    DEFAULT_STRATEGY,
    chunk_document,
)
from src.ingest.extract import load_corpus  # noqa: E402
from src.ingest.schema import Chunk  # noqa: E402
from src.retrieval.bm25 import BM25Index  # noqa: E402
from src.retrieval.embedder import get_embedder  # noqa: E402
from src.retrieval.store import IndexManifest, SearchIndex  # noqa: E402

logger = logging.getLogger("build_index")


def build(
    corpus_dir: Path,
    index_dir: Path,
    strategy: str = DEFAULT_STRATEGY,
    embedder_kind: str = "onnx",
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
    batch_size: int = 16,
    model_cache_dir: Path | None = None,
) -> SearchIndex:
    """Parse, chunk, embed and persist a corpus.

    Args:
        corpus_dir: Directory of source documents.
        index_dir: Destination directory for the index.
        strategy: Chunking strategy name.
        embedder_kind: ``onnx`` (production) or ``hashing`` (offline).
        max_chars: Chunk size ceiling.
        overlap_chars: Overlap between split pieces.
        min_chars: Minimum useful chunk size.
        batch_size: Embedding batch size.
        model_cache_dir: Where model weights are cached.

    Returns:
        The built index, already written to ``index_dir``.

    Raises:
        ValueError: If the corpus yields no chunks.
    """
    started = time.time()
    documents = load_corpus(corpus_dir)
    if not documents:
        raise ValueError(f"no supported documents found in {corpus_dir}")

    logger.info("parsed %d document(s) from %s", len(documents), corpus_dir)

    chunks: list[Chunk] = []
    for document in documents:
        doc_chunks = chunk_document(
            document,
            strategy,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
            min_chars=min_chars,
        )
        logger.info(
            "  %-42s %3d sections -> %3d chunks (%d pages)",
            document.doc_id,
            len(document.sections),
            len(doc_chunks),
            document.n_pages,
        )
        chunks.extend(doc_chunks)

    if not chunks:
        raise ValueError("chunking produced no chunks; check the corpus and strategy")

    embedder = get_embedder(embedder_kind, cache_dir=model_cache_dir)
    logger.info("embedding %d chunks with %s", len(chunks), embedder.embedder_id)
    embed_started = time.time()
    # The enriched text (title + section + body) is what gets embedded, so a
    # clause is retrievable by its topic and not only by its own wording.
    vectors = embedder.encode([c.embedding_text for c in chunks], batch_size=batch_size)
    logger.info("embedded in %.1fs", time.time() - embed_started)

    bm25 = BM25Index().fit([c.embedding_text for c in chunks])

    manifest = IndexManifest(
        built_at=IndexManifest.now(),
        embedder_id=embedder.embedder_id,
        embedding_dim=int(vectors.shape[1]),
        chunking_strategy=strategy,
        chunk_max_chars=max_chars,
        chunk_overlap_chars=overlap_chars,
        n_chunks=len(chunks),
        n_documents=len(documents),
        documents=[
            {
                "doc_id": d.doc_id,
                "title": d.title,
                "issuer": d.issuer,
                "doc_type": d.doc_type,
                "effective_date": d.effective_date,
                "source_url": d.source_url,
                "authoritative": d.authoritative,
                "n_pages": d.n_pages,
                "n_sections": len(d.sections),
                "n_chunks": sum(1 for c in chunks if c.doc_id == d.doc_id),
            }
            for d in documents
        ],
        corpus_dir=str(corpus_dir),
        authoritative_corpus=all(d.authoritative for d in documents),
    )

    index = SearchIndex(chunks=chunks, vectors=vectors, bm25=bm25, manifest=manifest)
    index.save(index_dir)
    logger.info("wrote index to %s in %.1fs total", index_dir, time.time() - started)
    return index


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Command-line arguments, defaulting to ``sys.argv``.

    Returns:
        Process exit code.
    """
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--corpus", type=Path, default=settings.corpus_dir)
    parser.add_argument("--index", type=Path, default=settings.index_dir)
    parser.add_argument("--strategy", choices=sorted(CHUNKING_STRATEGIES), default=DEFAULT_STRATEGY)
    parser.add_argument(
        "--embedder",
        choices=["onnx", "hashing"],
        default="onnx",
        help="onnx = all-MiniLM-L6-v2 (production); hashing = offline fallback",
    )
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP_CHARS)
    parser.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        index = build(
            corpus_dir=args.corpus,
            index_dir=args.index,
            strategy=args.strategy,
            embedder_kind=args.embedder,
            max_chars=args.max_chars,
            overlap_chars=args.overlap,
            min_chars=args.min_chars,
            batch_size=args.batch_size,
            model_cache_dir=settings.model_cache_dir,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1

    manifest = index.manifest
    print()
    print("=" * 68)
    print(f"index written to      {args.index}")
    print(f"documents             {manifest.n_documents}")
    print(f"chunks                {manifest.n_chunks}")
    print(f"embedder              {manifest.embedder_id} ({manifest.embedding_dim}d)")
    print(
        f"chunking              {manifest.chunking_strategy} "
        f"(max {manifest.chunk_max_chars} chars, overlap {manifest.chunk_overlap_chars})"
    )
    print(f"authoritative corpus  {manifest.authoritative_corpus}")
    if not manifest.authoritative_corpus:
        non_auth = [d["doc_id"] for d in manifest.documents if not d["authoritative"]]
        print(f"  ⚠ non-authoritative sample documents: {', '.join(non_auth)}")
        print("  ⚠ see MANUAL_SOURCES.md to replace them with real regulator PDFs")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
