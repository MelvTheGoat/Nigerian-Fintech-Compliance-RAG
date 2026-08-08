"""Shared fixtures.

Every fixture here is hermetic: no network, no model download, no API key. The
fixture corpus is tiny and synthetic so that assertions can be exact, and the
:class:`HashingEmbedder` stands in for MiniLM so tests never touch the network.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingest.chunking import chunk_document  # noqa: E402
from src.ingest.extract import load_corpus  # noqa: E402
from src.ingest.schema import Chunk, ParsedDocument, Section  # noqa: E402
from src.retrieval.bm25 import BM25Index  # noqa: E402
from src.retrieval.embedder import HashingEmbedder  # noqa: E402
from src.retrieval.pipeline import HybridRetriever  # noqa: E402
from src.retrieval.store import IndexManifest, SearchIndex  # noqa: E402

FIXTURE_DOC_A = """---
doc_id: test-act
title: Test Data Act 2024
issuer: Test Regulator
doc_type: act
effective_date: "2024-01-01"
source_url: https://example.invalid/test-act.pdf
authoritative: true
---

# TEST DATA ACT 2024

## 1. Short title

This Act may be cited as the Test Data Act 2024.

## 12. Breach notification

Where a personal data breach occurs, the controller shall notify the Regulator
within 48 hours of becoming aware of the breach. The notification shall describe
the categories of data subjects affected and the remedial measures taken.

## 20. Penalties

A controller that contravenes section 12 is liable to a fine of the greater of
N5,000,000 and 1% of annual turnover.
"""

FIXTURE_DOC_B = """---
doc_id: test-circular
title: Test Account Tiers Circular
issuer: Test Central Bank
doc_type: circular
effective_date: "2023-06-01"
authoritative: true
---

# TEST ACCOUNT TIERS CIRCULAR

## 3. Tier 1 accounts

A Tier 1 account has a maximum single deposit of N20,000 and a maximum cumulative
balance of N100,000. No identity document is required at account opening.

## 4. Tier 2 accounts

A Tier 2 account has a maximum single deposit of N40,000 and requires a verified
means of identification.
"""


@pytest.fixture
def corpus_dir(tmp_path: Path) -> Path:
    """Create a two-document fixture corpus on disk.

    Args:
        tmp_path: pytest temporary directory.

    Returns:
        Path to the corpus directory.
    """
    directory = tmp_path / "corpus"
    directory.mkdir()
    (directory / "test_act.md").write_text(FIXTURE_DOC_A, encoding="utf-8")
    (directory / "test_circular.md").write_text(FIXTURE_DOC_B, encoding="utf-8")
    return directory


@pytest.fixture
def documents(corpus_dir: Path) -> list[ParsedDocument]:
    """Parse the fixture corpus.

    Args:
        corpus_dir: Fixture corpus directory.

    Returns:
        Parsed documents.
    """
    return load_corpus(corpus_dir)


@pytest.fixture
def chunks(documents: list[ParsedDocument]) -> list[Chunk]:
    """Chunk the fixture corpus with the default strategy.

    Args:
        documents: Parsed fixture documents.

    Returns:
        All chunks across documents.
    """
    result: list[Chunk] = []
    for document in documents:
        result.extend(chunk_document(document))
    return result


@pytest.fixture
def embedder() -> HashingEmbedder:
    """Return the offline embedder used throughout the tests."""
    return HashingEmbedder()


@pytest.fixture
def search_index(chunks: list[Chunk], embedder: HashingEmbedder) -> SearchIndex:
    """Build an in-memory search index over the fixture corpus.

    Args:
        chunks: Fixture chunks.
        embedder: Offline embedder.

    Returns:
        A ready-to-query index.
    """
    texts = [c.embedding_text for c in chunks]
    vectors = embedder.encode(texts)
    manifest = IndexManifest(
        built_at=IndexManifest.now(),
        embedder_id=embedder.embedder_id,
        embedding_dim=embedder.dim,
        chunking_strategy="section",
        chunk_max_chars=1200,
        chunk_overlap_chars=180,
        n_chunks=len(chunks),
        n_documents=len({c.doc_id for c in chunks}),
        documents=[],
        corpus_dir="fixture",
        authoritative_corpus=True,
    )
    return SearchIndex(
        chunks=chunks,
        vectors=vectors,
        bm25=BM25Index().fit(texts),
        manifest=manifest,
    )


@pytest.fixture
def retriever(search_index: SearchIndex, embedder: HashingEmbedder) -> HybridRetriever:
    """Build a retriever over the fixture index.

    Args:
        search_index: Fixture index.
        embedder: Offline embedder, matching the one that built the index.

    Returns:
        The retriever.
    """
    return HybridRetriever(index=search_index, embedder=embedder, top_k=3, candidates=10)


@pytest.fixture
def sample_section() -> Section:
    """A standalone section for chunking unit tests."""
    return Section(heading="5. Example", text="Body text.", page_start=1, page_end=1, number="5")
