"""Document loading, structure-aware parsing and chunking."""

from src.ingest.chunking import CHUNKING_STRATEGIES, chunk_document, get_chunking_strategy
from src.ingest.extract import load_corpus, load_document
from src.ingest.schema import Chunk, ParsedDocument, Section

__all__ = [
    "CHUNKING_STRATEGIES",
    "Chunk",
    "ParsedDocument",
    "Section",
    "chunk_document",
    "get_chunking_strategy",
    "load_corpus",
    "load_document",
]
