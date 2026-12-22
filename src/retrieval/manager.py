"""Owns the live search index and swaps in a new one when the corpus changes.

The sync engine bumps ``corpus_version`` whenever it adds, changes or embeds
anything. A watcher thread polls that number; when it moves, a fresh
:class:`CorpusIndex` is built in the background and swapped in with a single
reference assignment, so searches never see a half-built index and never wait
for a reload.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from src.config import Settings
from src.db.session import Database
from src.retrieval.embedder import Embedder
from src.retrieval.index import CorpusIndex, RetrievedPassage, SearchFilters
from src.retrieval.rerank import Reranker

logger = logging.getLogger(__name__)


class IndexManager:
    """Thread-safe access to the current index, models and search."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        embedder_factory: Callable[[], Embedder] | None = None,
        reranker_factory: Callable[[], Reranker | None] | None = None,
        loader: Callable[[str], CorpusIndex] | None = None,
    ) -> None:
        """Wire the manager. Models are built lazily from the factories.

        Args:
            db: Database holding the corpus.
            settings: Runtime settings.
            embedder: A ready embedder (tests), or ``None`` to use the factory.
            reranker: A ready reranker (tests), or ``None`` to use the factory.
            embedder_factory: Builds the query embedder on first use.
            reranker_factory: Builds the reranker on first use.
            loader: Makes the index for an embedder id; by default it is built
                from the database.
        """
        self.db = db
        self.settings = settings
        self._embedder = embedder
        self._reranker = reranker
        self._embedder_factory = embedder_factory
        self._reranker_factory = reranker_factory
        self._loader = loader or (lambda embedder_id: CorpusIndex.load(db, embedder_id))
        self._reranker_loaded = reranker is not None or reranker_factory is None
        self._index: CorpusIndex | None = None
        self._model_lock = threading.Lock()
        self._reload_lock = threading.Lock()
        self._stop = threading.Event()
        self._watcher: threading.Thread | None = None
        self.last_error = ""

    # ----------------------------------------------------------------- models
    @property
    def embedder(self) -> Embedder | None:
        """The query embedder, built on first access."""
        if self._embedder is None and self._embedder_factory is not None:
            with self._model_lock:
                if self._embedder is None:
                    self._embedder = self._embedder_factory()
        return self._embedder

    @property
    def reranker(self) -> Reranker | None:
        """The reranker, built on first access (``None`` if disabled)."""
        if not self._reranker_loaded:
            with self._model_lock:
                if not self._reranker_loaded:
                    assert self._reranker_factory is not None
                    self._reranker = self._reranker_factory()
                    self._reranker_loaded = True
        return self._reranker

    # ------------------------------------------------------------------ index
    @property
    def index(self) -> CorpusIndex:
        """The current index, loading it on first access."""
        if self._index is None:
            self.reload()
        assert self._index is not None
        return self._index

    @property
    def ready(self) -> bool:
        """True once an index has been loaded."""
        return self._index is not None

    def reload(self, force: bool = False) -> bool:
        """Rebuild the index if the corpus changed (or always, with ``force``).

        Returns:
            True when a new index was swapped in.
        """
        with self._reload_lock:
            version = self.db.corpus_version()
            embedder = self.embedder
            embedder_id = embedder.embedder_id if embedder else ""
            current = self._index
            if (
                not force
                and current is not None
                and current.version == version
                and current.embedder_id == embedder_id
            ):
                return False
            try:
                self._index = self._loader(embedder_id)
                self.last_error = ""
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                logger.exception("index reload failed; keeping the previous index")
                if self._index is None:
                    raise
                return False
            return True

    def start_watching(self, interval_seconds: float | None = None) -> None:
        """Poll ``corpus_version`` in the background and reload on change."""
        if self._watcher is not None:
            return
        interval = interval_seconds or self.settings.index_refresh_seconds

        def watch() -> None:
            while not self._stop.wait(interval):
                try:
                    if self.reload():
                        logger.info("search index refreshed to v%d", self.index.version)
                except Exception as exc:
                    logger.warning("index refresh check failed: %s", exc)

        self._watcher = threading.Thread(target=watch, name="index-watcher", daemon=True)
        self._watcher.start()

    def stop(self) -> None:
        """Stop the watcher thread."""
        self._stop.set()
        if self._watcher is not None:
            self._watcher.join(timeout=5)
            self._watcher = None

    # ----------------------------------------------------------------- search
    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: SearchFilters | None = None,
        rerank: bool = True,
        complete_clauses: bool = False,
    ) -> list[RetrievedPassage]:
        """Search the current index with the configured models and settings."""
        s = self.settings
        return self.index.search(
            query,
            self.embedder,
            top_k=top_k or s.retrieval_top_k,
            filters=filters,
            candidates=s.retrieval_candidates,
            reranker=self.reranker if rerank else None,
            rerank_candidates=s.rerank_candidates,
            rrf_k=s.rrf_k,
            max_per_document=s.max_chunks_per_document,
            complete_clauses=complete_clauses,
        )
