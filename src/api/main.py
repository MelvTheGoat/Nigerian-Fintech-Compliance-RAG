"""The HTTP API behind the web client.

Run with ``python -m src.cli serve`` (or ``uvicorn src.api.main:app``).

On start-up the service loads the search models and index in the background,
starts a watcher that swaps in a fresh index whenever the corpus changes, and,
unless ``SYNC_ENABLED=0``, starts the scheduler that keeps the corpus in step
with the CBN and NDPC websites. No outside process is needed to stay current.

Endpoints (all JSON unless noted):

* ``POST /api/ask``: answer a question with citations; server-sent events when
  ``stream`` is true or ``Accept: text/event-stream``.
* ``POST /api/search``: passages only, no generated answer.
* ``GET /api/documents``, ``/api/documents/{id}``, ``/api/documents/{id}/passages``:
  browse the library.
* ``GET /api/updates``: what changed, newest first.
* ``GET /api/sync/status``, ``/api/sync/runs``: the automatic update history.
* ``GET /api/meta``: corpus counts and filter options for the client.
* ``POST /api/feedback``: thumbs up or down on an answer.
* ``POST /api/admin/sync``, ``/api/admin/reload``: operator actions (bearer token).
* ``GET /api/health`` (liveness) and ``/api/ready`` (a non-empty index is loaded).
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, or_, select
from starlette.concurrency import run_in_threadpool

from src import __version__
from src.api.limits import BodySizeLimit, RateLimiter, SecurityHeaders
from src.api.schemas import AskRequest, FeedbackRequest, SearchRequest, SyncRequest
from src.config import PROVIDER_DEFAULT_MODELS, Settings, get_settings
from src.constants import INSUFFICIENT_CONTEXT_MARKER
from src.db.models import Chunk as ChunkRow
from src.db.models import CorpusEvent, Document, Feedback, SyncRun, status_condition
from src.db.session import Database, get_database
from src.generation.answer import AnswerEngine, GeneratedAnswer, PreparedQuestion
from src.generation.cache import AnswerCache, Key
from src.generation.providers import (
    LLMProvider,
    OpenAICompatibleProvider,
    ProviderError,
    UnavailableProvider,
    build_backup,
    build_provider,
)
from src.guardrails.input_guard import check_question
from src.guardrails.pii import redact_pii
from src.retrieval.embedder import Embedder, build_embedder
from src.retrieval.index import RetrievedPassage
from src.retrieval.manager import IndexManager
from src.retrieval.rerank import LanguageModelReranker, Reranker, build_reranker
from src.sync.pipeline import SyncAlreadyRunningError, SyncPipeline
from src.sync.published import PublishedLibrary, describe_feedback
from src.sync.scheduler import SyncScheduler
from src.sync.snapshot import seed_if_empty
from src.textutils import RESTART, collect

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "Information from official CBN and NDPC publications, not legal advice. "
    "Confirm against the linked publication before acting."
)

#: Where the language model ranks the results: how long to wait for it before
#: writing from the unranked ones.
_RANKING_SECONDS = 6.0

#: Starter questions for an empty conversation. Each one is answered by the
#: corpus and covered by the evaluation set (eval/golden_set.yaml).
EXAMPLE_QUESTIONS = [
    "How quickly must a data controller notify the NDPC of a personal data breach?",
    "How soon must a bank report a cyber incident to the CBN?",
    "What is the maximum single deposit for a Tier 1 savings account?",
    "How long must financial institutions keep customer and transaction records?",
    "What are the transaction limits for contactless payments in Nigeria?",
    "Which organisations must register with the NDPC as data controllers of major importance?",
]


# --------------------------------------------------------------------------- services
class Services:
    """Everything the routes need, built once per process."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        index: IndexManager,
        provider: LLMProvider,
        run_scheduler: bool | None = None,
        published: PublishedLibrary | None = None,
    ) -> None:
        """Wire the services; nothing heavy happens until :meth:`start`."""
        self.settings = settings
        self.db = db
        self.index = index
        self.provider = provider
        self.engine = AnswerEngine(index, provider, max_history_turns=settings.max_history_turns)
        self.answers = AnswerCache()
        self.limiter = RateLimiter(
            db,
            settings.rate_limit_requests,
            settings.rate_limit_window_seconds,
            settings.daily_request_cap,
        )
        self.published = published
        self.run_scheduler = settings.sync_enabled if run_scheduler is None else run_scheduler
        if published is not None:  # the library is updated where it is published
            self.run_scheduler = False
        self.scheduler: SyncScheduler | None = None
        self.startup_error = ""
        self.started_at = time.time()
        self._sync_thread: threading.Thread | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> Services:
        """Build production services from settings."""
        published: PublishedLibrary | None = None
        if settings.library_mode == "published":
            db = Database(f"sqlite:///{settings.data_dir / 'visitors.db'}")
            published = PublishedLibrary(
                db, settings.published_url, settings.data_dir / "published"
            )
        else:
            db = get_database(settings.database_url)
        provider = cls._provider(settings)
        index = IndexManager(
            db,
            settings,
            loader=published.load_index if published else None,
            embedder_factory=lambda: build_embedder(
                settings.embedding_backend,
                settings.embedding_model,
                cache_dir=settings.model_cache_dir,
                threads=settings.embedding_threads,
                batch_size=settings.embedding_batch_size,
                compact_dir=settings.compact_model_dir,
            ),
            reranker_factory=lambda: cls._reranker(settings, provider),
        )
        return cls(settings, db, index, provider, published=published)

    @staticmethod
    def _provider(settings: Settings) -> LLMProvider:
        """The language models: the main company's, then the backup's."""
        main: LLMProvider
        try:
            main = build_provider(
                settings.llm_provider,
                settings.llm_api_key,
                settings.resolved_model,
                base_url=settings.llm_base_url,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
                timeout=settings.llm_timeout_seconds,
                reasoning_effort=settings.llm_reasoning_effort,
            )
        except ProviderError as exc:
            logger.warning("language model unavailable: %s", exc)
            main = UnavailableProvider(exc)
        if not settings.llm_backup_api_key or settings.llm_provider == "stub":
            return main
        company = settings.llm_backup_provider
        try:
            backup = build_backup(
                company,
                settings.llm_backup_api_key,
                settings.llm_backup_model or PROVIDER_DEFAULT_MODELS.get(company, ""),
                base_url=settings.llm_backup_base_url,
                temperature=settings.llm_temperature,
                timeout=settings.llm_timeout_seconds,
            )
        except ProviderError as exc:
            logger.warning("backup language model unavailable: %s", exc)
            return main
        if isinstance(main, OpenAICompatibleProvider) and isinstance(
            backup, OpenAICompatibleProvider
        ):
            return main.with_backup(backup)
        return backup

    @staticmethod
    def _reranker(settings: Settings, provider: LLMProvider) -> Reranker | None:
        if settings.reranker_backend != "llm":
            return build_reranker(
                settings.enable_reranker,
                settings.reranker_model,
                cache_dir=settings.model_cache_dir,
                threads=settings.embedding_threads,
            )
        if settings.enable_reranker and isinstance(provider, OpenAICompatibleProvider):
            return LanguageModelReranker(provider.hurried(_RANKING_SECONDS))
        return None

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        """Load models and index in the background, then start the scheduler."""
        if self.published is not None:
            self._start_published(self.published)
            return

        def warm() -> None:
            try:
                self.index.reload(force=True)
                _ = self.index.reranker
                self.index.start_watching()
            except Exception as exc:
                self.startup_error = f"{type(exc).__name__}: {exc}"
                logger.exception("search index failed to load")
            if self.run_scheduler:
                self.scheduler = SyncScheduler(
                    self.db,
                    lambda: self.run_sync("scheduler"),
                    self.settings.sync_interval_hours,
                    run_on_startup=self.settings.sync_on_startup,
                    prepare=lambda: seed_if_empty(self.db, self.settings),
                )
                self.scheduler.start()

        threading.Thread(target=warm, name="startup", daemon=True).start()

    def _start_published(self, published: PublishedLibrary) -> None:
        """Load everything before accepting visitors.

        Pay-per-use hosts hold a visitor's request until the server listens,
        and give it full CPU only until then. A server that cannot load the
        library must not start: the host keeps the previous one, or retries.
        """
        models = threading.Thread(target=lambda: self.index.reranker, name="models", daemon=True)
        models.start()
        published.load_first()
        self.index.reload(force=True)
        models.join()
        # One search, so the first visitor does not pay for loading the files.
        self.index.search("warm up", rerank=self.settings.reranker_backend == "local")
        published.watch(
            lambda: self.index.reload(force=True),
            min(self.settings.sync_interval_hours, 1.0) * 3600,
        )

    def stop(self) -> None:
        """Stop background threads."""
        if self.published is not None:
            self.published.stop()
        if self.scheduler is not None:
            self.scheduler.stop()
        self.index.stop()

    # ------------------------------------------------------------------ sync
    def _embedder_for_sync(self) -> Embedder:
        embedder = self.index.embedder
        if embedder is None:
            raise RuntimeError("no embedder configured")
        return embedder

    def run_sync(self, trigger: str, sources: list[str] | None = None) -> dict[str, Any]:
        """Run one sync in the calling thread and refresh the index after."""
        pipeline = SyncPipeline(self.db, self.settings, embedder=self._embedder_for_sync)
        try:
            return pipeline.run(trigger=trigger, source_names=sources or None)
        finally:
            try:
                self.index.reload()
            except Exception as exc:
                logger.warning("index refresh after sync failed: %s", exc)

    def start_sync_in_background(self, trigger: str, sources: list[str] | None) -> bool:
        """Start a sync on a thread; False if this process is already syncing."""
        if self._sync_thread is not None and self._sync_thread.is_alive():
            return False

        def target() -> None:
            try:
                if self.published is not None:
                    if self.published.refresh():
                        self.index.reload(force=True)
                    return
                self.run_sync(trigger, sources)
            except SyncAlreadyRunningError as exc:
                logger.info("manual sync skipped: %s", exc)
            except Exception:
                logger.exception("manual sync failed")

        self._sync_thread = threading.Thread(target=target, name="manual-sync", daemon=True)
        self._sync_thread.start()
        return True


# --------------------------------------------------------------------------- helpers
def get_services(request: Request) -> Services:
    """Dependency: the process-wide services."""
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(get_services)]


def client_key(request: Request, settings: Settings) -> str:
    """Identify the caller for rate limiting."""
    hops = settings.trusted_proxies
    if hops > 0:
        header = request.headers.get("x-forwarded-for", "")
        forwarded = [part.strip() for part in header.split(",") if part.strip()]
        if forwarded:
            # Each trusted proxy appends the address it received the request
            # from, so the caller is ``hops`` entries from the right. Entries
            # further left were sent by the caller and could be forged.
            return forwarded[-hops] if len(forwarded) >= hops else forwarded[0]
    return request.client.host if request.client else "unknown"


def enforce_limits(services: Services, request: Request) -> None:
    """Raise 429 when the caller or the service is over its limit."""
    decision = services.limiter.check(client_key(request, services.settings))
    if not decision.allowed:
        raise HTTPException(
            status_code=429,
            detail=decision.message,
            headers={"Retry-After": str(decision.retry_after_seconds)},
        )


def require_index(services: Services) -> None:
    """Raise 503 while the index is still loading."""
    if not services.index.ready:
        detail = "The document index is still loading. Try again in a minute."
        if services.startup_error:
            detail = "The document index failed to load. The operator has been notified."
        raise HTTPException(status_code=503, detail=detail)


def edition_payload(doc: Document) -> dict[str, Any]:
    """A short reference to another edition of a document."""
    return {
        "id": doc.id,
        "title": doc.title,
        "reference": doc.reference,
        "published_date": doc.published_date.isoformat() if doc.published_date else None,
        "status": doc.effective_status,
    }


def source_payload(marker: str, passage: RetrievedPassage) -> dict[str, Any]:
    """A passage as shown in the sources panel."""
    return {"marker": marker, **passage.to_dict()}


def answer_payload(result: GeneratedAnswer, sources: list[dict[str, Any]]) -> dict[str, Any]:
    """The final answer, after citation checks."""
    verdict = result.verdict
    return {
        "answer": result.text,
        "refusal": result.is_refusal,
        "cited": result.cited_markers,
        "invalid_citations": verdict.invalid_citations if verdict else [],
        "error": result.error,
        "search_query": result.search_query,
        "sources": sources,
        "meta": result.meta,
        "disclaimer": DISCLAIMER,
    }


def sse(event: str, data: dict[str, Any]) -> str:
    """Format one server-sent event."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def replay_answer(payload: dict[str, Any]) -> Iterator[str]:
    """Server-sent events for an answer that was written before."""
    yield sse("sources", {"search_query": payload["search_query"], "sources": payload["sources"]})
    yield sse("done", payload)


def stream_answer(
    services: Services,
    prepared: PreparedQuestion,
    sources: list[dict[str, Any]],
    key: Key | None = None,
) -> Iterator[str]:
    """Server-sent events: ``sources``, then ``delta`` chunks, then ``done``.

    ``restart`` means the answer broke off and is being written again: drop the
    chunks so far. ``done`` always carries the whole answer.

    The refusal token is never streamed: output is held back while it could
    still be the start of the token. A complete answer is remembered under
    ``key``.
    """
    yield sse("sources", {"search_query": prepared.search_query, "sources": sources})
    parts: list[str] = []
    emitted = 0
    started = time.perf_counter()
    try:
        for delta in services.engine.stream(prepared):
            if delta is RESTART:
                parts.clear()
                emitted = 0
                yield sse("restart", {})
                continue
            parts.append(delta)
            text = "".join(parts)
            stripped = text.lstrip()
            if (
                INSUFFICIENT_CONTEXT_MARKER.startswith(stripped)
                or INSUFFICIENT_CONTEXT_MARKER in text
            ):
                continue
            if len(text) > emitted:
                yield sse("delta", {"text": text[emitted:]})
                emitted = len(text)
        result = services.engine.finalize(prepared, "".join(parts))
        result.meta["generate_ms"] = round((time.perf_counter() - started) * 1000, 1)
        payload = answer_payload(result, sources)
        if key is not None:
            services.answers.put(key, payload)
        yield sse("done", payload)
    except ProviderError as exc:
        logger.warning("generation failed: %s", exc)
        failed = GeneratedAnswer(
            question=prepared.question,
            text="",
            search_query=prepared.search_query,
            passages=prepared.passages,
            error=exc.user_message,
        )
        yield sse("done", answer_payload(failed, sources))
    except Exception:
        logger.exception("streaming answer failed")
        yield sse("error", {"message": "Something went wrong while writing the answer."})


def check_admin(services: Services, authorization: str | None) -> None:
    """Require ``Authorization: Bearer <ADMIN_TOKEN>``."""
    token = services.settings.admin_token
    if not token:
        raise HTTPException(status_code=403, detail="Admin actions are disabled (no ADMIN_TOKEN).")
    supplied = (authorization or "").removeprefix("Bearer ").strip()
    if not secrets.compare_digest(supplied, token):
        raise HTTPException(status_code=401, detail="Invalid admin token.")


def _published(document: Document) -> str | None:
    return document.published_date.isoformat() if document.published_date else None


# --------------------------------------------------------------------------- app
def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    """Build the FastAPI application.

    Args:
        settings: Settings; read from the environment when omitted.
        services: Pre-built services (tests); built from settings when omitted.
    """
    settings = settings or (services.settings if services else get_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        svc = services or Services.from_settings(settings)
        app.state.services = svc
        svc.start()
        try:
            yield
        finally:
            svc.stop()

    app = FastAPI(
        title="Nigerian Fintech Compliance API",
        version=__version__,
        summary="Answers from official CBN and NDPC publications, with citations.",
        lifespan=lifespan,
    )
    app.add_middleware(BodySizeLimit)
    app.add_middleware(SecurityHeaders)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins or ["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------ health
    @app.get("/api/health")
    def health(services: ServicesDep) -> dict[str, Any]:
        index = services.index._index  # no lazy load from a health probe
        return {
            "status": "ok",
            "version": __version__,
            "index_ready": index is not None,
            "corpus_version": index.version if index else None,
            "uptime_seconds": round(time.time() - services.started_at),
            "startup_error": services.startup_error or None,
        }

    @app.get("/api/ready")
    def ready(services: ServicesDep) -> JSONResponse:
        # Ready means able to answer: an index is loaded and it is not empty.
        passages = len(services.index.index) if services.index.ready else 0
        ok = passages > 0
        return JSONResponse({"ready": ok, "passages": passages}, status_code=200 if ok else 503)

    # ------------------------------------------------------------ ask & search
    @app.post("/api/ask", response_model=None)
    async def ask(
        body: AskRequest, request: Request, services: ServicesDep
    ) -> dict[str, Any] | StreamingResponse:
        enforce_limits(services, request)
        verdict = check_question(body.question, max_chars=services.settings.max_question_chars)
        if not verdict.allowed:
            raise HTTPException(status_code=400, detail=verdict.message)
        require_index(services)

        history = []
        for turn in body.history:
            content = redact_pii(turn.content)[0] if turn.role == "user" else turn.content
            history.append({"role": turn.role, "content": content})
        filters = body.filters.to_search() if body.filters else None
        streaming = body.stream or "text/event-stream" in request.headers.get("accept", "")
        stream_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

        key: Key | None = None
        if not history:  # a follow-up depends on the conversation before it
            key = services.answers.key(
                verdict.question, filters, body.top_k, services.index.index.version
            )
            known = services.answers.get(key)
            if known is not None and streaming:
                return StreamingResponse(
                    replay_answer(known), media_type="text/event-stream", headers=stream_headers
                )
            if known is not None:
                return known

        prepared = await run_in_threadpool(
            services.engine.prepare, verdict.question, history, filters, body.top_k
        )
        sources = [source_payload(f"S{i}", p) for i, p in enumerate(prepared.passages, start=1)]

        if streaming:
            return StreamingResponse(
                stream_answer(services, prepared, sources, key),
                media_type="text/event-stream",
                headers=stream_headers,
            )

        def complete() -> GeneratedAnswer:
            started = time.perf_counter()
            try:
                raw = collect(services.engine.stream(prepared))
            except ProviderError as exc:
                return GeneratedAnswer(
                    question=prepared.question,
                    text="",
                    search_query=prepared.search_query,
                    passages=prepared.passages,
                    error=exc.user_message,
                )
            result = services.engine.finalize(prepared, raw)
            result.meta["generate_ms"] = round((time.perf_counter() - started) * 1000, 1)
            return result

        payload = answer_payload(await run_in_threadpool(complete), sources)
        if key is not None:
            services.answers.put(key, payload)
        return payload

    @app.post("/api/search")
    async def search(
        body: SearchRequest, request: Request, services: ServicesDep
    ) -> dict[str, Any]:
        enforce_limits(services, request)
        require_index(services)
        filters = body.filters.to_search() if body.filters else None
        started = time.perf_counter()
        passages = await run_in_threadpool(
            services.index.search, body.query, body.top_k, filters, body.rerank
        )
        return {
            "query": body.query,
            "results": [source_payload(f"S{i}", p) for i, p in enumerate(passages, start=1)],
            "took_ms": round((time.perf_counter() - started) * 1000, 1),
        }

    # ------------------------------------------------------------ library
    @app.get("/api/documents")
    def documents(
        services: ServicesDep,
        q: str = "",
        issuer: Annotated[list[str], Query()] = [],  # noqa: B006 - FastAPI query list
        doc_type: Annotated[list[str], Query()] = [],  # noqa: B006
        category: Annotated[list[str], Query()] = [],  # noqa: B006
        status: str = "",
        date_from: date | None = None,
        date_to: date | None = None,
        sort: str = "newest",
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=100)] = 25,
    ) -> dict[str, Any]:
        stmt = select(Document).where(Document.n_chunks > 0)
        if q.strip():
            like = f"%{q.strip()}%"
            stmt = stmt.where(
                or_(
                    Document.title.ilike(like),
                    Document.reference.ilike(like),
                    Document.keywords.ilike(like),
                )
            )
        if issuer:
            stmt = stmt.where(Document.issuer.in_([i.upper() for i in issuer]))
        if doc_type:
            stmt = stmt.where(Document.doc_type.in_(doc_type))
        if category:
            stmt = stmt.where(Document.category.in_(category))
        if status:
            stmt = stmt.where(status_condition(status))
        if date_from:
            stmt = stmt.where(Document.published_date >= date_from)
        if date_to:
            stmt = stmt.where(Document.published_date <= date_to)
        orderings: dict[str, list[Any]] = {
            "newest": [Document.published_date.desc().nulls_last(), Document.title],
            "oldest": [Document.published_date.asc().nulls_last(), Document.title],
            "title": [Document.title.asc()],
        }
        order = orderings.get(sort)
        if order is None:
            raise HTTPException(status_code=400, detail="sort must be newest, oldest or title")
        with services.db.session() as session:
            total = session.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
            rows = session.execute(
                stmt.order_by(*order).offset((page - 1) * page_size).limit(page_size)
            ).scalars()
            items = [{**d.to_summary(), "listed": bool(d.listed)} for d in rows]
        return {"total": total, "page": page, "page_size": page_size, "items": items}

    @app.get("/api/documents/{doc_id}")
    def document(doc_id: str, services: ServicesDep) -> dict[str, Any]:
        with services.db.session() as session:
            doc = session.get(Document, doc_id)
            if doc is None:
                raise HTTPException(status_code=404, detail="No such document.")
            outline_rows = session.execute(
                select(
                    ChunkRow.section,
                    func.min(ChunkRow.ordinal).label("first"),
                    func.min(ChunkRow.page_start).label("page"),
                )
                .where(ChunkRow.document_id == doc_id)
                .group_by(ChunkRow.section)
                .order_by("first")
            ).all()
            events = session.execute(
                select(CorpusEvent)
                .where(CorpusEvent.document_id == doc_id)
                .order_by(CorpusEvent.id.desc())
                .limit(20)
            ).scalars()
            newer = session.get(Document, doc.superseded_by) if doc.superseded_by else None
            older = session.execute(
                select(Document)
                .where(Document.superseded_by == doc_id, Document.n_chunks > 0)
                .order_by(Document.published_date.desc().nulls_last())
            ).scalars()
            return {
                **doc.to_summary(),
                "listed": bool(doc.listed),
                "replaced_by": edition_payload(newer) if newer else None,
                "replaces": [edition_payload(d) for d in older],
                "outline": [
                    {"section": r.section, "first_passage": r.first, "page": r.page}
                    for r in outline_rows
                    if r.section
                ],
                "history": [
                    {"at": e.at.isoformat(), "kind": e.kind, "detail": e.detail} for e in events
                ],
            }

    @app.get("/api/documents/{doc_id}/passages")
    def document_passages(
        doc_id: str,
        services: ServicesDep,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> dict[str, Any]:
        with services.db.session() as session:
            if session.get(Document, doc_id) is None:
                raise HTTPException(status_code=404, detail="No such document.")
            rows = session.execute(
                select(ChunkRow)
                .where(ChunkRow.document_id == doc_id)
                .order_by(ChunkRow.ordinal)
                .offset(offset)
                .limit(limit)
            ).scalars()
            return {
                "document_id": doc_id,
                "offset": offset,
                "passages": [
                    {
                        "ordinal": c.ordinal,
                        "section": c.section,
                        "section_number": c.section_number,
                        "page_start": c.page_start,
                        "page_end": c.page_end,
                        "text": c.text,
                    }
                    for c in rows
                ],
            }

    # ------------------------------------------------------------ updates & sync
    @app.get("/api/updates")
    def updates(
        services: ServicesDep,
        kind: Annotated[list[str], Query()] = [],  # noqa: B006
        issuer: str = "",
        before: int | None = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 30,
        include_initial: bool = False,
    ) -> dict[str, Any]:
        stmt = (
            select(CorpusEvent, Document)
            .join(Document, Document.id == CorpusEvent.document_id, isouter=True)
            .join(SyncRun, SyncRun.id == CorpusEvent.sync_run_id, isouter=True)
            .order_by(CorpusEvent.id.desc())
            .limit(limit)
        )
        if kind:
            stmt = stmt.where(CorpusEvent.kind.in_(kind))
        if issuer:
            stmt = stmt.where(CorpusEvent.issuer == issuer.upper())
        if before:
            stmt = stmt.where(CorpusEvent.id < before)
        if not include_initial:
            stmt = stmt.where(or_(SyncRun.trigger.is_(None), SyncRun.trigger != "initial"))
        with services.db.session() as session:
            items = [
                {
                    "id": event.id,
                    "at": event.at.isoformat(),
                    "kind": event.kind,
                    "detail": event.detail,
                    "document": {
                        "id": event.document_id,
                        "issuer": event.issuer,
                        "title": event.title,
                        "url": doc.url if doc else None,
                        "reference": doc.reference if doc else "",
                        "doc_type": doc.doc_type if doc else "",
                        "published_date": _published(doc) if doc else None,
                    },
                }
                for event, doc in session.execute(stmt).tuples()
            ]
        return {"items": items, "next_before": items[-1]["id"] if items else None}

    @app.get("/api/sync/runs")
    def sync_runs(
        services: ServicesDep, limit: Annotated[int, Query(ge=1, le=100)] = 20
    ) -> dict[str, Any]:
        with services.db.session() as session:
            runs = session.execute(
                select(SyncRun).order_by(SyncRun.id.desc()).limit(limit)
            ).scalars()
            return {"items": [run.to_summary() for run in runs]}

    @app.get("/api/sync/status")
    def sync_status(services: ServicesDep) -> dict[str, Any]:
        with services.db.session() as session:
            running = (
                session.execute(
                    select(SyncRun).where(SyncRun.status == "running").order_by(SyncRun.id.desc())
                )
                .scalars()
                .first()
            )
            last_ok = (
                session.execute(
                    select(SyncRun)
                    .where(SyncRun.status == "succeeded")
                    .order_by(SyncRun.finished_at.desc())
                )
                .scalars()
                .first()
            )
            payload: dict[str, Any] = {
                "enabled": services.run_scheduler or services.published is not None,
                "interval_hours": services.settings.sync_interval_hours,
                "running": running.to_summary() if running else None,
                "last_success": last_ok.to_summary() if last_ok else None,
            }
        if services.scheduler is not None:
            payload["next_run_in_seconds"] = round(services.scheduler.seconds_until_due())
        return payload

    # ------------------------------------------------------------ meta
    @app.get("/api/meta")
    def meta(services: ServicesDep) -> dict[str, Any]:
        with services.db.session() as session:
            indexed = Document.n_chunks > 0
            by_issuer = dict(
                session.execute(
                    select(Document.issuer, func.count()).where(indexed).group_by(Document.issuer)
                )
                .tuples()
                .all()
            )
            by_type = dict(
                session.execute(
                    select(Document.doc_type, func.count())
                    .where(indexed)
                    .group_by(Document.doc_type)
                )
                .tuples()
                .all()
            )
            categories = [
                {"issuer": i, "category": c, "documents": n}
                for i, c, n in session.execute(
                    select(Document.issuer, Document.category, func.count())
                    .where(indexed, Document.category != "")
                    .group_by(Document.issuer, Document.category)
                    .order_by(func.count().desc())
                ).tuples()
            ]
            passages = session.execute(select(func.count(ChunkRow.id))).scalar_one()
            newest = session.execute(
                select(func.max(Document.published_date)).where(indexed)
            ).scalar_one()
            last_ok = session.execute(
                select(func.max(SyncRun.finished_at)).where(SyncRun.status == "succeeded")
            ).scalar_one()
        index = services.index._index
        return {
            "name": "Nigerian Fintech Compliance",
            "version": __version__,
            "documents": {"total": sum(by_issuer.values()), "by_issuer": by_issuer},
            "document_types": by_type,
            "categories": categories,
            "passages": passages,
            "newest_publication": newest.isoformat() if newest else None,
            "last_successful_sync": last_ok.isoformat() if last_ok else None,
            "last_checked": {i: at.isoformat() for i, at in services.db.last_checked().items()},
            "sync_interval_hours": services.settings.sync_interval_hours,
            "index": {
                "ready": index is not None,
                "version": index.version if index else None,
                "passages": len(index) if index else 0,
                "semantic_passages": index.n_vectors if index else 0,
            },
            "generation": {
                "available": not isinstance(services.provider, UnavailableProvider),
                "provider": services.provider.name,
                "model": services.provider.model,
                "models": services.provider.availability()
                if isinstance(services.provider, OpenAICompatibleProvider)
                else [],
            },
            "disclaimer": DISCLAIMER,
            "example_questions": EXAMPLE_QUESTIONS,
        }

    # ------------------------------------------------------------ feedback
    @app.post("/api/feedback", status_code=201)
    def feedback(body: FeedbackRequest, request: Request, services: ServicesDep) -> dict[str, Any]:
        enforce_limits(services, request)
        if body.rating == "down":
            services.answers.forget(body.question)
        with services.db.session() as session:
            row = Feedback(
                question=redact_pii(body.question)[0],
                answer=body.answer,
                rating=body.rating,
                comment=redact_pii(body.comment)[0],
                sources=body.sources,
                meta=body.meta,
            )
            session.add(row)
            session.flush()
            if services.published is not None:
                logger.info(
                    describe_feedback(
                        {
                            "rating": row.rating,
                            "question": row.question,
                            "comment": row.comment,
                            "sources": row.sources,
                        }
                    )
                )
            return {"id": row.id}

    # ------------------------------------------------------------ admin
    @app.post("/api/admin/sync", status_code=202)
    def admin_sync(
        body: SyncRequest,
        services: ServicesDep,
        authorization: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        check_admin(services, authorization)
        with services.db.session() as session:
            running = session.execute(select(SyncRun.id).where(SyncRun.status == "running")).first()
        if running or not services.start_sync_in_background("api", body.sources):
            raise HTTPException(status_code=409, detail="An update is already running.")
        return {"started": True}

    @app.post("/api/admin/reload")
    def admin_reload(
        services: ServicesDep, authorization: Annotated[str | None, Header()] = None
    ) -> dict[str, Any]:
        check_admin(services, authorization)
        changed = services.index.reload(force=True)
        return {"reloaded": changed, "version": services.index.index.version}

    # ------------------------------------------------------------ web client
    web_dir = settings.web_dist_dir
    if web_dir.is_dir() and (web_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")

    return app


app = create_app()
