"""Streamlit UI for the Nigerian fintech regulatory assistant.

Design decisions worth knowing before reading the code:

* **Cold start is shown, not hidden.** A free Space sleeps after inactivity and
  the first request pays for loading the index and the embedder. A frozen
  spinner reads as "broken"; an explicit "warming up, about 45 seconds" reads as
  "working". The heavy objects live in ``st.cache_resource`` so this happens
  once per container, not once per session.
* **Sources are the product.** Every answer carries an expandable panel with the
  document, section, page and the verbatim retrieved text. A user who cannot
  check the citation has no reason to trust the answer.
* **The index is loaded, never built.** If ``index/`` is missing the app says so
  and stops, rather than trying to build and timing out.
"""

from __future__ import annotations

import logging
import sys
import uuid
from pathlib import Path
from typing import Any

import streamlit as st

# `streamlit run app.py` puts the app directory on sys.path, but other entry
# points (Streamlit's AppTest harness, `python -m streamlit`, some Spaces
# launchers) do not. Bootstrapping explicitly keeps `src` importable everywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import Settings, get_settings  # noqa: E402
from src.feedback import log_feedback
from src.generation.answer import AnswerEngine, GeneratedAnswer
from src.generation.providers import ProviderError, StubProvider, build_provider
from src.guardrails.input_guard import check_question
from src.limits import RateLimiter
from src.retrieval.embedder import get_embedder
from src.retrieval.pipeline import HybridRetriever, RetrievalResult
from src.retrieval.rerank import load_reranker
from src.retrieval.store import SearchIndex

logging.basicConfig(level=logging.INFO)

EXAMPLE_QUESTIONS = [
    "What are the KYC requirements and limits for a Tier 1 account?",
    "How quickly must a personal data breach be reported, and to whom?",
    "What is the minimum capital for a Payment Service Bank licence?",
    "When must a suspicious transaction report be filed with the NFIU?",
    "How fast must a payment service provider report a cyber incident to the CBN?",
    "Who has to appoint a Data Protection Officer under the NDPA?",
]

DISCLAIMER = (
    "**This is an information tool, not legal advice.** It summarises what the "
    "indexed documents say. It can be wrong, the corpus can be out of date, and "
    "it is no substitute for the official text or a qualified adviser. Always "
    "verify against the source before acting."
)


# --------------------------------------------------------------------------
# Cached resources — built once per container, not once per session.
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_engine() -> tuple[AnswerEngine, SearchIndex, str]:
    """Load the index, embedder and generation provider.

    Returns:
        ``(engine, index, provider_note)``. ``provider_note`` is a non-fatal
        warning to display when generation is not configured, in which case the
        stub provider is used so retrieval remains demonstrable.

    Raises:
        FileNotFoundError: If the index has not been built.
    """
    settings = get_settings()
    index = SearchIndex.load(settings.index_dir)
    embedder = get_embedder("onnx", cache_dir=settings.model_cache_dir)
    reranker = load_reranker(
        enabled=settings.enable_reranker,
        model_name=settings.reranker_model,
        cache_dir=settings.model_cache_dir,
    )
    retriever = HybridRetriever(
        index=index,
        embedder=embedder,
        top_k=settings.top_k,
        candidates=settings.candidates,
        rrf_k=settings.rrf_k,
        reranker=reranker,
    )

    note = ""
    try:
        provider = build_provider(
            provider=settings.llm_provider,
            api_key=settings.llm_api_key,
            model=settings.resolved_model,
            base_url=settings.llm_base_url,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
        )
    except ProviderError as exc:
        note = exc.user_message
        provider = StubProvider()

    return AnswerEngine(retriever=retriever, provider=provider), index, note


@st.cache_resource(show_spinner=False)
def load_limiter() -> RateLimiter:
    """Build the process-wide rate limiter.

    Returns:
        A limiter shared by every session in this container, which is what
        makes the global daily cap meaningful.
    """
    settings = get_settings()
    return RateLimiter(
        requests_per_window=settings.session_requests_per_window,
        window_seconds=settings.session_window_seconds,
        daily_cap=settings.daily_request_cap,
        usage_path=settings.usage_db_path,
    )


# --------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------
def render_sources(results: list[RetrievalResult]) -> None:
    """Render the source panel for an answer.

    This is the most important element in the UI: it is what makes an answer
    checkable. Each source shows its marker, document, section, page and the
    verbatim retrieved text.

    Args:
        results: Retrieved passages in prompt order.
    """
    if not results:
        st.info("No passages were retrieved for this question.")
        return

    with st.expander(f"📄 Sources ({len(results)} passages retrieved)", expanded=False):
        st.caption(
            "These are the exact passages given to the model. Check the answer "
            "against them — if a claim is not here, it is not supported."
        )
        for position, result in enumerate(results, start=1):
            chunk = result.chunk
            page = (
                f"p.{chunk.page_start}"
                if chunk.page_start == chunk.page_end
                else f"pp.{chunk.page_start}-{chunk.page_end}"
            )
            st.markdown(f"**[S{position}] {chunk.title}**")
            meta_bits = [chunk.section or "Preamble", page]
            if chunk.effective_date:
                meta_bits.append(f"effective {chunk.effective_date}")
            meta_bits.append(result.retrievers)
            if result.rerank_score is not None:
                meta_bits.append(f"rerank {result.rerank_score:.2f}")
            st.caption(" · ".join(meta_bits))
            if not chunk.authoritative:
                st.caption("⚠️ non-authoritative sample text — see *How this works*")
            st.text(chunk.text)
            if chunk.source_url:
                st.caption(f"[Official source]({chunk.source_url})")
            if position < len(results):
                st.divider()


def render_feedback(answer: GeneratedAnswer, settings: Settings, key: str) -> None:
    """Render thumbs up/down controls for an answer.

    Args:
        answer: The answer being rated.
        settings: Runtime settings, for the log path.
        key: Unique widget key suffix.
    """
    if st.session_state.get(f"rated_{key}"):
        st.caption("✓ Thanks — feedback recorded.")
        return

    left, right, _ = st.columns([1, 1, 8])
    for column, rating, label in ((left, "up", "👍"), (right, "down", "👎")):
        if column.button(label, key=f"fb_{rating}_{key}", help=f"Rate this answer {rating}"):
            log_feedback(
                path=settings.feedback_log_path,
                session_id=st.session_state.session_id,
                question=answer.question,
                answer=answer.text,
                rating=rating,
                citations=answer.cited_markers,
                meta={
                    **answer.meta,
                    "n_results": len(answer.results),
                    "is_refusal": answer.is_refusal,
                    "sources": [r.chunk.chunk_id for r in answer.results],
                },
            )
            st.session_state[f"rated_{key}"] = rating
            st.rerun()


def render_how_it_works(index: SearchIndex, settings: Settings) -> None:
    """Render the sidebar "how this works" panel.

    Args:
        index: The loaded index, for corpus and build metadata.
        settings: Runtime settings.
    """
    manifest = index.manifest
    st.sidebar.subheader("How this works")
    st.sidebar.markdown(
        "You ask a question. The system searches the indexed regulation two ways "
        "at once — keyword search (BM25) and semantic search (embeddings) — merges "
        "the two rankings, and gives the best passages to a language model that is "
        "instructed to answer **only** from those passages and cite them. If the "
        "passages do not support an answer, it refuses instead of guessing."
    )

    st.sidebar.markdown("**Corpus**")
    for document in manifest.documents:
        flag = "" if document.get("authoritative") else " ⚠️"
        effective = document.get("effective_date")
        detail = f"{document.get('issuer', '')} · {document.get('n_chunks', 0)} passages"
        if effective:
            detail += f" · effective {effective}"
        st.sidebar.markdown(
            f"- {document['title']}{flag}  \n"
            f"  <span style='color:gray;font-size:0.8em'>{detail}</span>",
            unsafe_allow_html=True,
        )

    if not manifest.authoritative_corpus:
        st.sidebar.warning(
            "⚠️ **Sample corpus.** The documents marked ⚠️ are structured summaries "
            "written to test this system, not the real regulation. Section numbers "
            "follow the real instruments but wording is paraphrased and thresholds "
            "may be out of date. See `MANUAL_SOURCES.md` to swap in the official PDFs."
        )

    st.sidebar.markdown(
        f"**Index built** {manifest.built_at[:10]}  \n"
        f"**Passages** {manifest.n_chunks} from {manifest.n_documents} documents  \n"
        f"**Embeddings** {manifest.embedder_id} ({manifest.embedding_dim}d)  \n"
        f"**Chunking** {manifest.chunking_strategy}, "
        f"{manifest.chunk_max_chars} chars, {manifest.chunk_overlap_chars} overlap  \n"
        f"**Reranking** {'on' if settings.enable_reranker else 'off'}"
    )

    st.sidebar.markdown("**Known limits**")
    st.sidebar.markdown(
        "- The corpus is a snapshot. Regulation changes; this index does not until "
        "it is rebuilt.\n"
        "- It only knows the documents listed above. Anything else — other "
        "regulators, other countries, case law — is out of scope and it should "
        "say so.\n"
        "- Retrieval can miss. If the answer looks thin, rephrase using the words "
        "the regulation itself uses.\n"
        "- It cannot tell you whether *you* are compliant. That needs a human."
    )


def render_limit_status(limiter: RateLimiter) -> None:
    """Show remaining daily quota in the sidebar.

    Args:
        limiter: The shared rate limiter.
    """
    remaining = limiter.remaining_today
    st.sidebar.divider()
    st.sidebar.caption(
        f"Demo quota: {remaining} of {limiter.daily_cap} questions left today. "
        "This runs on a free API tier."
    )


# --------------------------------------------------------------------------
# Question handling
# --------------------------------------------------------------------------
def handle_question(
    question: str,
    engine: AnswerEngine,
    limiter: RateLimiter,
    settings: Settings,
) -> None:
    """Screen, retrieve, stream and record one question.

    Args:
        question: Raw user input.
        engine: The answer engine.
        limiter: The shared rate limiter.
        settings: Runtime settings.
    """
    verdict = check_question(question, max_chars=settings.max_question_chars)
    st.session_state.history.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    if not verdict.allowed:
        with st.chat_message("assistant"):
            st.warning(verdict.message)
        st.session_state.history.append(
            {"role": "assistant", "content": verdict.message, "blocked": True}
        )
        return

    decision = limiter.check_and_consume(st.session_state.session_id)
    if not decision.allowed:
        with st.chat_message("assistant"):
            st.warning(decision.message)
        st.session_state.history.append(
            {"role": "assistant", "content": decision.message, "blocked": True}
        )
        return

    if verdict.pii_found:
        st.info(
            f"Removed {len(verdict.pii_found)} personal identifier(s) from your question "
            "before sending it. Please do not paste customer data into this tool."
        )

    with st.chat_message("assistant"):
        with st.spinner("Searching the regulation…"):
            results = engine.retrieve(verdict.question)

        placeholder = st.empty()
        collected: list[str] = []
        error = ""
        try:
            for delta in engine.stream_answer(verdict.question, results=results):
                collected.append(delta)
                placeholder.markdown("".join(collected) + "▌")
        except ProviderError as exc:
            error = exc.user_message

        raw = "".join(collected)
        if error and not raw:
            placeholder.empty()
            st.error(error)
            render_sources(results)
            st.session_state.history.append(
                {"role": "assistant", "content": error, "results": results, "blocked": True}
            )
            return

        answer = engine.finalize(verdict.question, raw, results)
        placeholder.markdown(answer.text)

        if answer.verdict and answer.verdict.invalid_citations:
            st.warning(
                "The answer cited sources that were not retrieved. Those citations "
                "were removed — treat the affected statements as unverified."
            )

        render_sources(results)

        record: dict[str, Any] = {
            "role": "assistant",
            "content": answer.text,
            "results": results,
            "answer": answer,
        }
        st.session_state.history.append(record)
        render_feedback(answer, settings, key=str(len(st.session_state.history)))


def render_history(settings: Settings) -> None:
    """Re-render prior turns after a Streamlit rerun.

    Args:
        settings: Runtime settings.
    """
    for position, message in enumerate(st.session_state.history):
        with st.chat_message(message["role"]):
            if message.get("blocked"):
                st.warning(message["content"])
            else:
                st.markdown(message["content"])
            if message.get("results"):
                render_sources(message["results"])
            if message.get("answer"):
                render_feedback(message["answer"], settings, key=f"hist{position}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    """Run the Streamlit app."""
    st.set_page_config(
        page_title="Nigerian Fintech Regulation Assistant",
        page_icon="🏦",
        layout="centered",
        initial_sidebar_state="expanded",
    )

    settings = get_settings()

    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex
    if "history" not in st.session_state:
        st.session_state.history = []

    st.title("🏦 Nigerian Fintech Regulation Assistant")
    st.markdown(
        "Ask a plain question about Nigerian financial-services and data-protection "
        "regulation. Every answer cites the passage it came from, so you can check it."
    )

    # Cold start: say what is happening instead of showing a frozen spinner.
    # The message is posted before the cached loader runs and cleared after. On a
    # warm container the loader returns immediately and this barely flashes; on a
    # cold one it is the only thing standing between the user and a blank page.
    warming = st.empty()
    warming.info(
        "⏳ **Warming up.** This Space sleeps when idle, so the first request "
        "after a nap loads the search index and the embedding model. That takes "
        "roughly 30-45 seconds. Later questions answer in a few seconds."
    )

    try:
        engine, index, provider_note = load_engine()
    except FileNotFoundError as exc:
        warming.empty()
        st.error(
            "**The search index is missing, so this app cannot start.**\n\n"
            f"```\n{exc}\n```\n\n"
            "The index is built offline and committed to the repository — the app "
            "never builds it, because indexing on boot exceeds the platform's "
            "startup timeout. Run `python scripts/build_index.py` and redeploy."
        )
        st.stop()
        return
    except RuntimeError as exc:
        warming.empty()
        st.error(f"**Startup failed while loading the embedding model.**\n\n```\n{exc}\n```")
        st.stop()
        return

    warming.empty()
    limiter = load_limiter()

    render_how_it_works(index, settings)
    render_limit_status(limiter)

    if provider_note:
        st.warning(
            f"{provider_note}\n\nRetrieval and citations work; only the written "
            "summary is degraded."
        )

    st.caption(DISCLAIMER)

    if not st.session_state.history:
        st.markdown("**Try one of these:**")
        columns = st.columns(2)
        for position, example in enumerate(EXAMPLE_QUESTIONS):
            if columns[position % 2].button(
                example, key=f"eg_{position}", use_container_width=True
            ):
                st.session_state.pending = example
                st.rerun()
    else:
        render_history(settings)

    pending = st.session_state.pop("pending", None)
    typed = st.chat_input("Ask about Nigerian fintech or data-protection regulation…")
    question = pending or typed

    if question:
        handle_question(question, engine, limiter, settings)
        st.rerun()

    st.divider()
    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
