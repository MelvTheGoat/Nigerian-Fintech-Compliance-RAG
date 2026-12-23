"""Central configuration, resolved from environment variables.

Every tunable lives here so a deployment can be reconfigured without touching
code. ``.env.example`` documents each setting.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=False)

# Repository root, resolved relative to this file so scripts, the API and the
# sync worker agree on where ``data/`` lives regardless of the working directory.
REPO_ROOT = Path(__file__).resolve().parent.parent


DEFAULT_SEED_URL = (
    "https://github.com/MelvTheGoat/Nigerian-Fintech-Compliance-RAG"
    "/releases/download/library/library.sqlite.gz"
)
DEFAULT_PUBLISHED_URL = DEFAULT_SEED_URL.replace("library.sqlite.gz", "library-ready.tar.gz")


def _env(name: str, default: str = "") -> str:
    """Return a stripped environment variable, falling back to ``default``."""
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    """Return an integer environment variable, falling back to ``default``."""
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    """Return a float environment variable, falling back to ``default``."""
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    """Return a boolean environment variable ("1", "true", "yes", "on" are true)."""
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_list(name: str, default: str) -> list[str]:
    """Return a comma-separated environment variable as a list."""
    return [item.strip() for item in _env(name, default).split(",") if item.strip()]


def _resolve(path_str: str) -> Path:
    """Resolve a possibly-relative path against the repository root."""
    path = Path(path_str).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


#: Default models per generation provider, used when ``LLM_MODEL`` is blank: the
#: first answers, the next is asked too when it fails or is slow to start. The
#: Gemini order was measured with ``eval/run_eval.py --generate`` (see
#: ``eval/RESULTS.md``).
PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "groq": "openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b",
    "gemini": "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-4-hydrogen",
    "openai": "gpt-4.1-mini",
    "stub": "stub-extractive",
}


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings snapshot."""

    # --- Storage ------------------------------------------------------------
    database_url: str = field(
        default_factory=lambda: (
            _env("DATABASE_URL")
            or f"sqlite:///{_resolve(_env('DATA_DIR', 'data')) / 'regulations.db'}"
        )
    )
    data_dir: Path = field(default_factory=lambda: _resolve(_env("DATA_DIR", "data")))
    model_cache_dir: Path = field(
        default_factory=lambda: _resolve(_env("MODEL_CACHE_DIR", ".cache/models"))
    )

    # --- Embeddings and reranking -----------------------------------------
    embedding_backend: str = field(
        default_factory=lambda: _env("EMBEDDING_BACKEND", "fastembed").lower()
    )
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
    )
    embedding_batch_size: int = field(default_factory=lambda: _env_int("EMBEDDING_BATCH_SIZE", 32))
    embedding_threads: int = field(default_factory=lambda: _env_int("EMBEDDING_THREADS", 0))
    #: Folder of the small model that ``EMBEDDING_BACKEND=compact`` runs.
    compact_model_dir: Path = field(
        default_factory=lambda: _resolve(_env("COMPACT_MODEL_DIR", ".cache/compact"))
    )
    #: ``local`` runs the cross-encoder here; ``llm`` asks the language model,
    #: which needs no memory and one more request per question.
    reranker_backend: str = field(default_factory=lambda: _env("RERANKER_BACKEND", "local").lower())
    enable_reranker: bool = field(default_factory=lambda: _env_bool("ENABLE_RERANKER", True))
    reranker_model: str = field(
        default_factory=lambda: _env("RERANKER_MODEL", "BAAI/bge-reranker-base")
    )

    # --- Retrieval ------------------------------------------------------------
    retrieval_top_k: int = field(default_factory=lambda: _env_int("RETRIEVAL_TOP_K", 8))
    retrieval_candidates: int = field(default_factory=lambda: _env_int("RETRIEVAL_CANDIDATES", 60))
    rerank_candidates: int = field(default_factory=lambda: _env_int("RERANK_CANDIDATES", 30))
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    max_chunks_per_document: int = field(
        default_factory=lambda: _env_int("MAX_CHUNKS_PER_DOCUMENT", 3)
    )

    # --- Generation -------------------------------------------------------------
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "stub").lower())
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL"))
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL"))
    llm_temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.0))
    llm_max_tokens: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 4000))
    llm_reasoning_effort: str = field(default_factory=lambda: _env("LLM_REASONING_EFFORT"))
    llm_timeout_seconds: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT_SECONDS", 90))
    #: Another company, whose models stand in when the first one's cannot answer.
    llm_backup_provider: str = field(
        default_factory=lambda: _env("LLM_BACKUP_PROVIDER", "groq").lower()
    )
    llm_backup_api_key: str = field(default_factory=lambda: _env("LLM_BACKUP_API_KEY"))
    llm_backup_model: str = field(default_factory=lambda: _env("LLM_BACKUP_MODEL"))
    llm_backup_base_url: str = field(default_factory=lambda: _env("LLM_BACKUP_BASE_URL"))
    max_history_turns: int = field(default_factory=lambda: _env_int("MAX_HISTORY_TURNS", 6))

    # --- Automatic updates ----------------------------------------------------
    sync_enabled: bool = field(default_factory=lambda: _env_bool("SYNC_ENABLED", True))
    sync_interval_hours: float = field(
        default_factory=lambda: _env_float("SYNC_INTERVAL_HOURS", 6.0)
    )
    sync_on_startup: bool = field(default_factory=lambda: _env_bool("SYNC_ON_STARTUP", True))
    #: Ready-built library loaded on first boot when the database is empty
    #: (published by the GitHub Actions updater). Empty disables seeding.
    seed_url: str = field(default_factory=lambda: _env("SEED_URL", DEFAULT_SEED_URL))
    #: ``own``: keep a database here and update it from the regulators' websites.
    #: ``published``: serve the ready-made library the GitHub Actions updater
    #: publishes, for hosts that stop when idle and have no disk. Chosen by
    #: itself on Google Cloud Run (which sets ``K_SERVICE``) without a database.
    library_mode: str = field(
        default_factory=lambda: (
            _env("LIBRARY_MODE").lower()
            or ("published" if _env("K_SERVICE") and not _env("DATABASE_URL") else "own")
        )
    )
    published_url: str = field(default_factory=lambda: _env("PUBLISHED_URL", DEFAULT_PUBLISHED_URL))
    sync_sources: list[str] = field(default_factory=lambda: _env_list("SYNC_SOURCES", "cbn,ndpc"))
    sync_recheck_days: int = field(default_factory=lambda: _env_int("SYNC_RECHECK_DAYS", 30))
    sync_workers: int = field(default_factory=lambda: _env_int("SYNC_WORKERS", 4))
    # A run that has not written a heartbeat for this long is presumed dead
    # (crashed process, restarted machine) and its lock is released.
    sync_stale_minutes: int = field(default_factory=lambda: _env_int("SYNC_STALE_MINUTES", 10))
    index_refresh_seconds: int = field(
        default_factory=lambda: _env_int("INDEX_REFRESH_SECONDS", 60)
    )
    keep_raw_files: bool = field(default_factory=lambda: _env_bool("KEEP_RAW_FILES", True))
    http_timeout_seconds: int = field(default_factory=lambda: _env_int("HTTP_TIMEOUT_SECONDS", 120))
    ocr_enabled: bool = field(default_factory=lambda: _env_bool("OCR_ENABLED", True))
    ocr_max_pages: int = field(default_factory=lambda: _env_int("OCR_MAX_PAGES", 150))

    # --- API --------------------------------------------------------------------
    cors_origins: list[str] = field(default_factory=lambda: _env_list("CORS_ORIGINS", "*"))
    admin_token: str = field(default_factory=lambda: _env("ADMIN_TOKEN"))
    max_question_chars: int = field(default_factory=lambda: _env_int("MAX_QUESTION_CHARS", 2000))
    rate_limit_requests: int = field(default_factory=lambda: _env_int("RATE_LIMIT_REQUESTS", 30))
    rate_limit_window_seconds: int = field(
        default_factory=lambda: _env_int("RATE_LIMIT_WINDOW_SECONDS", 300)
    )
    daily_request_cap: int = field(default_factory=lambda: _env_int("DAILY_REQUEST_CAP", 5000))
    # Reverse proxies in front of the API that append to X-Forwarded-For.
    trusted_proxies: int = field(default_factory=lambda: _env_int("TRUSTED_PROXIES", 1))
    web_dist_dir: Path = field(default_factory=lambda: Path(_env("WEB_DIST_DIR", "web")))

    @property
    def raw_dir(self) -> Path:
        """Directory holding downloaded source files, content-addressed."""
        return self.data_dir / "raw"

    @property
    def resolved_model(self) -> str:
        """Model id to send to the provider, falling back to the provider default."""
        if self.llm_model:
            return self.llm_model
        return PROVIDER_DEFAULT_MODELS.get(self.llm_provider, "stub-extractive")

    @property
    def generation_configured(self) -> bool:
        """True when the app can actually call a generation provider."""
        if self.llm_provider == "stub":
            return True
        return bool(self.llm_api_key)


def get_settings() -> Settings:
    """Build a fresh :class:`Settings` from the current environment."""
    return Settings()
