"""Central configuration, resolved from environment variables.

Every tunable lives here so that the Space can be reconfigured from the
Hugging Face "Secrets and variables" panel without touching code. Defaults are
chosen to be safe on a 2GB / CPU-only box: reranking off, modest candidate
pools, conservative rate limits.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=False)

# Repository root, resolved relative to this file so that scripts and the
# Streamlit app agree on where `index/` and `data/` live regardless of cwd.
REPO_ROOT = Path(__file__).resolve().parent.parent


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


def _env_bool(name: str, default: bool = False) -> bool:
    """Return a boolean environment variable ("1", "true", "yes" are true)."""
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _resolve(path_str: str) -> Path:
    """Resolve a possibly-relative path against the repository root."""
    path = Path(path_str).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


# Provider defaults. Kept out of the dataclass so they can be documented and
# reused by scripts that print help text.
PROVIDER_DEFAULT_MODELS: dict[str, str] = {
    "groq": "llama-3.3-70b-versatile",
    "gemini": "gemini-2.0-flash",
    "openai": "gpt-4o-mini",
    "stub": "stub-extractive",
}

# The bi-encoder. all-MiniLM-L6-v2: 6 layers, 384 hidden, 22.7M parameters.
# fp32 ONNX weights are 90MB on disk; see README for measured RSS.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
EMBEDDING_MAX_TOKENS = 256


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings snapshot."""

    # Generation
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "stub").lower())
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL"))
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL"))
    llm_temperature: float = 0.0
    llm_max_tokens: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 700))
    llm_timeout_seconds: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT_SECONDS", 60))

    # Retrieval
    top_k: int = field(default_factory=lambda: _env_int("RETRIEVAL_TOP_K", 6))
    candidates: int = field(default_factory=lambda: _env_int("RETRIEVAL_CANDIDATES", 30))
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    enable_reranker: bool = field(default_factory=lambda: _env_bool("ENABLE_RERANKER", False))
    reranker_model: str = field(
        default_factory=lambda: _env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )

    # Abuse protection
    max_question_chars: int = field(default_factory=lambda: _env_int("MAX_QUESTION_CHARS", 600))
    session_requests_per_window: int = field(
        default_factory=lambda: _env_int("SESSION_REQUESTS_PER_WINDOW", 8)
    )
    session_window_seconds: int = field(
        default_factory=lambda: _env_int("SESSION_WINDOW_SECONDS", 300)
    )
    daily_request_cap: int = field(default_factory=lambda: _env_int("DAILY_REQUEST_CAP", 300))

    # Paths
    index_dir: Path = field(default_factory=lambda: _resolve(_env("INDEX_DIR", "index")))
    corpus_dir: Path = field(default_factory=lambda: _resolve(_env("CORPUS_DIR", "data/corpus")))
    model_cache_dir: Path = field(
        default_factory=lambda: _resolve(_env("MODEL_CACHE_DIR", ".cache/models"))
    )
    feedback_log_path: Path = field(
        default_factory=lambda: _resolve(_env("FEEDBACK_LOG_PATH", "data/feedback.jsonl"))
    )
    usage_db_path: Path = field(
        default_factory=lambda: _resolve(_env("USAGE_DB_PATH", "data/usage.json"))
    )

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
