"""Engine and session management.

SQLite is the zero-setup default (one file under ``data/``); point
``DATABASE_URL`` at PostgreSQL for a multi-replica deployment. Nothing else
changes between the two.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from sqlalchemy import Engine, create_engine, event, func, inspect, select, text
from sqlalchemy.orm import Session, sessionmaker

from src.config import get_settings
from src.db.models import Base, Document, KeyValue, utcnow

logger = logging.getLogger(__name__)

CORPUS_VERSION_KEY = "corpus_version"


def _sqlite_pragmas(dbapi_connection, _record) -> None:  # type: ignore[no-untyped-def]
    """WAL lets the API read while the sync worker writes."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA busy_timeout=30000")
    cursor.close()


def make_engine(url: str) -> Engine:
    """Create an engine for ``url``, applying SQLite-specific settings.

    Args:
        url: SQLAlchemy database URL.

    Returns:
        A configured engine.
    """
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://") :]

    if url.startswith("sqlite"):
        db_path = url.split("///", 1)[-1]
        if db_path and db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(
            url, connect_args={"check_same_thread": False, "timeout": 30}, future=True
        )
        event.listen(engine, "connect", _sqlite_pragmas)
        return engine
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=10, future=True)


def add_missing_columns(engine: Engine) -> list[str]:
    """Add columns that the models define but an existing database lacks.

    ``create_all`` creates missing tables but never alters existing ones. New
    columns are always added with a server default, so this forward-only step
    is all an upgrade needs; nothing is ever dropped or renamed here.

    Returns:
        ``table.column`` names that were added.
    """
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    added: list[str] = []
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if table.name not in existing_tables:
                continue
            present = {col["name"] for col in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in present:
                    continue
                col_type = column.type.compile(dialect=engine.dialect)
                default = getattr(column.default, "arg", None)
                clause = ""
                if isinstance(default, bool):
                    clause = f" DEFAULT {'TRUE' if default else 'FALSE'}"
                elif isinstance(default, int | float):
                    clause = f" DEFAULT {default}"
                elif isinstance(default, str):
                    clause = " DEFAULT '" + default.replace("'", "''") + "'"
                ddl = f'ALTER TABLE "{table.name}" ADD COLUMN "{column.name}" {col_type}{clause}'
                conn.execute(text(ddl))
                added.append(f"{table.name}.{column.name}")
    if added:
        logger.info("database upgraded: added %s", ", ".join(added))
    return added


class Database:
    """Owns an engine and hands out sessions."""

    def __init__(self, url: str) -> None:
        """Connect to ``url`` and make sure the schema exists.

        Args:
            url: SQLAlchemy database URL.
        """
        self.url = url
        self.engine = make_engine(url)
        self._sessionmaker = sessionmaker(self.engine, expire_on_commit=False, future=True)
        Base.metadata.create_all(self.engine)
        add_missing_columns(self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Transactional session: commit on success, roll back on error."""
        session = self._sessionmaker()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def become(self, other: Database) -> None:
        """Serve ``other``'s data from now on; sessions already open finish first."""
        previous = self.engine
        self.url, self.engine, self._sessionmaker = other.url, other.engine, other._sessionmaker
        previous.dispose()

    def last_checked(self) -> dict[str, datetime]:
        """When each regulator's own listing was last read successfully.

        A sync can succeed for one regulator while the other's website is
        unreachable, so the time of the last run says too little.
        """
        with self.session() as session:
            rows = session.execute(
                select(Document.issuer, func.max(Document.last_seen_at)).group_by(Document.issuer)
            ).tuples()
            return {
                issuer: at if at.tzinfo else at.replace(tzinfo=UTC) for issuer, at in rows if at
            }

    def corpus_version(self) -> int:
        """Monotonic counter bumped whenever indexed content changes."""
        with self.session() as session:
            row = session.get(KeyValue, CORPUS_VERSION_KEY)
            return int(row.value) if row and row.value.isdigit() else 0

    def bump_corpus_version(self) -> int:
        """Increment ``corpus_version`` and return the new value."""
        with self.session() as session:
            row = session.execute(
                select(KeyValue).where(KeyValue.key == CORPUS_VERSION_KEY).with_for_update()
            ).scalar_one_or_none()
            if row is None:
                row = KeyValue(key=CORPUS_VERSION_KEY, value="0")
                session.add(row)
            new_value = (int(row.value) if row.value.isdigit() else 0) + 1
            row.value = str(new_value)
            row.updated_at = utcnow()
            return new_value


@lru_cache(maxsize=4)
def get_database(url: str | None = None) -> Database:
    """Process-wide :class:`Database` for ``url`` (defaults to settings)."""
    return Database(url or get_settings().database_url)
