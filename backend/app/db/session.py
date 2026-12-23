"""SQLite engine, WAL/PRAGMA configuration, and Alembic migration runner (M27)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from alembic import command
from alembic.config import Config

_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent


def sqlite_url_for_path(db_path: Path | str) -> str:
    """Build an unambiguous SQLAlchemy SQLite URL for a filesystem path."""
    resolved = Path(db_path).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{resolved.as_posix()}"


def create_sqlite_engine(database_url: str, *, busy_timeout_ms: int = 5000) -> Engine:
    """Create a SQLAlchemy engine configured with SQLite WAL, foreign keys, and busy_timeout."""
    url = make_url(database_url)
    if url.drivername.startswith("sqlite"):
        if url.database and url.database != ":memory:":
            Path(url.database).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(
            database_url,
            future=True,
            connect_args={"check_same_thread": False, "timeout": busy_timeout_ms / 1000.0},
        )

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn: Any, _connection_record: Any) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.close()

        return engine

    return create_engine(database_url, future=True)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a SQLAlchemy ``sessionmaker`` bound to *engine*."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def run_migrations(database_url: str) -> None:
    """Run Alembic migrations up to ``head`` against *database_url*."""
    alembic_ini = _BACKEND_DIR / "alembic.ini"
    alembic_dir = _BACKEND_DIR / "alembic"
    cfg = Config(str(alembic_ini))
    cfg.set_main_option("script_location", str(alembic_dir))
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(cfg, "head")
