"""Database engine, session factory, and Alembic migration runner."""

from __future__ import annotations

import os
from pathlib import Path

from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

DEFAULT_DATABASE_URL = "sqlite:///data/harness_lab.db"
REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_database_url(database_url: str | None = None) -> str:
    """Resolve database URL from argument or ``HARNESS_DATABASE_URL`` env var."""
    if database_url is not None and database_url.strip():
        return database_url.strip()
    env_val = os.environ.get("HARNESS_DATABASE_URL", "").strip()
    return env_val or DEFAULT_DATABASE_URL


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    url = make_url(database_url)
    if url.get_backend_name() != "sqlite":
        return
    db_path = url.database
    if not db_path or db_path == ":memory:":
        return
    path_obj = Path(db_path)
    if not path_obj.is_absolute():
        path_obj = REPO_ROOT / path_obj
    path_obj.parent.mkdir(parents=True, exist_ok=True)


def create_db_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy 2.x engine configured for SQLite or PostgreSQL."""
    resolved_url = resolve_database_url(database_url)
    _ensure_sqlite_parent_dir(resolved_url)
    url = make_url(resolved_url)

    connect_args: dict[str, object] = {}
    if url.get_backend_name() == "sqlite":
        connect_args["check_same_thread"] = False

    engine = create_engine(
        resolved_url,
        connect_args=connect_args,
        future=True,
    )

    if url.get_backend_name() == "sqlite":
        is_memory = url.database in (None, "", ":memory:")

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection: object, _connection_record: object) -> None:
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
            cursor.execute("PRAGMA foreign_keys=ON")
            if not is_memory:
                cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a SQLAlchemy 2.x ``sessionmaker`` bound to ``engine``."""
    return sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
        class_=Session,
    )


def run_migrations(database_url: str | None = None) -> None:
    """Run ``alembic upgrade head`` programmatically against ``database_url``."""
    resolved_url = resolve_database_url(database_url)
    _ensure_sqlite_parent_dir(resolved_url)

    alembic_ini = REPO_ROOT / "alembic.ini"
    cfg = AlembicConfig(str(alembic_ini))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    cfg.attributes["sqlalchemy_url"] = resolved_url
    command.upgrade(cfg, "head")
