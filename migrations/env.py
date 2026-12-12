"""Alembic migration environment supporting SQLite and PostgreSQL URLs."""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from db.models import Base
from db.session import _ensure_sqlite_parent_dir, resolve_database_url

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _get_url() -> str:
    attr_url = config.attributes.get("sqlalchemy_url")
    if isinstance(attr_url, str) and attr_url.strip():
        return attr_url.strip()
    return resolve_database_url()


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = _get_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=url.startswith("sqlite"),
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    url = _get_url()
    _ensure_sqlite_parent_dir(url)
    configuration = config.get_section(config.config_ini_section, {})
    configuration["sqlalchemy.url"] = url

    connectable = engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        is_sqlite = url.startswith("sqlite")
        if is_sqlite:
            # SQLite ignores PRAGMA foreign_keys changes inside an open transaction.
            # Disable outside the migration transaction so batch_alter_table rebuilds
            # do not cascade-delete child rows, then verify and restore in finally.
            connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
            if connection.in_transaction():
                connection.commit()

        try:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                render_as_batch=is_sqlite,
            )

            with context.begin_transaction():
                context.run_migrations()

            if is_sqlite:
                if connection.in_transaction():
                    connection.commit()
                violations = connection.exec_driver_sql("PRAGMA foreign_key_check").fetchall()
                if violations:
                    raise RuntimeError(
                        f"SQLite foreign_key_check detected integrity violations: {violations!r}"
                    )
        finally:
            if is_sqlite:
                if connection.in_transaction():
                    connection.rollback()
                connection.exec_driver_sql("PRAGMA foreign_keys=ON")


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
