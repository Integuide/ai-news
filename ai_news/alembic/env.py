"""Alembic environment for ai_news.

ai_news manages its own migration history, isolated to the ``ai_news`` schema.
Works against both Postgres (production) and SQLite (local verification) — on
SQLite the ``ai_news`` schema is translated to the default schema.

The shared package's tables (``shared.accounts`` etc.) are deliberately ignored
here via ``include_object`` so autogenerate never touches them.
"""

import asyncio
from logging.config import fileConfig

from alembic import context
from dotenv import load_dotenv
from sqlalchemy import pool, text
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

load_dotenv()

# Import models so Base.metadata is populated, and reuse the configured URL.
from ai_news import config  # noqa: E402
from ai_news import models  # noqa: E402,F401
from ai_news.db import Base, _normalize_sqlite_url  # noqa: E402

alembic_config = context.config

if alembic_config.config_file_name is not None:
    fileConfig(alembic_config.config_file_name)

target_metadata = Base.metadata

SCHEMA = config.DB_SCHEMA
IS_SQLITE = config.is_sqlite()


def _db_url() -> str:
    # require_database() raises a clear ConfigError if DATABASE_URL is unset,
    # rather than an opaque AttributeError on None.startswith().
    url = config.require_database()
    if url.startswith("sqlite"):
        return _normalize_sqlite_url(url)
    # Reuse integuide's asyncpg/SSL-aware URL conversion.
    from integuide.db.engine import _make_async_url

    return _make_async_url(url)


def _include_object(obj, name, type_, reflected, compare_to):
    """Only manage objects in the ai_news schema (ignore shared.* and others)."""
    if type_ == "table":
        return obj.schema in (SCHEMA, None)
    return True


def _configure(connection: Connection | None = None, *, offline: bool = False) -> None:
    opts = dict(
        target_metadata=target_metadata,
        include_object=_include_object,
        include_schemas=not IS_SQLITE,
        version_table="alembic_version_ainews",
        version_table_schema=None if IS_SQLITE else SCHEMA,
        compare_type=True,
    )
    if offline:
        context.configure(url=_db_url(), literal_binds=True, dialect_opts={"paramstyle": "named"}, **opts)
    else:
        context.configure(connection=connection, **opts)


def run_migrations_offline() -> None:
    _configure(offline=True)
    with context.begin_transaction():
        context.run_migrations()


def _do_run_migrations(connection: Connection) -> None:
    if IS_SQLITE:
        # No real schemas on SQLite — translate ai_news away.
        connection = connection.execution_options(
            schema_translate_map={SCHEMA: None, "shared": None}
        )
    else:
        connection.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{SCHEMA}"'))
    _configure(connection)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    # Reuse integuide's SSL handling for managed Postgres (sslmode=require).
    connect_args = {}
    if not IS_SQLITE:
        from integuide.db.engine import _build_ssl_args

        connect_args = _build_ssl_args(config.DATABASE_URL)
    engine = create_async_engine(_db_url(), poolclass=pool.NullPool, connect_args=connect_args)
    async with engine.connect() as connection:
        await connection.run_sync(_do_run_migrations)
        await connection.commit()
    await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
