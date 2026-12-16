"""Database engine + session management for ai_news.

Reuses the shared declarative ``Base`` from ``integuide.db`` (so our models
share its metadata and migration tooling) but wraps engine/session creation to
support **both** Postgres (production, via integuide's asyncpg + SSL handling)
and SQLite (local dev / tests, via aiosqlite).

All ai_news tables live in the ``ai_news`` Postgres schema. SQLite has no real
schema support, so we attach a ``schema_translate_map`` that rewrites the
``ai_news`` (and ``shared``) schemas to the default — models keep
``schema="ai_news"`` and the same code runs unchanged on both engines.
"""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

# Re-export the shared Base so models import it from one place.
from integuide.db import Base  # noqa: F401

from ai_news import config

logger = logging.getLogger(__name__)

# Schemas in Base.metadata that don't exist as real schemas on SQLite.
_SQLITE_SCHEMA_TRANSLATE = {config.DB_SCHEMA: None, "shared": None}

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def _normalize_sqlite_url(url: str) -> str:
    if url.startswith("sqlite://") and "+aiosqlite" not in url:
        return url.replace("sqlite://", "sqlite+aiosqlite://", 1)
    return url


def init_db(database_url: str | None = None, **kwargs) -> AsyncEngine:
    """Create the engine + session factory. Idempotent within a process.

    Postgres URLs are delegated to ``integuide.db.init_engine`` (asyncpg + SSL).
    SQLite URLs get an aiosqlite engine with the schema-translate map applied.
    Raises ``config.ConfigError`` when no URL is passed and ``DATABASE_URL`` is
    unset (no SQLite fallback at runtime).
    """
    global _engine, _session_factory
    if _engine is not None:
        return _engine

    # No silent SQLite fallback: an explicit URL (tests pass sqlite://) wins,
    # otherwise require_database() returns DATABASE_URL or raises ConfigError.
    url = database_url or config.require_database()

    if url.startswith("sqlite"):
        url = _normalize_sqlite_url(url)
        engine_kwargs: dict = {"connect_args": {"check_same_thread": False}}
        if ":memory:" in url:
            # A single shared connection so in-memory tables persist across the
            # session's checkouts (used by tests).
            engine_kwargs["poolclass"] = StaticPool
        engine_kwargs.update(kwargs)
        engine = create_async_engine(url, **engine_kwargs)
        engine = engine.execution_options(schema_translate_map=_SQLITE_SCHEMA_TRANSLATE)
        _engine = engine
    else:
        from integuide.db import init_engine as integuide_init_engine

        _engine = integuide_init_engine(url, **kwargs)

    _session_factory = async_sessionmaker(
        _engine, class_=AsyncSession, expire_on_commit=False
    )
    logger.info("ai_news DB initialised (%s)", "sqlite" if url.startswith("sqlite") else "postgres")
    return _engine


def get_engine() -> AsyncEngine:
    if _engine is None:
        raise RuntimeError("Engine not initialised. Call init_db() first.")
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    # Mirror get_engine(): refuse to lazily auto-init. Every runtime caller
    # (server lifespan, run_daily, the pipeline) calls init_db() first, so a
    # None factory here means a real ordering bug — surface it, don't paper over
    # it by silently building a second engine from config defaults.
    if _session_factory is None:
        raise RuntimeError("Session factory not initialised. Call init_db() first.")
    return _session_factory


async def dispose_db() -> None:
    """Dispose the engine and reset the factory. Call at app shutdown."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _session_factory = None


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency: yields a session, commits on success, rolls back on error.

    Always declare it ``Depends(get_session, scope="function")``. Since
    FastAPI 0.118 a yield dependency's exit code runs AFTER the response is
    sent unless it is function-scoped, so the client (or Mailgun, which then
    never redelivers) would get a 200 for writes whose commit later fails.
    ``tests/test_db.py`` scans every route for it (2026-11-07 audit, SUB-3).
    """
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


@asynccontextmanager
async def session_scope() -> AsyncGenerator[AsyncSession, None]:
    """Context-manager session for scripts / the pipeline (outside FastAPI)."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


def _assert_create_all_is_safe(url: str) -> None:
    """Refuse ``create_all`` against a prod-looking Postgres database.

    Dev and prod may share one managed Postgres cluster (separate databases),
    so a mis-set ``DATABASE_URL`` could otherwise scribble tables into prod.
    SQLite is always fine; Postgres is allowed only when the database name
    looks like a dev/test/staging DB, or ``AINEWS_ALLOW_CREATE_ALL=1`` is set.
    Production always provisions schema via ``alembic upgrade head`` instead.
    """
    import os
    from urllib.parse import urlparse

    if url.startswith("sqlite"):
        return
    if os.getenv("AINEWS_ALLOW_CREATE_ALL") == "1":
        return
    dbname = (urlparse(url).path or "").lstrip("/").lower()
    # Hard denylist first — a prod marker anywhere refuses, even if a dev marker
    # is also present (e.g. "production_test_backup").
    if any(m in dbname for m in ("prod", "production", "live")):
        raise RuntimeError(
            f"Refusing create_all() against prod-looking database {dbname!r}. "
            "Production schema is provisioned via 'alembic upgrade head' only."
        )
    # Then require a dev marker (substring, so 'ai_news_dev_0' qualifies).
    if not any(m in dbname for m in ("dev", "test", "staging", "local", "sandbox")):
        raise RuntimeError(
            f"Refusing create_all() against non-dev database {dbname!r}. "
            "Use 'alembic upgrade head' for provisioning, or set "
            "AINEWS_ALLOW_CREATE_ALL=1 to override."
        )


async def create_all() -> None:
    """Create ai_news tables directly (dev / test convenience; prod uses alembic).

    Only creates tables defined in ai_news's metadata; on Postgres it first
    ensures the ``ai_news`` schema exists. Dialect is read from the live engine
    (not global config), so it's correct even if DATABASE_URL points elsewhere.
    """
    from sqlalchemy import text

    engine = get_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    _assert_create_all_is_safe("sqlite://" if is_sqlite else str(engine.url))
    tables = [t for t in Base.metadata.tables.values() if t.schema == config.DB_SCHEMA]
    async with engine.begin() as conn:
        if not is_sqlite:
            await conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{config.DB_SCHEMA}"'))
        await conn.run_sync(Base.metadata.create_all, tables=tables)
