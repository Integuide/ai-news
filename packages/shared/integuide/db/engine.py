"""Async SQLAlchemy engine singleton."""

import logging
import ssl
from urllib.parse import parse_qs, urlencode, urlparse

from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

logger = logging.getLogger(__name__)

_engine: AsyncEngine | None = None


def _make_async_url(url: str) -> str:
    """Convert postgresql:// to postgresql+asyncpg:// and strip sslmode.

    asyncpg does not accept ``sslmode`` as a query parameter — SSL is
    configured via ``connect_args`` (see ``_build_ssl_args``).  Leaving
    ``sslmode`` in the URL causes a ``TypeError`` at connect time, so we
    strip it here.
    """
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
    elif url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+asyncpg://", 1)

    # Remove sslmode query param — asyncpg doesn't understand it
    parsed = urlparse(url)
    query_params = parse_qs(parsed.query)
    if "sslmode" not in query_params:
        # Nothing to strip, so hand the URL back untouched: rebuilding it is
        # not lossless (``urlparse("sqlite+aiosqlite://").geturl()`` drops the
        # ``//``, and SQLAlchemy can't parse what is left).
        return url
    query_params.pop("sslmode", None)
    # Rebuild query string (parse_qs returns lists; flatten single values)
    new_query = urlencode({k: v[0] if len(v) == 1 else v for k, v in query_params.items()})
    cleaned = parsed._replace(query=new_query)
    return cleaned.geturl()


def _build_ssl_args(url: str) -> dict:
    """Build connect_args for SSL based on sslmode in the URL."""
    parsed = urlparse(url)
    query_params = parse_qs(parsed.query)
    sslmode = query_params.get("sslmode", [None])[0]

    if sslmode in ("require", "verify-ca", "verify-full"):
        ssl_ctx = ssl.create_default_context()
        if sslmode == "require":
            # Encrypts connection but doesn't verify server certificate.
            # Standard for managed databases (e.g. DigitalOcean).
            ssl_ctx.check_hostname = False
            ssl_ctx.verify_mode = ssl.CERT_NONE
        return {"ssl": ssl_ctx}
    return {}


def init_engine(database_url: str, **kwargs) -> AsyncEngine:
    """Create and store the async engine singleton.

    Converts postgresql:// URLs to use asyncpg driver and handles
    SSL context for managed databases.
    """
    global _engine
    if _engine is not None:
        raise RuntimeError("Engine already initialized. Call dispose_engine() first.")

    async_url = _make_async_url(database_url)
    ssl_args = _build_ssl_args(database_url)

    defaults: dict = {
        "pool_pre_ping": True,
    }
    # pool_size/max_overflow only apply to QueuePool (the default).
    # Custom poolclass (e.g. StaticPool, NullPool) may not accept them.
    if "poolclass" not in kwargs:
        defaults["pool_size"] = 5
        defaults["max_overflow"] = 10
    defaults.update(kwargs)

    if ssl_args:
        connect_args = defaults.pop("connect_args", {})
        connect_args.update(ssl_args)
        defaults["connect_args"] = connect_args

    _engine = create_async_engine(async_url, **defaults)

    parsed = urlparse(database_url)
    logger.info(f"Database engine created: {parsed.hostname}:{parsed.port or 5432}")
    return _engine


def get_engine() -> AsyncEngine:
    """Get the current engine. Raises if not initialized."""
    if _engine is None:
        raise RuntimeError("Engine not initialized. Call init_engine() first.")
    return _engine


async def dispose_engine() -> None:
    """Dispose the engine and release all connections.

    Also resets the cached session factory so it picks up
    a new engine if init_engine() is called again.
    """
    global _engine
    if _engine is not None:
        await _engine.dispose()
        _engine = None

        # Reset session factory so it doesn't hold a stale engine reference
        from integuide.db.session import reset_factory
        reset_factory()

        logger.info("Database engine disposed")
