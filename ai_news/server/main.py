"""FastAPI application entry point for ai_news.

Mirrors by-your-hand / qa-bot: a single app, a ``lifespan`` that initialises the
DB engine, static files mounted at ``/static``, and feature routers mounted via
the feature registry. Run directly (``python -m server.main``) or, in dev, via
``dev_server.py`` (watchfiles auto-reload).
"""

from __future__ import annotations

import importlib
import logging
import mimetypes
import os
import pkgutil
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import HTMLResponse
from fastapi.routing import APIRoute
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from ai_news import config
from ai_news.db import create_all, dispose_db, init_db
from ai_news.features import (
    install_features,
    iter_features,
    run_shutdown_hooks,
    run_startup_hooks,
)
import server
from server import FONT_CACHE_CONTROL, STATIC_CACHE_CONTROL, STATIC_DIR, templates

# Import feature modules for their registration side effects.
from server import admin, routes  # noqa: F401
from server import archive_routes  # noqa: F401
from server import audio_routes  # noqa: F401
from server import comments_routes  # noqa: F401
from server import legal_routes  # noqa: F401
from server import mcp_routes  # noqa: F401
from server import rawfeed_routes  # noqa: F401
from server import review_routes  # noqa: F401
from server import sources_routes  # noqa: F401
from server import tips_routes  # noqa: F401

# Features only the maintainer's own deployment has, if any: each is one
# module named own_*.py, which the public copy of this code leaves out.
for _module in pkgutil.iter_modules(server.__path__):
    if _module.name.startswith("own_"):
        importlib.import_module(f"server.{_module.name}")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("ai_news.server")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()  # raises ConfigError if DATABASE_URL is unset — no SQLite fallback
    # On SQLite (the test suite) create tables + seed sources so the app is
    # usable without migrations. Postgres is provisioned via `alembic upgrade head`.
    if config.is_sqlite():
        await create_all()
        from ai_news.db import session_scope
        from ai_news.sources.seed import ensure_sources_seeded

        async with session_scope() as session:
            await ensure_sources_seeded(session)
    await run_startup_hooks(app)
    logger.info(
        "ai_news up on %s:%s | db=%s | llm=%s",
        config.API_HOST, config.API_PORT,
        "sqlite" if config.is_sqlite() else "postgres",
        "claude" if config.has_llm() else "stub",
    )
    yield
    await run_shutdown_hooks(app)
    await dispose_db()


def _hide_private_routes_from_schema() -> None:
    """/openapi.json and /docs are public, and they describe the public JSON
    API only: the ops panel, the Mailgun webhooks and the HTML pages are not
    part of it (until 2026-11-11 the schema listed all 13 admin routes). One
    rule, applied as the routers are mounted, so a new page or admin route is
    covered without remembering a per-route flag.

    Set on each feature router's own routes BEFORE they are included: older
    FastAPI copies a route (and this flag) at ``include_router``, and 0.16x
    keeps a reference to the router, so ``app.routes`` is the wrong place to
    look on either."""
    for feature in iter_features():
        for route in feature.router.routes if feature.router is not None else ():
            if isinstance(route, APIRoute) and (
                route.path.startswith(("/admin", "/webhooks"))
                or route.response_class is HTMLResponse
            ):
                route.include_in_schema = False


app = FastAPI(title="Integuide AI News", version="0.1.0", lifespan=lifespan)
# Before install_features (below) mounts the routers.
_hide_private_routes_from_schema()
# Some platforms/Python builds don't register woff2 in the system mime map, which
# makes StaticFiles fall back to application/octet-stream for our self-hosted
# fonts. Register it explicitly so they're always served as font/woff2.
mimetypes.add_type("font/woff2", ".woff2")


class CachedStaticFiles(StaticFiles):
    """StaticFiles plus a Cache-Control header on every hit (200 and 304)."""

    async def get_response(self, path: str, scope):  # type: ignore[override]
        response = await super().get_response(path, scope)
        if response.status_code in (200, 304):
            response.headers["Cache-Control"] = (
                FONT_CACHE_CONTROL if path.endswith(".woff2") else STATIC_CACHE_CONTROL
            )
        return response


app.mount("/static", CachedStaticFiles(directory=STATIC_DIR), name="static")
install_features(app)


# Paths whose clients are programs. They keep FastAPI's JSON error whatever
# their Accept header says.
_MACHINE_PREFIXES = ("/api", "/admin/api", "/mcp", "/webhooks", "/.well-known")


def _wants_page(request: Request) -> bool:
    """A person's browser asking for a page: it accepts ``text/html`` by name
    (``*/*`` alone is curl, a script, a feed reader) at a path people visit."""
    path = request.url.path
    if any(path == prefix or path.startswith(prefix + "/") for prefix in _MACHINE_PREFIXES):
        return False
    return "text/html" in request.headers.get("accept", "").lower()


@app.exception_handler(StarletteHTTPException)
async def not_found_page(request: Request, exc: StarletteHTTPException):
    """A mistyped or stale link (404), or a browser GET of a POST-only address
    (405), shows the site's not-found page with the way home. Until 2026-11-11
    it showed ``{"detail":"Not Found"}``. The status and headers are unchanged,
    and every other error or client gets FastAPI's own JSON answer."""
    if exc.status_code in (404, 405) and _wants_page(request):
        return HTMLResponse(
            templates.not_found_page(), status_code=exc.status_code, headers=exc.headers,
        )
    return await http_exception_handler(request, exc)


def main() -> None:
    import uvicorn

    running_under_dev_server = os.environ.get("AINEWS_DEV_SERVER") == "1"
    uvicorn.run(
        "server.main:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=config.ENVIRONMENT == "development" and not running_under_dev_server,
        proxy_headers=True,
        # The same trusted-proxy list routes._client_ip honours X-Real-IP from.
        forwarded_allow_ips=config.FORWARDED_ALLOW_IPS,
        # No per-request access log. uvicorn's default writes each request's
        # client IP (the reader's, via X-Forwarded-For) and full URL (search
        # terms, unsubscribe tokens) to stdout, i.e. journald, which keeps it
        # with no 14-day bound. /privacy promises request logs are deleted
        # after 14 days; nginx's access log is that log (it's what monitoring
        # reads). App errors still reach journald. (/check-legal, 2026-11-07)
        access_log=False,
    )


if __name__ == "__main__":
    main()
