"""Shared pytest fixtures.

All DB-backed tests run on SQLite (in-memory for async unit tests; a temp file
for the sync TestClient so it survives the worker thread). The shared engine is
disposed between tests so each starts clean.
"""

from __future__ import annotations

import asyncio
import shutil
import sys as _sys
from types import SimpleNamespace

import aiosqlite
import pytest
import pytest_asyncio

from ai_news import config, db
from ai_news.llm.provider import reset_provider


@pytest.fixture(autouse=True)
def _hermetic_llm(monkeypatch):
    """Keep the suite offline even when a real ANTHROPIC_API_KEY is in .env.

    Tests that specifically want a live provider re-set the key in their own
    body (their monkeypatch runs after this fixture). We also disable the
    Manifold tracking step by default so ``run_daily`` never reaches the live
    Manifold API; the Manifold tests opt back in and inject a fake client.
    Likewise we null the X Bearer token so the X adapter never reaches the live
    X API (the X tests set it explicitly and inject a fake transport), and the
    Mailgun env (read by MailgunClient at __init__) so the routes' best-effort
    sends — the /contact maintainer notify, the resubscribe-confirm email —
    log instead of hitting the live Mailgun API.
    """
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", None, raising=False)
    monkeypatch.setattr(config, "MANIFOLD_ENABLED", False, raising=False)
    monkeypatch.setattr(config, "X_API_BEARER_TOKEN", None, raising=False)
    # ...and the OpenRouter key, so the scouts/scoring never reach GPT-6 Luna
    # (the OpenRouter tests set it and inject a fake transport / chat).
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", None, raising=False)
    # A 403 in a fake transport must not reach the real curl_cffi fallback
    # (the fallback tests set it True and patch _browser_tls_get).
    monkeypatch.setattr(config, "BROWSER_TLS_FALLBACK", False, raising=False)
    # The assembly editor's web search defaults on everywhere since 2026-10-08
    # (models match production). Off here: with it on, assembly runs the tool
    # loop through the real client, which the many tests mocking ``_complete``
    # don't cover — the tests that exercise it set it True themselves.
    monkeypatch.setattr(config, "ASSEMBLY_WEB_SEARCH", False, raising=False)
    # A dev .env with AI_DEFAULT_MODEL (the cheap-run knob) would otherwise put
    # every stage default on that model; the override test sets it itself.
    monkeypatch.setattr(config, "DEFAULT_MODEL_OVERRIDE", "", raising=False)
    # Starlette's TestClient has no socket and reports the literal peer
    # "testclient"; the route tests play readers from distinct addresses
    # through it via X-Real-IP, so the suite lists it as a trusted proxy
    # (routes._trusted_proxy matches a non-IP entry by exact string).
    monkeypatch.setattr(config, "FORWARDED_ALLOW_IPS", ["127.0.0.1", "testclient"], raising=False)
    monkeypatch.delenv("MAILGUN_API_KEY", raising=False)
    # ...and the audio edition: no speech key (a dev .env may hold one, and a
    # render costs about a dollar), the feed not public, and the real backend
    # named, so a test that builds an episode has to choose the tone backend
    # and a temp AUDIO_DIR itself.
    monkeypatch.setattr(config, "ELEVENLABS_API_KEY", "", raising=False)
    monkeypatch.setattr(config, "AUDIO_TTS_BACKEND", "elevenlabs", raising=False)
    monkeypatch.setattr(config, "AUDIO_PUBLIC", False, raising=False)
    # ...and the engagement enrichers (LW GraphQL / Semantic Scholar), so a
    # test item on a real-looking lesswrong/arxiv URL can't reach the network;
    # the enrich tests opt back in with a fake transport.
    monkeypatch.setattr(config, "ENGAGEMENT_ENRICH_ENABLED", False, raising=False)
    # The MCP Events delivery loop starts with the app; every TestClient would
    # otherwise run one against its temp DB. The dispatch tests call
    # dispatch_once directly.
    monkeypatch.setattr(config, "MCP_EVENTS_DISPATCH", False, raising=False)
    # Likewise the comment-mail sweep, and no comment mail is sent (a dev .env
    # may switch it on): tests/test_comment_mail.py opts in with a fake client.
    monkeypatch.setattr(config, "COMMENT_NOTIFY_SWEEP_S", 0, raising=False)
    monkeypatch.setattr(config, "COMMENT_NOTIFY", False, raising=False)
    # A .env with the prod deadline floor would make every review-window test
    # depend on the wall clock; the floor tests opt back in explicitly.
    monkeypatch.setattr(config, "REVIEW_DEADLINE_LOCAL_TIME", "", raising=False)
    monkeypatch.setattr(config, "REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "", raising=False)
    # Funding and Fellowships' daily step fetches pages (a live item URL in a
    # fixture would be fetched) and its scout searches: inert unless a test
    # opts in (tests/test_funding_pipeline.py does, with a fake fetch).
    monkeypatch.setattr(config, "FUNDING_ENABLED", False, raising=False)
    monkeypatch.setattr(config, "FUNDING_SCOUT_ENABLED", False, raising=False)
    reset_provider()
    # The operational-anomaly ledger is process-global (like the provider's
    # cost ledger) — drain it so one test's noted failures can't leak into
    # another test's preview/revise assertions.
    from ai_news.anomalies import drain_anomalies

    drain_anomalies()


@pytest.fixture(autouse=True)
def _hermetic_signup_risk():
    """Clear the signup-risk in-process memories between tests and prime the
    Tor-exit cache (empty, far-future refresh) so the suite never fetches the
    live exit list. Risk tests re-prime with their own fake exit sets."""
    from ai_news import signup_risk

    signup_risk.reset_state(tor_exits=set())
    yield
    signup_risk.reset_state(tor_exits=set())


@pytest.fixture(autouse=True)
def _reset_process_state():
    """What the server keeps for the life of its process starts empty in every
    test: each route's rate limiter, found by type so that a new one is cleared
    too, and the search index, whose key (count and dates of the editions) two
    tests' databases can share."""
    from ai_news import mcp_events, webhooks
    from server import archive_routes
    from server.routes import _RateLimiter

    for name, module in list(_sys.modules.items()):
        if name.startswith("server."):
            for value in list(vars(module).values()):
                if isinstance(value, _RateLimiter):
                    value._hits.clear()
    archive_routes.reset_search_cache()
    mcp_events.reset_state()
    webhooks.set_transport_factory(None)
    yield
    webhooks.set_transport_factory(None)


@pytest.fixture(scope="session")
def made_dbs(tmp_path_factory):
    """Two databases made once a run, by the code the app runs when it starts on
    SQLite, for each test to have its own copy of: ``empty`` has the tables,
    ``seeded`` the seed sources too, as the app leaves it after its first start.
    Making them afresh for every test was nearly half the suite's time
    (2026-12-23)."""
    folder = tmp_path_factory.mktemp("made-dbs")
    made = SimpleNamespace(empty=folder / "empty.db", seeded=folder / "seeded.db")

    async def make():
        from ai_news.sources.seed import ensure_sources_seeded

        await db.dispose_db()
        db.init_db(f"sqlite+aiosqlite:///{made.empty}")
        await db.create_all()
        await db.dispose_db()
        shutil.copyfile(made.empty, made.seeded)
        db.init_db(f"sqlite+aiosqlite:///{made.seeded}")
        async with db.session_scope() as s:
            await ensure_sources_seeded(s)
        await db.dispose_db()

    asyncio.run(make())
    return made


@pytest_asyncio.fixture
async def engine(made_dbs):
    """Fresh in-memory SQLite engine + schema per test."""
    await db.dispose_db()
    reset_provider()
    db.init_db("sqlite+aiosqlite:///:memory:")
    async with aiosqlite.connect(made_dbs.empty) as made, db.get_engine().connect() as conn:
        await made.backup((await conn.get_raw_connection()).driver_connection)
    try:
        yield db.get_engine()
    finally:
        await db.dispose_db()
        reset_provider()


@pytest_asyncio.fixture
async def session(engine):
    """An AsyncSession bound to the per-test engine."""
    factory = db.get_session_factory()
    async with factory() as s:
        yield s


@pytest.fixture
def client(tmp_path, monkeypatch, made_dbs):
    """Sync TestClient over the real app, backed by a temp-file SQLite db.

    The app's lifespan initialises the engine, and finds the tables and seed
    sources there already; we just point DATABASE_URL at a throwaway copy and
    ensure no stale engine leaks in.
    """
    from fastapi.testclient import TestClient

    shutil.copyfile(made_dbs.seeded, tmp_path / "test.db")
    url = f"sqlite+aiosqlite:///{tmp_path / 'test.db'}"
    monkeypatch.setattr(config, "DATABASE_URL", url)
    reset_provider()
    asyncio.run(db.dispose_db())

    from server.main import app

    with TestClient(app) as c:
        yield c

    asyncio.run(db.dispose_db())
    reset_provider()


@pytest.fixture
def public_dns(monkeypatch):
    """Webhook callbacks (ai_news/webhooks.py) resolve without DNS: every host
    maps to one public address unless a test sets ``public_dns[host]``."""
    from ai_news import webhooks

    answers = {"default": ["93.184.216.34"]}

    async def fake(host):
        return answers.get(host, answers["default"])

    monkeypatch.setattr(webhooks, "_getaddrinfo", fake)
    return answers


@pytest.fixture
def webhook_capture(public_dns):
    """Route every outbound webhook through a mock transport. Records each
    request; ``respond(request)`` answers it — by default it echoes an MCP
    Events verification challenge and accepts everything else with a 200."""
    import json as _json

    import httpx

    from ai_news import webhooks

    class Capture:
        def __init__(self):
            self.requests = []
            self.respond = self.echo

        @staticmethod
        def echo(request):
            body = _json.loads(request.content or b"{}")
            if body.get("type") == "verification":
                return httpx.Response(200, json={"challenge": body["challenge"]})
            return httpx.Response(200, json={"ok": True})

        @property
        def events(self):
            return [_json.loads(r.content) for r in self.requests
                    if _json.loads(r.content).get("type") != "verification"]

        @property
        def verifications(self):
            return [r for r in self.requests if _json.loads(r.content).get("type") == "verification"]

    cap = Capture()

    def handler(request):
        cap.requests.append(request)
        return cap.respond(request)

    webhooks.set_transport_factory(lambda: httpx.MockTransport(handler))
    yield cap
    webhooks.set_transport_factory(None)


# --- Item placement invariant (docs/state-machines.md, ITEM-8) ---------------
# `issue_id` set => INCLUDED, and `position` set <=> `issue_id` set. Not a DB
# CHECK on purpose: an UPDATE of any pre-existing odd row in prod (a raw-feed
# stamp, say) would re-check it and abort the run. Instead every product
# writer the suite exercises is held to it: a flush of an Item whose status /
# issue_id / position was last assigned by code under ai_news/ or server/
# fails the test if the three are unpaired. Assignments made by a test
# (fixtures build placements by hand, odd ones on purpose) aren't judged, and
# a writer that uses a Core UPDATE isn't seen.

import os as _os
import weakref as _weakref

_product_placed: "_weakref.WeakSet" = _weakref.WeakSet()


def item_pairing_problem(item) -> str | None:
    from ai_news.models import ItemStatus

    if item.issue_id is not None and item.status != ItemStatus.INCLUDED:
        return f"attached to an issue but {item.status}"
    if (item.position is None) != (item.issue_id is None):
        return "position and issue_id not set together"
    return None


def _code_dirs():
    import sqlalchemy

    import ai_news
    import server

    product = tuple(_os.path.dirname(m.__file__) + _os.sep for m in (ai_news, server))
    return product, _os.path.dirname(sqlalchemy.__file__) + _os.sep


def _note_placement_write(target, value, oldvalue, initiator):
    """Attribute ``set`` hook: remember the Item when the assignment came from
    product code (the first frame outside SQLAlchemy's own)."""
    product, orm = _CODE_DIRS
    frame = _sys._getframe(1)
    while frame is not None and (
        frame.f_code.co_filename.startswith(orm) or frame.f_code.co_filename.startswith("<")
    ):
        frame = frame.f_back
    if frame is not None and frame.f_code.co_filename.startswith(product):
        _product_placed.add(target)


def _guard_item_pairing(session, flush_context, instances):
    from ai_news.models import Item

    for obj in [*session.new, *session.dirty]:
        if not isinstance(obj, Item) or obj not in _product_placed:
            continue
        _product_placed.discard(obj)
        problem = item_pairing_problem(obj)
        if problem:
            raise AssertionError(
                f"ITEM-8 placement invariant: an Item write left {obj.url!r} {problem} "
                f"(status={obj.status}, issue_id={obj.issue_id}, position={obj.position})"
            )


def _install_item_pairing_guard():
    from sqlalchemy import event
    from sqlalchemy.orm import Session

    from ai_news.models import Item

    for attr in (Item.status, Item.issue_id, Item.position):
        if not event.contains(attr, "set", _note_placement_write):
            event.listen(attr, "set", _note_placement_write)
    if not event.contains(Session, "before_flush", _guard_item_pairing):
        event.listen(Session, "before_flush", _guard_item_pairing)


_CODE_DIRS = _code_dirs()
_install_item_pairing_guard()
