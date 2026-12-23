"""Tests for the DB layer — engine init, schema translate, create_all guardrail."""

import asyncio
import sqlite3
from contextlib import closing

import pytest

from ai_news import config, db
from ai_news.sources.seed import SEED_SOURCES


async def test_the_engine_fixture_has_every_table(engine):
    # Copied in from the database create_all made for the run (made_dbs).
    from sqlalchemy import text

    async with engine.connect() as conn:
        rows = await conn.execute(
            text("SELECT name FROM sqlite_master WHERE type='table'")
        )
        names = {r[0] for r in rows}
    assert {"subscribers", "sources", "items", "issues", "contact_messages"} <= names


async def test_schema_translate_applied(engine):
    # The ai_news schema must be translated away on SQLite (no 'ai_news.' prefix).
    opts = engine.get_execution_options()
    assert opts.get("schema_translate_map", {}).get(config.DB_SCHEMA) is None


def test_normalize_sqlite_url():
    assert db._normalize_sqlite_url("sqlite:///x.db") == "sqlite+aiosqlite:///x.db"
    assert db._normalize_sqlite_url("sqlite+aiosqlite:///x.db") == "sqlite+aiosqlite:///x.db"


async def test_init_db_requires_url(monkeypatch):
    # No explicit URL + no DATABASE_URL → fail fast, not a silent SQLite fallback.
    await db.dispose_db()
    monkeypatch.setattr(config, "DATABASE_URL", None)
    with pytest.raises(config.ConfigError, match="DATABASE_URL"):
        db.init_db()
    await db.dispose_db()


async def test_init_db_accepts_explicit_sqlite_url():
    # Tests pass an explicit sqlite:// URL, which bypasses the runtime guard.
    await db.dispose_db()
    engine = db.init_db("sqlite+aiosqlite:///:memory:")
    assert engine.dialect.name == "sqlite"
    await db.dispose_db()


def test_create_all_guardrail_blocks_prod_db():
    with pytest.raises(RuntimeError, match="prod-looking"):
        db._assert_create_all_is_safe("postgresql://u:p@host:5432/ainews_prod")


def test_create_all_guardrail_blocks_plain_non_dev_db():
    # No dev *or* prod marker → refused as non-dev.
    with pytest.raises(RuntimeError, match="non-dev database"):
        db._assert_create_all_is_safe("postgresql://u:p@host:5432/ainews_main")


def test_create_all_guardrail_allows_dev_db():
    # Should not raise for dev/test/staging-looking names or sqlite.
    db._assert_create_all_is_safe("postgresql://u:p@host:5432/dev_ainews_0")
    db._assert_create_all_is_safe("postgresql://u:p@host:5432/ai_news_dev_0")
    db._assert_create_all_is_safe("postgresql://u:p@host:5432/ainews_staging")
    db._assert_create_all_is_safe("sqlite+aiosqlite:///x.db")


def test_create_all_guardrail_prod_marker_overrides_dev():
    # A prod marker refuses even when a dev marker is also present.
    with pytest.raises(RuntimeError, match="prod-looking"):
        db._assert_create_all_is_safe("postgresql://u:p@host:5432/production_test_backup")


def test_create_all_guardrail_env_override(monkeypatch):
    monkeypatch.setenv("AINEWS_ALLOW_CREATE_ALL", "1")
    db._assert_create_all_is_safe("postgresql://u:p@host:5432/whatever_prod")


async def test_session_scope_commits(engine):
    from sqlalchemy import select

    from ai_news.models import Subscriber

    async with db.session_scope() as s:
        s.add(Subscriber(email="a@b.com", email_normalized="a@b.com"))
    # New scope sees the committed row.
    async with db.session_scope() as s:
        rows = (await s.execute(select(Subscriber))).scalars().all()
    assert len(rows) == 1


def test_every_route_commits_its_session_before_responding():
    """SUB-3 (2026-11-07 audit): since FastAPI 0.118 a yield dependency's exit
    code — get_session's commit — runs AFTER the response is sent unless the
    dependency is declared ``scope="function"``. The 0.116 → 0.162 bump (#883)
    silently flipped every route to "200 first, commit later": a failed
    commit on a Mailgun webhook then lost the write with no redelivery, and a
    form said "subscribed" for a row that never landed. Every session
    dependency, at any depth, must be function-scoped."""
    import server.main  # noqa: F401 — imports every feature module
    from ai_news import features
    from ai_news.db import get_session

    def _walk(dependant, where, found):
        for sub in dependant.dependencies:
            if sub.call is get_session:
                found.append((where, sub.scope))
            _walk(sub, where, found)

    found: list = []
    for feature in features.iter_features():
        if feature.router is None:
            continue
        for route in feature.router.routes:
            dependant = getattr(route, "dependant", None)
            if dependant is not None:
                _walk(dependant, f"{feature.name}:{route.path}", found)
    assert len(found) >= 20, found  # the scan really reached the routes
    wrong = [where for where, scope in found if scope != "function"]
    assert wrong == [], wrong


def test_the_app_fills_an_empty_database_with_what_the_tests_copy(tmp_path, monkeypatch, made_dbs):
    """The ``client`` fixture hands the app a database that has its tables and
    seed sources already, so this is the one test of a first start; it also
    holds the copy to what the app itself makes."""
    from fastapi.testclient import TestClient

    from server.main import app

    fresh = tmp_path / "fresh.db"
    monkeypatch.setattr(config, "DATABASE_URL", f"sqlite+aiosqlite:///{fresh}")
    asyncio.run(db.dispose_db())
    with TestClient(app) as c:
        assert c.get("/health").json()["checks"]["database"] == "ok"

    def contents(path):
        with closing(sqlite3.connect(path)) as conn:
            tables = conn.execute("SELECT name, sql FROM sqlite_master ORDER BY name").fetchall()
            rows = conn.execute("SELECT key, name, type, url, enabled, config FROM sources ORDER BY key").fetchall()
            cursors = conn.execute("SELECT count(*) FROM source_cursors").fetchone()
            return tables, rows, cursors

    made = contents(fresh)
    assert len(made[1]) == len(SEED_SOURCES) == made[2][0] > 100
    assert made == contents(made_dbs.seeded)
