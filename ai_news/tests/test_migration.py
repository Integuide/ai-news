"""The alembic migration must upgrade and downgrade cleanly on SQLite.

This proves the hand-written migration matches reality and that the schema
translate (ai_news → default) works under alembic too — our cheap stand-in for
Postgres provisioning, which can't run in the sandbox.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _alembic(args, db_file):
    env = {
        "PATH": __import__("os").environ["PATH"],
        "DATABASE_URL": f"sqlite+aiosqlite:///{db_file}",
    }
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60,
    )


def test_migration_upgrade_and_downgrade(tmp_path):
    db_file = tmp_path / "mig.db"

    up = _alembic(["upgrade", "head"], db_file)
    assert up.returncode == 0, up.stderr

    import sqlite3

    con = sqlite3.connect(db_file)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    issue_cols = {r[1] for r in con.execute("PRAGMA table_info(issues)")}
    item_cols = {r[1] for r in con.execute("PRAGMA table_info(items)")}
    subscriber_cols = {r[1] for r in con.execute("PRAGMA table_info(subscribers)")}
    usage_cols = {r[1] for r in con.execute("PRAGMA table_info(llm_usage)")}
    note_cols = {r[1] for r in con.execute("PRAGMA table_info(author_notes)")}
    note_sql = con.execute(
        "SELECT sql FROM sqlite_master WHERE name='author_notes'"
    ).fetchone()[0]
    con.close()
    assert {
        "subscribers", "sources", "source_cursors", "items", "issues",
        "contact_messages", "review_comments",
        # 0003 added the Manifold monitor tables.
        "manifold_markets", "manifold_snapshots", "manifold_swings",
        # 0005 added the subscriber-lifecycle event log.
        "subscriber_events",
        # 0034 added the MCP Events subscriptions (the ChatGPT plugin).
        "mcp_event_subscriptions",
        # 0037 added the audio edition's episodes.
        "audio_episodes",
        # 0038 added reader comments and their authors.
        "comment_authors", "comments",
        # 0042 added Funding and Fellowships' opportunities and leads.
        "funding_opportunities", "funding_leads",
        # 0043 added the record of the comment emails to the maintainer.
        "comment_notices",
    } <= tables
    assert "alembic_version_ainews" in tables
    # 0002 added the review columns to issues.
    assert {"review_sent_at", "review_token"} <= issue_cols
    # 0009 added the closing-section columns (Claude's Vibes + the Lighter Side)
    # to issues, and the scorer's lighter_side flag to items.
    assert {"vibes", "lighter_side"} <= issue_cols
    # 0032 added the Notable AI Releases register to issues.
    assert "releases" in issue_cols
    # 0042 added the edition's Funding and Fellowships snapshot to issues.
    assert "funding" in issue_cols
    # 0045 added what an edition adds to a past release on /releases.
    assert "release_updates" in issue_cols
    # 0033 added Claude's Vibes' inline-link spans to issues.
    assert "vibes_spans" in issue_cols
    assert "lighter_side" in item_cols
    # 0011 added the editor's recommended-reading flag to items.
    assert "recommended" in item_cols
    # 0013 added the confirm-to-return columns to subscribers.
    assert {"confirm_token", "confirm_sent_at"} <= subscriber_cols
    # 0015 added the retrospective check-in sections to issues (renumbered from
    # 0013 at the master merge — 0013_resubscribe_confirm/0014_tips landed first).
    assert "checkins" in issue_cols
    # 0022 added the run's operational-anomaly ledger to issues.
    assert "ops_notes" in issue_cols
    # 0023 added the editor's article-read count to the LLM cost ledger.
    assert "web_fetch_requests" in usage_cols
    # 0025 added the blurb's inline-link spans to items.
    assert "blurb_spans" in item_cols
    # 0027: one note per co-author (unique per item+recipient), the HTML
    # part, and the maintainer's approval reply.
    assert {"body_html", "approval_reply"} <= note_cols
    assert "uq_author_notes_item_recipient" in note_sql
    assert "uq_author_notes_item_id" not in note_sql
    # 0035: one live edition per run_date, and the reply's Message-Id.
    con = sqlite3.connect(db_file)
    index_sql = {
        r[0]: r[1] or "" for r in con.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='index'"
        )
    }
    comment_cols = {r[1] for r in con.execute("PRAGMA table_info(review_comments)")}
    con.close()
    assert "in_review" in index_sql["ux_issues_live_run_date"]
    assert "2026-06-14" in index_sql["ux_issues_live_run_date"]
    assert "message_id" in comment_cols
    assert "ux_review_comments_message_id" in index_sql
    # 0036: corrections to a sent edition, and a correction reply's attempts.
    assert "corrections" in issue_cols
    assert "attempts" in comment_cols

    _assert_models_match_migrated_schema(db_file)

    down = _alembic(["downgrade", "base"], db_file)
    assert down.returncode == 0, down.stderr

    con = sqlite3.connect(db_file)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    con.close()
    assert "subscribers" not in tables


def test_migration_0031_rewrites_goodfire_host_without_tripping_the_url_unique(tmp_path):
    """The 2026-09-18 retro moved the ``goodfire`` row from goodfire.ai to
    goodfire.com. Ingest dedups on the exact stored URL and the blog index is
    undated, so every stored .ai post would re-ingest as NEW under the new
    host; 0031 rewrites url + external_id at deploy. Both spellings of the
    old host move; a row whose .com twin already exists (a tip stored the
    new form first) is left alone rather than violating ``uq_items_url``;
    every other host is untouched; and a re-run changes nothing."""
    import sqlite3
    import uuid

    db_file = tmp_path / "mig.db"
    up = _alembic(["upgrade", "0030_issue_icymi"], db_file)
    assert up.returncode == 0, up.stderr

    rows = {
        "www": "https://www.goodfire.ai/blog/our-series-b",
        "bare": "https://goodfire.ai/blog/paper",
        "old_collides": "https://www.goodfire.ai/research/reward-hacking-activation-monitors",
        "new_exists": "https://www.goodfire.com/research/reward-hacking-activation-monitors",
        "other": "https://www.anthropic.com/news/goodfire.ai-partnership",
    }
    con = sqlite3.connect(db_file)
    for url in rows.values():
        con.execute(
            "INSERT INTO items (id, url, external_id, title, categories, status) "
            "VALUES (?, ?, ?, 't', '{}', 'new')",
            (uuid.uuid4().hex, url, url),
        )
    con.commit()
    con.close()

    for _ in range(2):  # idempotent: the second pass is a no-op
        up = _alembic(["upgrade", "head"], db_file)
        assert up.returncode == 0, up.stderr
        con = sqlite3.connect(db_file)
        stored = {u: e for u, e in con.execute("SELECT url, external_id FROM items")}
        con.close()
        assert set(stored) == {
            "https://www.goodfire.com/blog/our-series-b",
            "https://www.goodfire.com/blog/paper",
            rows["old_collides"],  # kept: its .com twin already exists
            rows["new_exists"],
            rows["other"],  # another host mentioning goodfire.ai in its PATH only
        }
        assert all(e == u for u, e in stored.items())  # external_id moved with url


def _assert_models_match_migrated_schema(db_file) -> None:
    """Every model table/column/named index must exist in the migrated schema
    and vice versa (names + nullability; SQLite type affinities differ from
    Postgres, so types are not compared). A column added to ``models.py``
    without a migration — or a migration column the model forgot — fails here
    instead of at the first prod query after deploy."""
    import sqlite3

    from ai_news import config
    from ai_news import models  # noqa: F401 — populates Base.metadata
    from ai_news.db import Base

    con = sqlite3.connect(db_file)
    try:
        db_tables = {
            r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        } - {"alembic_version_ainews", "sqlite_sequence"}
        model_tables = {
            t.name: t for t in Base.metadata.tables.values() if t.schema == config.DB_SCHEMA
        }
        assert db_tables == set(model_tables), (
            f"only in migrations: {sorted(db_tables - set(model_tables))}; "
            f"only in models: {sorted(set(model_tables) - db_tables)}"
        )
        for name, table in sorted(model_tables.items()):
            db_cols = {r[1]: not r[3] for r in con.execute(f"PRAGMA table_info({name})")}
            model_cols = {c.name: c.nullable for c in table.columns}
            assert db_cols == model_cols, (
                f"{name}: only in migrations "
                f"{sorted(set(db_cols) - set(model_cols))}; only in models "
                f"{sorted(set(model_cols) - set(db_cols))}; nullability differs on "
                f"{sorted(c for c in set(db_cols) & set(model_cols) if db_cols[c] != model_cols[c])}"
            )
            # Named indexes (unique constraints become anonymous autoindexes on
            # SQLite, so only explicitly named Index() objects are compared).
            db_idx = {
                r[1] for r in con.execute(f"PRAGMA index_list({name})")
                if not r[1].startswith("sqlite_autoindex")
            }
            model_idx = {i.name for i in table.indexes}
            assert db_idx == model_idx, (
                f"{name}: indexes only in migrations {sorted(db_idx - model_idx)}; "
                f"only in models {sorted(model_idx - db_idx)}"
            )
    finally:
        con.close()


def test_migration_0035_refuses_a_live_duplicate_and_ignores_pre_floor_history(tmp_path):
    """0035's partial unique index (one IN_REVIEW/SENT issue per run_date)
    would fail half-way on duplicate rows, so the upgrade checks first and
    names the dates. Rows before the 2026-06-14 floor (unseen early data) are
    outside the index and never block it."""
    import sqlite3
    import uuid

    def _seed(db_file, rows):
        con = sqlite3.connect(db_file)
        for run_date, status in rows:
            con.execute(
                "INSERT INTO issues (id, run_date, status, item_count, recipient_count, "
                "created_at, updated_at) "
                "VALUES (?, ?, ?, 0, 0, '2026-11-07', '2026-11-07')",
                (uuid.uuid4().hex, run_date, status),
            )
        con.commit()
        con.close()

    clean = tmp_path / "clean.db"
    assert _alembic(["upgrade", "0034_mcp_event_subscriptions"], clean).returncode == 0
    _seed(clean, [("2026-06-01", "sent"), ("2026-06-01", "sent"),  # pre-floor: allowed
                  ("2026-07-01", "sent"), ("2026-07-01", "assembled")])
    up = _alembic(["upgrade", "head"], clean)
    assert up.returncode == 0, up.stderr

    dirty = tmp_path / "dirty.db"
    assert _alembic(["upgrade", "0034_mcp_event_subscriptions"], dirty).returncode == 0
    _seed(dirty, [("2026-07-01", "sent"), ("2026-07-01", "in_review")])
    up = _alembic(["upgrade", "head"], dirty)
    assert up.returncode != 0
    assert "2026-07-01" in up.stderr


def test_migration_0041_queues_the_19_nov_correction_once_and_only_where_the_card_is(tmp_path):
    """0041 queues the maintainer's correction to the 19 Nov edition's Quick
    Take 7 as the "Correction:" reply would have: one unprocessed
    ``correction`` row on that SENT edition, which the corrections pass then
    applies. A database without that card (dev, staging, or after the card is
    gone) gets nothing; a re-run adds nothing; the downgrade takes back only
    a request that is still unprocessed."""
    import json
    import sqlite3
    import uuid

    card = {"url": "https://epoch.ai/publications/how-good-are-fable-5-2-and-gpt-6-2-astra-at-real-work",
            "quote": "How good are fable 5 2 and gpt 6 2 astra at real work", "author": "Epoch AI"}
    other = {"url": "https://x.com/emollick/status/2122781928726437902", "quote": "q", "author": "E"}

    def db(name, rows):
        db_file = tmp_path / name
        up = _alembic(["upgrade", "0040_guest_comments"], db_file)
        assert up.returncode == 0, up.stderr
        con = sqlite3.connect(db_file)
        ids = {}
        for key, run_date, status, takes in rows:
            ids[key] = uuid.uuid4().hex
            con.execute(
                "INSERT INTO issues (id, run_date, status, item_count, recipient_count, quick_takes, "
                "created_at, updated_at) VALUES (?, ?, ?, 0, 0, ?, '2026-11-19', '2026-11-19')",
                (ids[key], run_date, status, json.dumps(takes)),
            )
        con.commit()
        con.close()
        return db_file, ids

    def queued(db_file):
        con = sqlite3.connect(db_file)
        try:
            return con.execute(
                "SELECT issue_id, kind, processed, attempts, body FROM review_comments").fetchall()
        finally:
            con.close()

    db_file, ids = db("prod.db", [
        ("sent", "2026-11-19", "sent", [other, card]),
        ("other_day", "2026-11-18", "sent", [card]),  # same card, another day: not this request
    ])
    for _ in range(2):  # idempotent
        up = _alembic(["upgrade", "head"], db_file)
        assert up.returncode == 0, up.stderr
        rows = queued(db_file)
        assert len(rows) == 1
        issue_id, kind, processed, attempts, body = rows[0]
        assert uuid.UUID(issue_id).hex == ids["sent"]
        assert (kind, processed, attempts) == ("correction", 0, 0)
        assert body.startswith("Correction: remove Quick Take 7 (Epoch AI)")

    down = _alembic(["downgrade", "0040_guest_comments"], db_file)
    assert down.returncode == 0, down.stderr
    assert queued(db_file) == []

    # Applied already: the downgrade leaves the settled request alone.
    up = _alembic(["upgrade", "head"], db_file)
    assert up.returncode == 0, up.stderr
    con = sqlite3.connect(db_file)
    con.execute("UPDATE review_comments SET processed = 1")
    con.commit()
    con.close()
    assert _alembic(["downgrade", "0040_guest_comments"], db_file).returncode == 0
    assert len(queued(db_file)) == 1

    # No card (a dev or staging DB, or a 19 Nov row that is not SENT): nothing.
    for name, rows in {
        "dev.db": [("sent", "2026-11-19", "sent", [other])],
        "held.db": [("held", "2026-11-19", "expired", [card])],
        "empty.db": [],
    }.items():
        db_file, _ = db(name, rows)
        up = _alembic(["upgrade", "head"], db_file)
        assert up.returncode == 0, up.stderr
        assert queued(db_file) == []


def test_migration_0044_adds_four_empty_columns_and_keeps_every_row(tmp_path):
    """An opportunity listed before it keeps every value and has no facts:
    ``fact_quotes`` NULL is what makes the next runs read it for them."""
    import sqlite3

    db_file = tmp_path / "prod.db"
    assert _alembic(["upgrade", "0043_comment_notices"], db_file).returncode == 0
    con = sqlite3.connect(db_file)
    con.execute(
        "INSERT INTO funding_opportunities (id, url, url_key, name, funder, kind, note, deadline, rolling, "
        "first_seen_at, read_failures, created_at, updated_at) VALUES "
        "('a', 'https://o.example/f', 'https://o.example/f', 'F', 'O', 'grant', 'for anyone', '2027-01-27', 0, "
        "'2026-12-10', 0, '2026-12-10', '2026-12-10')")
    con.commit()
    before = con.execute("SELECT * FROM funding_opportunities").fetchall()
    con.close()
    up = _alembic(["upgrade", "head"], db_file)
    assert up.returncode == 0, up.stderr
    con = sqlite3.connect(db_file)
    assert con.execute("SELECT name, note, size, length, place, fact_quotes "
                       "FROM funding_opportunities").fetchall() == [
        ("F", "for anyone", None, None, None, None)]
    con.close()
    assert _alembic(["downgrade", "0043_comment_notices"], db_file).returncode == 0
    con = sqlite3.connect(db_file)
    assert con.execute("SELECT * FROM funding_opportunities").fetchall() == before
    con.close()


def test_migration_0043_accounts_for_the_comments_already_posted(tmp_path):
    """0043 points every comment posted before it at one "backfill" notice, so
    the first deploy mails the maintainer nothing about comments he has
    already seen on the panel; an empty table gets no notice; the downgrade
    takes the columns and the table away."""
    import sqlite3
    import uuid

    def db(name, n_comments):
        db_file = tmp_path / name
        assert _alembic(["upgrade", "0042_funding"], db_file).returncode == 0
        con = sqlite3.connect(db_file)
        issue = uuid.uuid4().hex
        con.execute(
            "INSERT INTO issues (id, run_date, status, item_count, recipient_count, "
            "created_at, updated_at) VALUES (?, '2026-12-08', 'sent', 0, 0, "
            "'2026-12-08', '2026-12-08')", (issue,))
        for i in range(n_comments):
            con.execute(
                "INSERT INTO comments (id, issue_id, guest_name, body, created_at, hidden_at, "
                "spam_verdict) VALUES (?, ?, 'Pat', ?, '2026-12-08 01:00:00', "
                "'2026-12-08 01:00:00', 'spam')", (uuid.uuid4().hex, issue, f"buy {i}"))
        con.commit()
        con.close()
        return db_file

    db_file = db("prod.db", 3)
    up = _alembic(["upgrade", "head"], db_file)
    assert up.returncode == 0, up.stderr
    con = sqlite3.connect(db_file)
    notices = con.execute("SELECT id, kind, quoted, counted, outcome FROM comment_notices").fetchall()
    linked = con.execute("SELECT notice_id FROM comments").fetchall()
    con.close()
    assert [n[1:] for n in notices] == [("backfill", 0, 3, "logged")]
    assert linked == [(notices[0][0],)] * 3

    down = _alembic(["downgrade", "0042_funding"], db_file)
    assert down.returncode == 0, down.stderr
    con = sqlite3.connect(db_file)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    cols = {r[1] for r in con.execute("PRAGMA table_info(comments)")}
    kept = con.execute("SELECT count(*) FROM comments").fetchone()[0]
    con.close()
    assert "comment_notices" not in tables and "notice_id" not in cols
    assert kept == 3

    db_file = db("empty.db", 0)
    assert _alembic(["upgrade", "head"], db_file).returncode == 0
    con = sqlite3.connect(db_file)
    assert con.execute("SELECT count(*) FROM comment_notices").fetchone()[0] == 0
    con.close()
