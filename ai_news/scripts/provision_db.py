#!/usr/bin/env python
"""Provision an ai_news database on the managed Postgres cluster.

Creates a logical database on the cluster that the current ``DATABASE_URL``
points at, then runs **both** migration histories against it (shared schema,
then the ai_news schema) — the same dual ``alembic upgrade head`` that DEPLOY.md
documents, wrapped up so staging/prod are provisioned identically and without
hand-typing connection strings.

Usage (DATABASE_URL in .env points at the cluster — any DB on it works as the
bootstrap connection):

    # staging: provision + seed sources + the maintainer as the only subscriber
    python scripts/provision_db.py ainews_staging --seed-sources --seed-subscriber you@example.com

    # production: provision schema only (subscribers arrive via the signup page),
    # and scope a dedicated owner role so the app doesn't connect as the admin
    python scripts/provision_db.py ainews_prod --seed-sources --owner-role ainews

With ``--owner-role NAME`` the script (still connecting as the cluster admin)
also creates a scoped login role, makes it the owner of the database + its
objects, locks ``CONNECT`` down to that role, and prints the scoped-role DSN to
drop into the droplet's secrets file as ``AINEWS_DATABASE_URL`` — the only place
the role's password is printed. Safe to re-run: ownership is re-applied every
time, but an existing role's password is left UNCHANGED unless ``--owner-password``
is given (so a "repair" re-run can't silently rotate a shared role's password and
lock out a live deployment).

The target database name is validated; CREATE DATABASE runs in AUTOCOMMIT (it
cannot run inside a transaction). Re-running is safe: the DB is created only if
absent, migrations are idempotent (``upgrade head``), and seeding is upsert-ish.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote, urlparse, urlunparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import text  # noqa: E402
from sqlalchemy.ext.asyncio import create_async_engine  # noqa: E402

from ai_news import config  # noqa: E402

AINEWS_DIR = Path(__file__).resolve().parent.parent
ROOT = AINEWS_DIR.parent
SHARED_DIR = ROOT / "packages" / "shared"

_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")


def _with_dbname(url: str, name: str) -> str:
    return urlunparse(urlparse(url)._replace(path="/" + name))


def _redact(url: str) -> str:
    p = urlparse(url)
    if p.password:
        netloc = p.netloc.replace(p.password, "***")
        p = p._replace(netloc=netloc)
    return urlunparse(p)


async def _create_database(cluster_url: str, name: str) -> None:
    from integuide.db.engine import _build_ssl_args, _make_async_url

    engine = create_async_engine(
        _make_async_url(cluster_url),
        isolation_level="AUTOCOMMIT",  # CREATE DATABASE can't run in a tx
        connect_args=_build_ssl_args(cluster_url),
    )
    try:
        async with engine.connect() as conn:
            exists = (
                await conn.execute(
                    text("select 1 from pg_database where datname = :n"), {"n": name}
                )
            ).first()
            if exists:
                print(f"  · database {name!r} already exists — skipping CREATE")
            else:
                await conn.execute(text(f'CREATE DATABASE "{name}"'))
                print(f"  · created database {name!r}")
    finally:
        await engine.dispose()


async def _reopen_for_admin(cluster_url: str, role: str) -> None:
    """On a re-run, let the cluster admin back into a database already scoped.

    After a first ``--owner-role`` run, CONNECT is locked to ``role`` and the
    admin's membership in it is revoked, so this run's alembic and seed steps
    (which connect as the admin) would be refused before the scoping step got
    to re-grant anything. Re-grant the membership first; ``_scope_owner_role``
    revokes it again at the end, and ``main`` revokes it
    (``_revoke_admin_membership``) if a step in between fails. A role that
    doesn't exist yet means a first run: nothing to do.
    """
    from integuide.db.engine import _build_ssl_args, _make_async_url

    admin_lit = _quote_ident(urlparse(cluster_url).username or "doadmin")
    engine = create_async_engine(
        _make_async_url(cluster_url),
        isolation_level="AUTOCOMMIT",
        connect_args=_build_ssl_args(cluster_url),
    )
    try:
        async with engine.connect() as conn:
            exists = (
                await conn.execute(
                    text("select 1 from pg_roles where rolname = :r"), {"r": role}
                )
            ).first()
            if exists:
                await conn.execute(text(f"GRANT {_quote_ident(role)} TO {admin_lit}"))
                print(f"  · role {role!r} exists: admin re-admitted for this run")
    finally:
        await engine.dispose()


async def _revoke_admin_membership(cluster_url: str, role: str) -> None:
    """Take the cluster admin back out of ``role`` after a failed run.

    ``_reopen_for_admin`` and phase 1 of ``_scope_owner_role`` grant the
    admin membership in the role; the normal end of a run revokes it in
    phase 2. When alembic, the seed or phase 1 fails first, ``main`` calls
    this so the admin doesn't keep inheriting the scoped role until the next
    successful run. A role that doesn't exist has nothing to revoke. Revoking
    a membership that is already gone is a Postgres WARNING, not an error.
    """
    from integuide.db.engine import _build_ssl_args, _make_async_url

    admin_lit = _quote_ident(urlparse(cluster_url).username or "doadmin")
    engine = create_async_engine(
        _make_async_url(cluster_url),
        isolation_level="AUTOCOMMIT",
        connect_args=_build_ssl_args(cluster_url),
    )
    try:
        async with engine.connect() as conn:
            exists = (
                await conn.execute(
                    text("select 1 from pg_roles where rolname = :r"), {"r": role}
                )
            ).first()
            if exists:
                await conn.execute(text(f"REVOKE {_quote_ident(role)} FROM {admin_lit}"))
                print(f"  · run failed: admin membership in {role!r} revoked")
    finally:
        await engine.dispose()


async def _scope_owner_role(
    cluster_url: str,
    db_name: str,
    role: str,
    password: str,
    *,
    rotate_if_exists: bool,
) -> bool:
    """Create/own a scoped role for ``db_name``, connecting as the cluster admin.

    The app connects as ``role`` (not the all-powerful doadmin). Returns True iff
    the role's password was set here (role created, or ``rotate_if_exists``), so
    the caller knows whether it can print a usable DSN.

    **Safe to re-run:** ownership + CONNECT grants are re-applied every time, but
    an EXISTING role's password is left UNTOUCHED unless ``rotate_if_exists``
    (i.e. ``--owner-password`` was given). This matters because a shared role
    (e.g. ``ainews`` owning both ``ainews_staging`` and ``ainews_prod``) would
    otherwise have its password silently rotated by a "repair ownership" re-run —
    locking every deployed app that uses it out of its DB until the new DSN is
    copied back. The transient admin→role membership (needed to set ownership) is
    revoked again at the end so the admin doesn't keep inheriting the role.

    Two phases, each AUTOCOMMIT:
      1. bootstrap DB: CREATE/(maybe)ALTER ROLE, GRANT role TO admin, ALTER
         DATABASE OWNER.
      2. inside ``db_name``: hand the admin's objects in THIS database to the
         role one by one (``_ownership_ddl_query``), lock CONNECT to the role,
         REVOKE the transient admin membership.

    Never ``REASSIGN OWNED BY admin``: besides the current database's objects
    it hands over every DATABASE the admin owns anywhere on the cluster
    (Postgres docs, "Dropping Roles"). Until 2026-11-18 it did, and the
    staging cluster's dev databases ended up owned by ``ainews``.
    """
    from integuide.db.engine import _build_ssl_args, _make_async_url

    admin_user = urlparse(cluster_url).username or "doadmin"
    role_lit = _quote_ident(role)
    admin_lit = _quote_ident(admin_user)
    db_lit = _quote_ident(db_name)
    # asyncpg has no parameter binding for DDL; password goes through a quoted
    # string literal. It's freshly generated / operator-supplied, never logged.
    pw_lit = _quote_literal(password)

    password_set = False

    # Phase 1 — on the bootstrap connection (cannot reassign/own from here).
    engine = create_async_engine(
        _make_async_url(cluster_url),
        isolation_level="AUTOCOMMIT",
        connect_args=_build_ssl_args(cluster_url),
    )
    try:
        async with engine.connect() as conn:
            exists = (
                await conn.execute(
                    text("select 1 from pg_roles where rolname = :r"), {"r": role}
                )
            ).first()
            if not exists:
                await conn.execute(text(f"CREATE ROLE {role_lit} WITH LOGIN PASSWORD {pw_lit}"))
                password_set = True
                print(f"  · created role {role!r}")
            elif rotate_if_exists:
                await conn.execute(text(f"ALTER ROLE {role_lit} WITH LOGIN PASSWORD {pw_lit}"))
                password_set = True
                print(f"  · role {role!r} exists — rotated its password (--owner-password)")
            else:
                print(f"  · role {role!r} exists — leaving its password UNCHANGED")
            # The admin must (transiently) be a member of the role to set ownership.
            await conn.execute(text(f"GRANT {role_lit} TO {admin_lit}"))
            await conn.execute(text(f"ALTER DATABASE {db_lit} OWNER TO {role_lit}"))
            print(f"  · {db_name!r} owner set to {role!r}")
    finally:
        await engine.dispose()

    # Phase 2 — connected to the target DB, move the admin's objects + lock down CONNECT.
    db_url = _with_dbname(cluster_url, db_name)
    db_engine = create_async_engine(
        _make_async_url(db_url),
        isolation_level="AUTOCOMMIT",
        connect_args=_build_ssl_args(db_url),
    )
    try:
        async with db_engine.connect() as conn:
            try:
                rows = await conn.execute(
                    text(_ownership_ddl_query("CAST(:src AS name[])", "CAST(:dst AS text)")),
                    {"src": [admin_user], "dst": role},
                )
                ddls = [row[0] for row in rows]
                for ddl in ddls:
                    # exec_driver_sql: the statement is server-built (format %I), and
                    # text() would read a ':word' inside a quoted name as a bind.
                    await conn.exec_driver_sql(ddl)
                # Anything the admin still owns here is a kind the query doesn't
                # cover: say so rather than leave it silently behind.
                left = await conn.execute(
                    text(_leftover_owned_query("CAST(:src AS name[])")),
                    {"src": [admin_user]},
                )
                for still_owned, owner in left:
                    print(f"  ! WARNING: still owned by {owner!r}: {still_owned}")
                await conn.execute(text(f"GRANT CONNECT ON DATABASE {db_lit} TO {role_lit}"))
                await conn.execute(text(f"REVOKE CONNECT ON DATABASE {db_lit} FROM PUBLIC"))
            finally:
                # Drop the transient membership so the admin no longer inherits the
                # scoped role, even when a statement above failed. AUTOCOMMIT: a
                # failed statement doesn't poison the connection.
                await conn.execute(text(f"REVOKE {role_lit} FROM {admin_lit}"))
            print(
                f"  · moved {len(ddls)} object(s) in {db_name!r} to {role!r}; "
                "CONNECT locked to it; admin membership revoked"
            )
    finally:
        await db_engine.dispose()

    return password_set


def _ownership_ddl_query(src_roles: str, dst_role: str) -> str:
    """A SELECT that returns one ``ALTER … OWNER TO`` statement per object in
    the CURRENT database owned by any of ``src_roles``, to be run in order.

    ``src_roles`` is a SQL expression for a ``name[]`` and ``dst_role`` one for
    a ``text`` (bind casts here; psql variables in the dev-DB hand-back plan).
    Covers what alembic creates: schemas first (the new owner needs CREATE on
    a schema before it can own a table in it), then tables, views and
    sequences, then enum/domain/range/standalone composite types, then
    routines. Skipped, because they follow their parent: extension members,
    a sequence owned by a column (``ALTER TABLE … OWNER`` moves it), a
    table's row type and array types. Nothing outside this database moves.
    Run the SELECT alone to see what would change.
    """
    return f"""
WITH src AS (
  SELECT oid FROM pg_roles WHERE rolname = ANY({src_roles})
), ext AS (
  SELECT classid, objid FROM pg_depend WHERE deptype = 'e'
)
SELECT ddl FROM (
  SELECT 1 AS ord, format('ALTER SCHEMA %I OWNER TO %I',
                          n.nspname, {dst_role}) AS ddl
  FROM pg_namespace n
  WHERE n.nspowner IN (SELECT oid FROM src)
    AND n.nspname !~ '^pg_' AND n.nspname <> 'information_schema'
    AND (n.tableoid, n.oid) NOT IN (SELECT classid, objid FROM ext)
  UNION ALL
  SELECT 2, format('ALTER %s %s OWNER TO %I',
                   CASE c.relkind WHEN 'S' THEN 'SEQUENCE' WHEN 'v' THEN 'VIEW'
                                  WHEN 'm' THEN 'MATERIALIZED VIEW'
                                  WHEN 'f' THEN 'FOREIGN TABLE' ELSE 'TABLE' END,
                   c.oid::regclass, {dst_role})
  FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
  WHERE c.relowner IN (SELECT oid FROM src)
    AND c.relkind IN ('r', 'p', 'v', 'm', 'S', 'f')
    AND n.nspname !~ '^pg_' AND n.nspname <> 'information_schema'
    AND (c.tableoid, c.oid) NOT IN (SELECT classid, objid FROM ext)
    AND NOT (c.relkind = 'S' AND EXISTS (
      SELECT 1 FROM pg_depend d
      WHERE d.classid = 'pg_class'::regclass AND d.objid = c.oid
        AND d.refclassid = 'pg_class'::regclass AND d.deptype IN ('a', 'i')))
  UNION ALL
  SELECT 3, format('ALTER %s %s OWNER TO %I',
                   CASE t.typtype WHEN 'd' THEN 'DOMAIN' ELSE 'TYPE' END,
                   t.oid::regtype, {dst_role})
  FROM pg_type t JOIN pg_namespace n ON n.oid = t.typnamespace
  WHERE t.typowner IN (SELECT oid FROM src)
    AND (t.typtype IN ('e', 'd', 'r')
         OR (t.typtype = 'c' AND EXISTS (
           SELECT 1 FROM pg_class r WHERE r.oid = t.typrelid AND r.relkind = 'c')))
    AND n.nspname !~ '^pg_' AND n.nspname <> 'information_schema'
    AND (t.tableoid, t.oid) NOT IN (SELECT classid, objid FROM ext)
  UNION ALL
  SELECT 4, format('ALTER ROUTINE %s OWNER TO %I',
                   p.oid::regprocedure, {dst_role})
  FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace
  WHERE p.proowner IN (SELECT oid FROM src)
    AND n.nspname !~ '^pg_' AND n.nspname <> 'information_schema'
    AND (p.tableoid, p.oid) NOT IN (SELECT classid, objid FROM ext)
) q
ORDER BY ord, ddl
"""


def _leftover_owned_query(src_roles: str) -> str:
    """A SELECT listing what ``src_roles`` still own in the CURRENT database.

    Reads ``pg_shdepend`` (the owner links ``REASSIGN OWNED`` itself walks), so
    it doesn't depend on ``_ownership_ddl_query``'s list of kinds: after that
    query's statements have run, any row here is a kind it doesn't cover.
    Extension members are left out: they belong to their extension.
    """
    return f"""
SELECT pg_describe_object(s.classid, s.objid, s.objsubid) AS still_owned,
       pg_get_userbyid(s.refobjid) AS owner
FROM pg_shdepend s
WHERE s.dbid = (SELECT oid FROM pg_database WHERE datname = current_database())
  AND s.deptype = 'o'
  AND s.refobjid IN (SELECT oid FROM pg_roles WHERE rolname = ANY({src_roles}))
  AND (s.classid, s.objid) NOT IN
      (SELECT classid, objid FROM pg_depend WHERE deptype = 'e')
ORDER BY 1
"""


def _quote_ident(name: str) -> str:
    """Quote a SQL identifier (role / database name)."""
    return '"' + name.replace('"', '""') + '"'


def _quote_literal(value: str) -> str:
    """Quote a SQL string literal (used only for a freshly-generated password)."""
    return "'" + value.replace("'", "''") + "'"


def _scoped_dsn(cluster_url: str, db_name: str, role: str, password: str) -> str:
    """Build the scoped-role DSN line to hand to the droplet's secrets file."""
    p = urlparse(_with_dbname(cluster_url, db_name))
    host = p.hostname or ""
    port = f":{p.port}" if p.port else ""
    # Managed PG requires TLS; don't depend on the input URL having carried it.
    q = p.query
    if "sslmode" not in q:
        q = f"{q}&sslmode=require" if q else "sslmode=require"
    return (
        f"postgresql://{quote(role, safe='')}:{quote(password, safe='')}"
        f"@{host}{port}/{db_name}?{q}"
    )


def _alembic_upgrade(cwd: Path, target_url: str, label: str) -> None:
    env = os.environ.copy()
    env["DATABASE_URL"] = target_url
    print(f"\n--- alembic upgrade head [{label}] ({cwd}) ---")
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
    )
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.returncode != 0:
        print(result.stderr.strip(), file=sys.stderr)
        raise SystemExit(f"alembic upgrade failed for {label}")


async def _seed_subscriber(session, email: str) -> bool:
    """Add ``email`` as an ACTIVE digest subscriber unless the address has a row.

    Written the way a signup writes it: ``confirmed_at`` set (NULL marks a
    signup that was never active, so a seeded row that later left used to
    come back through the first-time confirm, 2026-11-07 audit SUB-12) and a
    SUBSCRIBED event (the analytics log's one-event-per-flip). Returns
    whether it added the row.
    """
    from datetime import datetime, timezone

    from integuide.email import normalize_email
    from sqlalchemy import select

    from ai_news.events import record_subscriber_event
    from ai_news.models import Subscriber, SubscriberEventType, SubscriberStatus

    norm = normalize_email(email)
    existing = (
        await session.execute(select(Subscriber).where(Subscriber.email_normalized == norm))
    ).scalars().first()
    if existing is not None:
        print(f"  · subscriber {email} already present ({existing.status})")
        return False
    sub = Subscriber(
        email=email,
        email_normalized=norm,
        status=SubscriberStatus.ACTIVE,
        signup_source="provision-seed",
        confirmed_at=datetime.now(timezone.utc),
    )
    session.add(sub)
    await record_subscriber_event(
        session, subscriber=sub, event=SubscriberEventType.SUBSCRIBED, source="provision-seed",
    )
    print(f"  · seeded subscriber {email}")
    return True


async def _seed_and_verify(target_url: str, *, seed_sources: bool, subscriber: str | None) -> None:
    from ai_news import db
    from ai_news.models import Issue, Source, Subscriber

    await db.dispose_db()
    db.init_db(target_url)
    try:
        async with db.session_scope() as s:
            if seed_sources:
                from ai_news.sources.seed import ensure_sources_seeded

                await ensure_sources_seeded(s)
            if subscriber:
                await _seed_subscriber(s, subscriber)

        # Verify in a fresh session (after commit).
        async with db.session_scope() as s:
            from sqlalchemy import func, select

            schemas = (
                await s.execute(
                    text(
                        "select schema_name from information_schema.schemata "
                        "where schema_name in ('shared','ai_news') order by 1"
                    )
                )
            ).scalars().all()
            n_sources = (await s.execute(select(func.count()).select_from(Source))).scalar()
            n_subs = (await s.execute(select(func.count()).select_from(Subscriber))).scalar()
            n_issues = (await s.execute(select(func.count()).select_from(Issue))).scalar()
            versions = (
                await s.execute(
                    text(
                        "select table_schema || '.' || table_name from information_schema.tables "
                        "where table_name like 'alembic_version%' order by 1"
                    )
                )
            ).scalars().all()
            print("\n=== verification ===")
            print("  schemas present :", ", ".join(schemas))
            print("  alembic tables  :", ", ".join(versions))
            print(f"  sources={n_sources}  subscribers={n_subs}  issues={n_issues}")
    finally:
        await db.dispose_db()


def main() -> int:
    parser = argparse.ArgumentParser(description="Provision an ai_news database on the cluster")
    parser.add_argument("name", help="target database name (e.g. ainews_staging, ainews_prod)")
    parser.add_argument("--seed-sources", action="store_true", help="seed the source catalog")
    parser.add_argument("--seed-subscriber", metavar="EMAIL", default=None,
                        help="add this email as an active subscriber (staging testing)")
    parser.add_argument("--owner-role", metavar="NAME", default=None,
                        help="scope a dedicated login role as owner of the DB (e.g. ainews). "
                             "Created if absent; the app connects as this role, not the admin. "
                             "Prints the scoped-role DSN at the end.")
    parser.add_argument("--owner-password", metavar="PW", default=None,
                        help="password for --owner-role (generated if omitted). "
                             "Prefer omitting it so it isn't captured in shell history.")
    args = parser.parse_args()

    if args.owner_password and not args.owner_role:
        raise SystemExit("--owner-password requires --owner-role")
    if args.owner_role and not _NAME_RE.match(args.owner_role):
        raise SystemExit("--owner-role must match [A-Za-z0-9_]+")

    if not _NAME_RE.match(args.name):
        raise SystemExit("database name must match [A-Za-z0-9_]+")

    cluster_url = config.DATABASE_URL
    if not cluster_url:
        raise SystemExit("DATABASE_URL is not set — point it at the managed Postgres cluster.")
    if cluster_url.startswith("sqlite"):
        raise SystemExit("DATABASE_URL is SQLite — point it at the managed Postgres cluster first.")

    target_url = _with_dbname(cluster_url, args.name)
    print(f"Cluster   : {_redact(cluster_url)}")
    print(f"Target DB : {args.name}  ({_redact(target_url)})")

    asyncio.run(_create_database(cluster_url, args.name))
    try:
        password_set, owner_password = _provision_steps(args, cluster_url, target_url)
    except BaseException:
        # From _reopen_for_admin on, the admin may hold a membership in the
        # scoped role that only the end of _scope_owner_role revokes. A failed
        # alembic, seed or scoping step would leave it behind until the next
        # successful run, so take it back here. Best-effort: the original
        # failure is what the operator needs to see.
        if args.owner_role:
            try:
                asyncio.run(_revoke_admin_membership(cluster_url, args.owner_role))
            except Exception as exc:  # noqa: BLE001
                print(
                    f"  ! WARNING: could not revoke the admin's membership in "
                    f"{args.owner_role!r} after the failure ({exc}); the next "
                    "successful run revokes it",
                    file=sys.stderr,
                )
        raise

    print(f"\n✓ {args.name} provisioned.")

    if args.owner_role:
        if password_set and owner_password is not None:
            dsn = _scoped_dsn(cluster_url, args.name, args.owner_role, owner_password)
            print("\n=== scoped-role DSN (the ONLY place the password is printed) ===")
            print("Put this in the droplet secrets file as AINEWS_DATABASE_URL:")
            print(f"  {dsn}")
        else:
            print(
                f"\nRole {args.owner_role!r} already existed — left its password UNCHANGED and "
                "re-applied ownership. Keep using the existing AINEWS_DATABASE_URL "
                "(pass --owner-password to rotate it and reprint the DSN)."
            )
    return 0


def _provision_steps(
    args: argparse.Namespace, cluster_url: str, target_url: str
) -> tuple[bool, str | None]:
    """Re-open, migrate, seed and scope: the part of ``main`` that runs while
    the admin may hold a transient membership in the scoped role.

    Returns ``(password_set, owner_password)`` for the DSN print.
    """
    if args.owner_role:
        asyncio.run(_reopen_for_admin(cluster_url, args.owner_role))
    _alembic_upgrade(SHARED_DIR, target_url, "shared")
    _alembic_upgrade(AINEWS_DIR, target_url, "ai_news")

    # Seed + verify BEFORE scoping the owner role. _scope_owner_role ends by
    # locking CONNECT down to the scoped role and revoking the admin's transient
    # membership in it, so once it runs the cluster admin can no longer connect
    # to the DB (unless it's a superuser — doadmin isn't on the prod cluster).
    # And we can't fall back to connecting AS the scoped role: the common prod
    # path reuses a shared role without --owner-password, so its password is
    # unknown here. Seeding as the admin now — while it still has access — is the
    # only identity guaranteed to work; the later ownership pass then hands the
    # seeded tables to the scoped role along with everything else.
    asyncio.run(_seed_and_verify(target_url, seed_sources=args.seed_sources, subscriber=args.seed_subscriber))

    password_set = False
    owner_password: str | None = None
    if args.owner_role:
        # Run after the dual upgrade + seed: the schemas/objects (and seeded
        # rows) exist, so the ownership pass hands the freshly-created tables
        # to the scoped role too. An explicit --owner-password signals intent to (re)set
        # the password; otherwise an existing role keeps its current one (see
        # _scope_owner_role).
        rotate = bool(args.owner_password)
        owner_password = args.owner_password or secrets.token_urlsafe(24)
        print(f"\n--- scoping owner role {args.owner_role!r} ---")
        password_set = asyncio.run(
            _scope_owner_role(
                cluster_url, args.name, args.owner_role, owner_password,
                rotate_if_exists=rotate,
            )
        )
    return password_set, owner_password


if __name__ == "__main__":
    raise SystemExit(main())
