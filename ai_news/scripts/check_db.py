#!/usr/bin/env python
"""DB reachability doctor — answers "can the app reach the database?".

Uses the SAME connection path the app uses (``ai_news.db.init_db`` →
``integuide.db.init_engine``, which handles managed-Postgres SSL), so a naive
strict-SSL probe can't give a false "unreachable". Run from anywhere:

    python scripts/check_db.py

Why this exists: DigitalOcean managed Postgres presents a CA cert that isn't in
the default trust store, so ``asyncpg.connect(..., ssl=True)`` or
``psql "...sslmode=verify-full"`` fails with CERTIFICATE_VERIFY_FAILED and looks
unreachable even when the firewall allows your IP and the app connects fine
(integuide uses ``CERT_NONE`` for ``sslmode=require``). This script reports the
truth, with timing, and never prints the password.

Exit codes: 0 = reachable, 1 = connect failed, 2 = no usable DATABASE_URL.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

# Work regardless of cwd (a wrong-cwd .env miss otherwise reads as "no DB").
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import text  # noqa: E402

from ai_news import config, db  # noqa: E402


def _safe_host(url: str | None) -> str:
    """host:port/dbname with the password stripped, for logging."""
    if not url:
        return "(unset)"
    p = urlparse(url)
    return f"{p.hostname or '?'}:{p.port or '?'}{p.path or ''}"


async def main() -> int:
    try:
        config.require_database()
    except Exception as e:  # ConfigError when DATABASE_URL is unset/invalid
        print(f"FAIL: no usable DATABASE_URL — {type(e).__name__}: {e}")
        print("  hint: run from the project root so .env is found.")
        return 2

    target = _safe_host(config.DATABASE_URL)
    t0 = time.time()
    try:
        engine = db.init_db()
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        await engine.dispose()
    except Exception as e:
        print(f"FAIL: cannot connect to {target} after {time.time() - t0:.1f}s "
              f"— {type(e).__name__}: {str(e)[:200]}")
        print("  note: a strict-SSL probe falsely fails on DO's CA cert; the app "
              "uses CERT_NONE for sslmode=require. A timeout here usually means the "
              "managed-DB Trusted Sources list is missing your current IP.")
        return 1

    print(f"OK: reachable at {target} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
