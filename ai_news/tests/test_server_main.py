"""How server.main starts uvicorn.

/privacy promises that request logs (IP, URL incl. search terms) are deleted
after 14 days. That's the nginx access log's rotation. uvicorn's own access
log, on by default, would copy every request (with the reader's IP, via
X-Forwarded-For) into journald, which nothing bounds (/check-legal,
2026-11-07). Pin it off.
"""

from __future__ import annotations

import uvicorn

from server import main as server_main


def test_uvicorn_runs_without_its_access_log(monkeypatch):
    seen: dict = {}

    def fake_run(app, **kwargs):
        seen["app"] = app
        seen.update(kwargs)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    server_main.main()

    assert seen["app"] == "server.main:app"
    assert seen["access_log"] is False
    # Unchanged by the fix: the proxy settings the rate limits depend on.
    assert seen["proxy_headers"] is True
