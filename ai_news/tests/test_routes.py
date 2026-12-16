"""HTTP-level tests for the web service via FastAPI TestClient (temp-file SQLite)."""

import json
import sqlite3

from ai_news import antispam
from server.routes import _RateLimiter, _client_ip


def _tok():
    """A valid anti-spam token — every signup POST requires one now (the
    /subscribe list-bombing fix; see ai_news/antispam.py)."""
    return {"form_ts": antispam.new_challenge()[1]}


class _FakeReq:
    def __init__(self, headers=None, client_host="127.0.0.1"):
        self.headers = headers or {}
        self.client = type("C", (), {"host": client_host})()


def test_client_ip_uses_real_ip_not_spoofable_xff():
    # nginx (a loopback peer) sets X-Real-IP to the genuine peer; the first
    # X-Forwarded-For hop is client-controlled, so the limiter must NOT key off it.
    req = _FakeReq(headers={"x-real-ip": "9.9.9.9", "x-forwarded-for": "1.2.3.4, 9.9.9.9"})
    assert _client_ip(req) == "9.9.9.9"


def test_client_ip_falls_back_to_peer_without_real_ip():
    req = _FakeReq(headers={}, client_host="203.0.113.5")
    assert _client_ip(req) == "203.0.113.5"


def test_client_ip_ignores_real_ip_from_untrusted_peer():
    """A client that reaches uvicorn directly (not via nginx) must not be able
    to pick its own address: X-Real-IP from a non-proxy peer is ignored and
    the peer itself is the address — the rate limiter + signup risk gate key
    on that."""
    req = _FakeReq(headers={"x-real-ip": "9.9.9.9"}, client_host="203.0.113.5")
    assert _client_ip(req) == "203.0.113.5"
    # Whitespace / oddly-cased header names don't change that.
    req = _FakeReq(headers={"x-real-ip": " 9.9.9.9 "}, client_host="2001:db8::7")
    assert _client_ip(req) == "2001:db8::7"


def test_client_ip_trusts_an_ipv4_mapped_loopback_proxy():
    """nginx on loopback looks like ``::ffff:127.0.0.1`` the moment the app
    binds a v6 socket. That address is NOT ``is_loopback``, and no IPv4 entry
    in FORWARDED_ALLOW_IPS can contain a v6 address — so before the mapping
    was unwrapped every request collapsed onto one rate-limit key (the
    proxy's own), silently turning 10 signups/hour per client into 10 for the
    whole site, and the signup-risk gate scored every visitor as one."""
    req = _FakeReq(headers={"x-real-ip": "9.9.9.9"}, client_host="::ffff:127.0.0.1")
    assert _client_ip(req) == "9.9.9.9"


def test_client_ip_still_ignores_a_mapped_non_loopback_peer():
    req = _FakeReq(headers={"x-real-ip": "9.9.9.9"}, client_host="::ffff:203.0.113.5")
    assert _client_ip(req) == "::ffff:203.0.113.5"


def test_client_ip_honours_real_ip_from_trusted_proxies(monkeypatch):
    from ai_news import config

    hdr = {"x-real-ip": " 9.9.9.9 "}
    # Loopback peers (nginx on the same box), v4 and v6, are always trusted.
    assert _client_ip(_FakeReq(headers=hdr, client_host="127.0.0.1")) == "9.9.9.9"
    assert _client_ip(_FakeReq(headers=hdr, client_host="::1")) == "9.9.9.9"
    # ...plus whatever FORWARDED_ALLOW_IPS names: single IPs and CIDR networks
    # (uvicorn's contract for the same env var), but nothing else.
    monkeypatch.setattr(config, "FORWARDED_ALLOW_IPS", ["10.0.0.2", "192.168.0.0/16", "junk"])
    assert _client_ip(_FakeReq(headers=hdr, client_host="10.0.0.2")) == "9.9.9.9"
    assert _client_ip(_FakeReq(headers=hdr, client_host="192.168.5.5")) == "9.9.9.9"
    assert _client_ip(_FakeReq(headers=hdr, client_host="10.0.0.3")) == "10.0.0.3"
    # A literal "*" trusts every peer — but ONLY as the whole list (uvicorn
    # semantics: a mixed "127.0.0.1,*" is not trust-all there either).
    monkeypatch.setattr(config, "FORWARDED_ALLOW_IPS", ["*"])
    assert _client_ip(_FakeReq(headers=hdr, client_host="203.0.113.5")) == "9.9.9.9"
    monkeypatch.setattr(config, "FORWARDED_ALLOW_IPS", ["127.0.0.1", "*"])
    assert _client_ip(_FakeReq(headers=hdr, client_host="203.0.113.5")) == "203.0.113.5"


def test_client_ip_non_ip_peer_trusted_only_when_listed(monkeypatch):
    """Starlette's TestClient reports the literal peer "testclient" (no socket);
    conftest lists it in FORWARDED_ALLOW_IPS so the suite can play readers from
    distinct addresses via X-Real-IP. Unlisted, a non-IP peer is never a proxy —
    there is no environment-gated carve-out in the route code."""
    from ai_news import config

    req = _FakeReq(headers={"x-real-ip": "203.0.113.7"}, client_host="testclient")
    assert _client_ip(req) == "203.0.113.7"  # listed by conftest
    monkeypatch.setattr(config, "FORWARDED_ALLOW_IPS", ["127.0.0.1"])
    assert _client_ip(req) == "testclient"
    monkeypatch.setattr(config, "IS_PRODUCTION", False)
    assert _client_ip(req) == "testclient"  # environment makes no difference


# --- basics -----------------------------------------------------------------


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["service"] == "ai_news"


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Integuide" in r.text
    assert "Daily AI News Digest" in r.text


def test_robots_txt_served(client):
    r = client.get("/robots.txt")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert "User-agent: *" in r.text
    # The archive must stay indexable — no blanket Disallow.
    assert "Disallow: /\n" not in r.text
    assert "Disallow: /admin" in r.text
    # Result pages are noindex, but a crawler must fetch one to learn that;
    # the search routes are the one public GET doing real per-request CPU.
    assert "Disallow: /archive/search" in r.text
    assert "Disallow: /archive\n" not in r.text
    # Absolute, as the sitemap protocol requires; the route is archive_routes.sitemap.
    assert "Sitemap: https://news.integuide.com/sitemap.xml" in r.text


def test_sitemap_served(client):
    r = client.get("/sitemap.xml")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/xml")
    assert "<urlset" in r.text and "/archive</loc>" in r.text


def test_root_icon_paths_serve_rasters(client):
    # Fetched without reading the page, by clients that can't all decode an SVG.
    from server import STATIC_CACHE_CONTROL

    r = client.get("/favicon.ico", follow_redirects=False)
    assert r.status_code == 200 and r.headers["content-type"] == "image/x-icon"
    assert r.content[:4] == b"\x00\x00\x01\x00"
    for path in ("/favicon.ico", "/apple-touch-icon.png", "/apple-touch-icon-precomposed.png"):
        r = client.get(path, follow_redirects=False)
        assert r.status_code == 200 and r.headers["cache-control"] == STATIC_CACHE_CONTROL, path
        # Unfurlers and uptime probes often ask with HEAD first.
        assert client.head(path).status_code == 200, path
    for path in ("/apple-touch-icon.png", "/apple-touch-icon-precomposed.png"):
        assert client.get(path).headers["content-type"] == "image/png", path
    assert client.get("/static/icon-192.png").status_code == 200


# --- subscribe --------------------------------------------------------------


def test_subscribe_valid(client):
    r = client.post("/subscribe", json={**_tok(), "email": "new@example.net"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert "subscribed" in body["message"].lower()


def test_subscribe_invalid_email(client):
    r = client.post("/subscribe", json={**_tok(), "email": "not-an-email"})
    body = r.json()
    assert body["ok"] is False


# --- subscribe anti-spam (the /subscribe list-bombing fix) -------------------


def _subscriber_count(client) -> int:
    con = sqlite3.connect(_client_db_path(client))
    n = con.execute("SELECT count(*) FROM subscribers").fetchone()[0]
    con.close()
    return n


def test_subscribe_without_token_is_silently_dropped(client):
    # Blind JSON-POST bot: byte-identical success response, no subscriber, so
    # the bot gets no signal to adapt against.
    r = client.post("/subscribe", json={"email": "victim@example.net"})
    body = r.json()
    assert body["ok"] is True
    assert "subscribed" in body["message"].lower()
    assert _subscriber_count(client) == 0


def test_subscribe_with_gibberish_token_is_silently_dropped(client):
    # The live 2026-07 list-bombing wave: the bot blanket-fills every field,
    # so form_ts arrives as gibberish — a hard trip, not the neutral
    # forged-signature case.
    r = client.post(
        "/subscribe",
        json={"email": "victim@example.net", "form_ts": "kRvwLhhCaYNxLwjvdoFFEdL"},
    )
    assert r.json()["ok"] is True
    assert _subscriber_count(client) == 0


def test_subscribe_with_filled_honeypot_is_silently_dropped(client):
    r = client.post(
        "/subscribe",
        json={**_tok(), "email": "victim@example.net", "contact_ref": "gibberish"},
    )
    assert r.json()["ok"] is True
    assert _subscriber_count(client) == 0


def test_subscribe_dropped_raw_signup_gets_raw_worded_success(client):
    # The fake success must be indistinguishable from the real one, which is
    # worded per list.
    r = client.post("/subscribe", json={"email": "victim@example.net", "list": "raw"})
    assert "raw feed" in r.json()["message"]
    assert _subscriber_count(client) == 0


def test_subscribe_with_fresh_token_is_not_dropped(client):
    # No timing trap on signups: browser autofill lets a real reader submit
    # within seconds of page load, and silently dropping a human is the one
    # unacceptable failure mode. A just-minted token must subscribe.
    r = client.post(
        "/subscribe",
        json={"email": "fast@example.net", "form_ts": antispam.new_challenge()[1]},
    )
    assert r.json()["ok"] is True
    assert _subscriber_count(client) == 1


def test_subscribe_typo_is_a_confirm_step(client):
    """A detected typo must NOT be subscribed on the first submit — it's an
    address the server knows is probably wrong (it would only ever bounce)."""
    r = client.post("/subscribe", json={**_tok(), "email": "x@gmial.com"})
    body = r.json()
    assert body["ok"] is False
    # integuide's .suggestion is the full "Did you mean ...?" phrase; the bare
    # corrected address rides separately for the client to prefill.
    assert "x@gmail.com" in body["suggestion"]
    assert body["suggested_email"] == "x@gmail.com"
    # Nothing was created.
    con = sqlite3.connect(_client_db_path(client))
    n = con.execute("SELECT count(*) FROM subscribers").fetchone()[0]
    con.close()
    assert n == 0


def test_subscribe_typo_confirmed_subscribes_as_typed(client):
    """Second submit with confirmed=true honours the user's explicit choice."""
    r = client.post("/subscribe", json={**_tok(), "email": "x@gmial.com", "confirmed": True})
    body = r.json()
    assert body["ok"] is True
    con = sqlite3.connect(_client_db_path(client))
    row = con.execute("SELECT email FROM subscribers").fetchone()
    con.close()
    assert row[0] == "x@gmial.com"


def test_subscribe_idempotent(client):
    client.post("/subscribe", json={**_tok(), "email": "dup@example.net"})
    r = client.post("/subscribe", json={**_tok(), "email": "dup@example.net"})
    assert r.json()["ok"] is True
    assert "already subscribed" in r.json()["message"].lower()


# --- welcome email -----------------------------------------------------------


def _capture_mailgun_sends(monkeypatch):
    from integuide.email import MailgunClient

    sent = []

    async def fake_send(self, to, subject, text, html=None, reply_to=None, headers=None):
        sent.append({"to": to, "subject": subject, "text": text,
                     "headers": headers or {}})
        return {"id": "fake"}

    monkeypatch.setattr(MailgunClient, "send", fake_send)
    return sent


def test_new_digest_signup_sends_welcome_email(client, monkeypatch):
    """A fresh digest signup gets an immediate 1:1 welcome carrying the
    deliverability nudge (check spam / "Not spam") and a working
    per-subscriber unsubscribe link + RFC 8058 headers."""
    sent = _capture_mailgun_sends(monkeypatch)
    r = client.post("/subscribe", json={**_tok(), "email": "fresh@example.net"})
    assert r.json()["ok"] is True
    assert len(sent) == 1
    m = sent[0]
    assert m["to"] == "fresh@example.net"
    assert "welcome" in m["subject"].lower()
    assert "not spam" in m["text"].lower()
    assert "/unsubscribe?token=" in m["text"]
    assert m["headers"].get("List-Unsubscribe-Post") == "List-Unsubscribe=One-Click"
    # The link is this subscriber's real token, not a placeholder.
    token = _token_for(client, "fresh@example.net")
    assert token and token in m["text"]


def test_raw_signup_sends_no_welcome(client, monkeypatch):
    """The welcome (and its digest-flavoured copy) is digest-list only."""
    sent = _capture_mailgun_sends(monkeypatch)
    r = client.post("/subscribe", json={**_tok(), "email": "tools@example.net", "list": "raw"})
    assert r.json()["ok"] is True
    assert sent == []


def test_duplicate_signup_sends_no_second_welcome(client, monkeypatch):
    sent = _capture_mailgun_sends(monkeypatch)
    client.post("/subscribe", json={**_tok(), "email": "once@example.net"})
    client.post("/subscribe", json={**_tok(), "email": "once@example.net"})
    assert len(sent) == 1


def test_welcome_email_failure_never_fails_signup(client, monkeypatch):
    from integuide.email import MailgunClient

    async def boom(self, *a, **k):
        raise RuntimeError("mailgun down")

    monkeypatch.setattr(MailgunClient, "send", boom)
    r = client.post("/subscribe", json={**_tok(), "email": "unlucky@example.net"})
    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert _subscriber_status(client, "unlucky@example.net") == "active"


def test_subscribe_normalizes_for_dedup(client):
    # Gmail dots/plus normalise to the same address → treated as one subscriber.
    client.post("/subscribe", json={**_tok(), "email": "john.doe@gmail.com"})
    r = client.post("/subscribe", json={**_tok(), "email": "johndoe+news@gmail.com"})
    assert "already subscribed" in r.json()["message"].lower()


def test_subscribe_unique_constraint_clash_is_idempotent(client):
    """The savepoint path: a raw-email collision that the normalized-lookup
    misses still returns idempotent success instead of a 500."""
    import secrets
    import uuid

    # Pre-seed a row with the SAME raw email but a deliberately-mismatched
    # normalized value, so the /subscribe existence check (by normalized) misses
    # it and the insert collides on uq_subscribers_email.
    con = sqlite3.connect(_client_db_path(client))
    con.execute(
        "INSERT INTO subscribers "
        "(id, email, email_normalized, status, list_key, unsubscribe_token) "
        "VALUES (?,?,?,?,?,?)",
        (uuid.uuid4().hex, "race@example.net", "_mismatch_normalized_", "active",
         "digest", secrets.token_urlsafe(32)),
    )
    con.commit()
    con.close()

    r = client.post("/subscribe", json={**_tok(), "email": "race@example.net"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert "already subscribed" in body["message"].lower()


# --- unsubscribe ------------------------------------------------------------


def _token_for(client, email):
    # The app uses a temp-file sqlite; read the token straight from it.
    db_path = _client_db_path(client)
    con = sqlite3.connect(db_path)
    row = con.execute(
        "SELECT unsubscribe_token FROM subscribers WHERE email=?", (email,)
    ).fetchone()
    con.close()
    return row[0] if row else None


def _client_db_path(client):
    from ai_news import config

    return config.DATABASE_URL.split("///")[-1]


def _subscriber_status(client, email):
    con = sqlite3.connect(_client_db_path(client))
    status = con.execute("SELECT status FROM subscribers WHERE email=?", (email,)).fetchone()[0]
    con.close()
    return status


def test_unsubscribe_get_does_not_mutate(client):
    """Corporate mail gateways (SafeLinks/Proofpoint) prefetch body links with
    GET — the link must render a confirm page, never unsubscribe by itself."""
    client.post("/subscribe", json={**_tok(), "email": "leave@example.net"})
    token = _token_for(client, "leave@example.net")
    assert token
    r = client.get(f"/unsubscribe?token={token}")
    assert r.status_code == 200
    assert "stop the daily digest" in r.text.lower()  # confirm page w/ POST form
    assert _subscriber_status(client, "leave@example.net") == "active"  # unchanged


def test_unsubscribe_confirm_form_flow(client):
    client.post("/subscribe", json={**_tok(), "email": "leave2@example.net"})
    token = _token_for(client, "leave2@example.net")
    r = client.post(f"/unsubscribe?token={token}")  # the confirm form's action
    assert r.status_code == 200
    assert "unsubscribed" in r.text.lower()
    assert _subscriber_status(client, "leave2@example.net") == "unsubscribed"
    # The GET page now reflects the state instead of offering the form again.
    r2 = client.get(f"/unsubscribe?token={token}")
    assert "already unsubscribed" in r2.text.lower()


def test_unsubscribe_then_resubscribe_requires_confirmation(client):
    """A previously-unsubscribed address is NOT reactivated by a bare submit —
    anyone can type anyone's email into the public form, so only a click on the
    emailed confirm link (proof of inbox access) brings it back."""
    client.post("/subscribe", json={**_tok(), "email": "back@example.net"})
    token = _token_for(client, "back@example.net")
    client.post(f"/unsubscribe?token={token}")
    r = client.post("/subscribe", json={**_tok(), "email": "back@example.net"})
    body = r.json()
    assert body["ok"] is True
    assert "confirmation" in body["message"].lower()
    assert _subscriber_status(client, "back@example.net") == "unsubscribed"
    assert _confirm_token_for(client, "back@example.net")


def test_unsubscribe_unknown_token_shows_broken_link_page(client):
    """A truncated/line-wrapped token must NOT claim 'you've been unsubscribed'
    — the user would believe they're out while the digests keep coming."""
    for resp in (client.get("/unsubscribe?token=does-not-exist"),
                 client.post("/unsubscribe?token=does-not-exist")):
        assert resp.status_code == 200
        assert "looks broken" in resp.text.lower()
        assert "you've been unsubscribed" not in resp.text.lower()


def test_unsubscribe_post_one_click(client):
    """RFC 8058: mailbox providers POST with List-Unsubscribe=One-Click."""
    client.post("/subscribe", json={**_tok(), "email": "click@example.net"})
    token = _token_for(client, "click@example.net")
    r = client.post(f"/unsubscribe?token={token}",
                    data={"List-Unsubscribe": "One-Click"})
    assert r.status_code == 200
    assert _subscriber_status(client, "click@example.net") == "unsubscribed"
    con = sqlite3.connect(_client_db_path(client))
    src = con.execute(
        "SELECT source FROM subscriber_events WHERE event='unsubscribed'"
    ).fetchone()[0]
    con.close()
    assert src == "one-click"


# --- confirm-to-return (resubscribe confirmation) ---------------------------


def _confirm_token_for(client, email):
    con = sqlite3.connect(_client_db_path(client))
    row = con.execute(
        "SELECT confirm_token FROM subscribers WHERE email=?", (email,)
    ).fetchone()
    con.close()
    return row[0] if row else None


def _unsubscribe(client, email):
    client.post("/subscribe", json={**_tok(), "email": email})
    client.post(f"/unsubscribe?token={_token_for(client, email)}")


def test_confirm_get_does_not_mutate(client):
    """Mail-gateway prefetches GET every body link — a mutating GET would let
    an abuser's signup reactivate a victim with no human click at all."""
    _unsubscribe(client, "ghost@example.net")
    client.post("/subscribe", json={**_tok(), "email": "ghost@example.net"})
    token = _confirm_token_for(client, "ghost@example.net")
    r = client.get(f"/confirm?token={token}")
    assert r.status_code == 200
    assert "resume the daily digest" in r.text.lower()  # confirm page w/ POST form
    assert _subscriber_status(client, "ghost@example.net") == "unsubscribed"


def test_confirm_post_reactivates_and_clears_token(client):
    _unsubscribe(client, "return@example.net")
    client.post("/subscribe", json={**_tok(), "email": "return@example.net"})
    token = _confirm_token_for(client, "return@example.net")
    r = client.post(f"/confirm?token={token}")
    assert r.status_code == 200
    assert "back on the list" in r.text.lower()
    assert _subscriber_status(client, "return@example.net") == "active"
    # Single-use: token cleared, and the lifecycle event is attributed.
    assert _confirm_token_for(client, "return@example.net") is None
    con = sqlite3.connect(_client_db_path(client))
    src = con.execute(
        "SELECT source FROM subscriber_events WHERE event='resubscribed'"
    ).fetchone()[0]
    con.close()
    assert src == "email-confirm"


def test_confirm_unknown_token_shows_broken_link_page(client):
    for resp in (client.get("/confirm?token=nope"), client.post("/confirm?token=nope")):
        assert resp.status_code == 200
        assert "looks broken" in resp.text.lower()
        assert "back on the list" not in resp.text.lower()


def test_confirm_email_send_is_throttled_per_address(client, monkeypatch):
    """Repeated /subscribe hits for the same suppressed address must not send
    repeated confirmation emails (the form would otherwise be a mail-bomb)."""
    import integuide.email as integuide_email

    # Sign up + leave BEFORE the capture attaches — the signup's welcome email
    # would otherwise pollute the confirm-flow event log below.
    _unsubscribe(client, "bomb@example.net")

    events = []

    async def _fake_send(self, to, subject, text, **kw):
        events.append(("send", to))
        return {"id": "<test@mailgun>"}  # a successful send stamps the throttle

    async def _fake_unsuppress(self, address):
        events.append(("unsuppress", address))
        return True

    monkeypatch.setattr(integuide_email.MailgunClient, "send", _fake_send)
    monkeypatch.setattr(
        integuide_email.MailgunClient, "delete_suppressions", _fake_unsuppress
    )
    client.post("/subscribe", json={**_tok(), "email": "bomb@example.net"})
    token_first = _confirm_token_for(client, "bomb@example.net")
    client.post("/subscribe", json={**_tok(), "email": "bomb@example.net"})
    # One send only — and Mailgun's own bounce/complaint suppression is cleared
    # BEFORE it, or the confirm email to a suppressed address is dropped at
    # delivery and the flow can't rescue exactly the readers it exists for.
    assert events == [
        ("unsuppress", "bomb@example.net"),
        ("send", "bomb@example.net"),
    ]
    # The pending token is stable across re-submits (same link stays valid).
    assert _confirm_token_for(client, "bomb@example.net") == token_first


def test_confirm_email_api_failure_retries_on_next_submit(client, monkeypatch):
    """MailgunClient.send returns None (not an exception) on an API error —
    the throttle must not stamp then, or a blip silences the confirm email
    for a whole resend window."""
    import integuide.email as integuide_email

    # Sign up + leave BEFORE the capture attaches — the signup's welcome email
    # would otherwise pollute the confirm-send call count below.
    _unsubscribe(client, "retry@example.net")

    calls = []

    async def _failing_send(self, to, subject, text, **kw):
        calls.append(to)
        return None

    async def _fake_unsuppress(self, address):
        return True

    monkeypatch.setattr(integuide_email.MailgunClient, "send", _failing_send)
    monkeypatch.setattr(
        integuide_email.MailgunClient, "delete_suppressions", _fake_unsuppress
    )
    monkeypatch.setattr(
        integuide_email.MailgunClient, "is_configured", property(lambda self: True)
    )
    client.post("/subscribe", json={**_tok(), "email": "retry@example.net"})
    client.post("/subscribe", json={**_tok(), "email": "retry@example.net"})
    assert len(calls) == 2


def test_confirm_flow_is_per_list(client):
    """Membership is per (address, list): a suppressed raw-feed row goes through
    confirm-to-return on its own, without touching the digest row."""
    client.post("/subscribe", json={**_tok(), "email": "duo@example.net"})
    client.post("/subscribe", json={**_tok(), "email": "duo@example.net", "list": "raw"})
    con = sqlite3.connect(_client_db_path(client))
    raw_token = con.execute(
        "SELECT unsubscribe_token FROM subscribers WHERE list_key='raw'"
    ).fetchone()[0]
    con.close()
    client.post(f"/unsubscribe?token={raw_token}")

    r = client.post("/subscribe", json={**_tok(), "email": "duo@example.net", "list": "raw"})
    assert "resume the raw feed" in r.json()["message"]
    con = sqlite3.connect(_client_db_path(client))
    confirm = con.execute(
        "SELECT confirm_token FROM subscribers WHERE list_key='raw'"
    ).fetchone()[0]
    rows = dict(con.execute("SELECT list_key, status FROM subscribers").fetchall())
    con.close()
    assert rows == {"digest": "active", "raw": "unsubscribed"}

    r = client.post(f"/confirm?token={confirm}")
    assert "raw feed" in r.text.lower()
    con = sqlite3.connect(_client_db_path(client))
    rows = dict(con.execute("SELECT list_key, status FROM subscribers").fetchall())
    con.close()
    assert rows == {"digest": "active", "raw": "active"}


def test_suppressed_address_needs_confirmation_too(client):
    """Bounce/complaint suppression (status=unsubscribed via the events
    webhook) takes the same confirm-to-return path as a manual unsubscribe."""
    client.post("/subscribe", json={**_tok(), "email": "flagged@example.net"})
    con = sqlite3.connect(_client_db_path(client))
    con.execute(
        "UPDATE subscribers SET status='unsubscribed' WHERE email=?",
        ("flagged@example.net",),
    )
    con.commit()
    con.close()
    r = client.post("/subscribe", json={**_tok(), "email": "flagged@example.net"})
    assert "confirmation" in r.json()["message"].lower()
    assert _subscriber_status(client, "flagged@example.net") == "unsubscribed"


# --- contact ----------------------------------------------------------------


def test_contact_stores_message(client):
    # A legitimate submission carries the anti-spam token the page JS fetched
    # (aged past the too-fast bar — see tests/test_contact_antispam.py for the
    # full trap matrix).
    from tests.test_contact_antispam import aged_token

    r = client.post(
        "/contact",
        json={"email": "u@x.com", "body": "Please add a source.", "form_ts": aged_token()},
    )
    assert r.json()["ok"] is True
    con = sqlite3.connect(_client_db_path(client))
    n = con.execute("SELECT count(*) FROM contact_messages").fetchone()[0]
    con.close()
    assert n == 1


def test_contact_empty_body_rejected(client):
    r = client.post("/contact", json={"email": "u@x.com", "body": "   "})
    assert r.json()["ok"] is False


# (Archive tests now live in tests/test_archive.py — the archive is its own feature.)


# --- rate limiter (unit) ----------------------------------------------------


def test_rate_limiter_allows_then_blocks():
    rl = _RateLimiter(max_hits=2, window_s=3600)
    assert rl.allow("ip") is True
    assert rl.allow("ip") is True
    assert rl.allow("ip") is False
    # a different key is independent
    assert rl.allow("other") is True


# --- Mailgun webhooks: hostile request shapes --------------------------------
#
# Both webhook URLs are guessable and their bodies client-supplied. A malformed
# request must fail the signature gate (403) or be acknowledged harmlessly —
# never raise inside the handler (a 500 makes Mailgun retry for hours).


def _mg_signature(key: str = "secret", token: str = "abc") -> dict:
    import hashlib
    import hmac
    import time

    ts = str(int(time.time()))
    sig = hmac.new(key.encode(), f"{ts}{token}".encode(), hashlib.sha256).hexdigest()
    return {"timestamp": ts, "token": token, "signature": sig}


def test_events_webhook_non_object_json_is_403_not_500(client, monkeypatch):
    from ai_news import config

    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    for body in ([], "x", 3, {"signature": "nope"}, {"signature": ["a"]}):
        r = client.post("/webhooks/mailgun/events", json=body)
        assert r.status_code == 403, body
    # A correctly signed event whose event-data isn't an object is acknowledged
    # (nothing to apply), not 500'd.
    r = client.post(
        "/webhooks/mailgun/events",
        json={"signature": _mg_signature(), "event-data": "junk"},
    )
    assert r.status_code == 200


def test_inbound_reply_oversized_sender_is_clamped_to_column(client, monkeypatch):
    """A reply that matches no in-review issue is kept as a ContactMessage; its
    address is clamped to the column (String(320)) so a hostile From header
    can't 500 the webhook on Postgres."""
    from ai_news import config

    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    huge = "a" * 400 + "@example.test"
    r = client.post(
        "/webhooks/inbound",
        data={**_mg_signature(), "subject": "Re: hello", "sender": huge,
              "body-plain": "just a note"},
    )
    assert r.status_code == 200
    con = sqlite3.connect(_client_db_path(client))
    email, body = con.execute(
        "SELECT email, body FROM contact_messages ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    con.close()
    assert body == "just a note"
    assert len(email) == 320 and email == huge[:320]


def test_inbound_retro_reply_routes_to_the_retro_channel(client, monkeypatch):
    """A reply to the post-send editor's note (subject marker ai-retro#<token>)
    is stored against that issue as a RETRO comment: kept for the weekly retro,
    never pending edits to an edition."""
    from ai_news import config

    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@example.test")
    db = _client_db_path(client)
    con = sqlite3.connect(db)
    con.execute(
        "INSERT INTO issues (id, run_date, status, subject, item_count, "
        "recipient_count, review_token, created_at) VALUES "
        "('11111111-1111-1111-1111-111111111111', '2026-09-03', 'sent', 'S', 1, "
        "0, 'tok-xyz', '2026-09-03 00:00:00')"
    )
    con.commit()
    con.close()

    r = client.post(
        "/webhooks/inbound",
        data={**_mg_signature(),
              "subject": "Re: [AI News review] Editor's note on the 2026-09-03 "
                         "digest [ai-retro#tok-xyz]",
              "sender": "rev@example.test",
              "body-plain": "The check-ins keep burying the good bit.",
              # The real shape: _spf_result reads the message-headers JSON, not
              # a form field. A bare "X-Mailgun-Spf" form key is invisible to it
              # and makes any SPF assertion vacuous.
              "message-headers": json.dumps([["X-Mailgun-Spf", "Pass"]])},
    )
    assert r.status_code == 200
    con = sqlite3.connect(db)
    kind, processed, body = con.execute(
        "SELECT kind, processed, body FROM review_comments ORDER BY created_at "
        "DESC LIMIT 1"
    ).fetchone()
    n_contact = con.execute("SELECT count(*) FROM contact_messages").fetchone()[0]
    con.close()
    assert kind == "retro"
    assert processed == 1          # never read as a pending edit
    assert "burying the good bit" in body
    assert n_contact == 0          # matched a real issue, so not a contact note


def test_inbound_retro_reply_with_an_unknown_token_is_a_contact_note(client, monkeypatch):
    """No tokenless fallback on this channel: an unmatched retro marker must
    degrade to a contact message, never attach to whatever is in review.

    The in-review issue below is the point — for a REVIEW-kind reply from the
    reviewer's own address, an unknown token falls through to "latest
    IN_REVIEW issue". A retro reply must NOT, or feedback about one edition
    gets filed against another."""
    from ai_news import config

    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@example.test")
    con = sqlite3.connect(_client_db_path(client))
    con.execute(
        "INSERT INTO issues (id, run_date, status, subject, item_count, "
        "recipient_count, review_token, created_at) VALUES "
        "('22222222-2222-2222-2222-222222222222', '2026-09-04', 'in_review', 'S', "
        "1, 0, 'tok-live', '2026-09-04 00:00:00')"
    )
    con.commit()
    con.close()

    r = client.post(
        "/webhooks/inbound",
        data={**_mg_signature(),
              "subject": "Re: Editor's note [ai-retro#nope]",
              "sender": "rev@example.test",
              "body-plain": "a thought",
              "message-headers": json.dumps([["X-Mailgun-Spf", "Pass"]])},
    )
    assert r.status_code == 200
    con = sqlite3.connect(_client_db_path(client))
    n_comments = con.execute("SELECT count(*) FROM review_comments").fetchone()[0]
    body = con.execute(
        "SELECT body FROM contact_messages ORDER BY created_at DESC LIMIT 1"
    ).fetchone()[0]
    con.close()
    assert n_comments == 0
    assert body == "a thought"


def test_inbound_retro_reply_accepted_on_the_token_despite_softfail(client, monkeypatch):
    """The token is the credential, as on the review channel — which accepts a
    token-bearing reply regardless of SPF and whose reply rewrites TODAY'S
    digest. A retro reply changes nothing until a human merges a PR, so gating
    it harder ran the asymmetry backwards: it only meant a maintainer behind a
    forwarder (softfail) found preview replies worked and retro replies vanished
    into a ContactMessage nothing reads."""
    from ai_news import config

    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", "secret")
    monkeypatch.setattr(config, "REVIEW_EMAIL", "rev@example.test")
    db = _client_db_path(client)
    con = sqlite3.connect(db)
    con.execute(
        "INSERT INTO issues (id, run_date, status, subject, item_count, "
        "recipient_count, review_token, created_at) VALUES "
        "('33333333-3333-3333-3333-333333333333', '2026-09-05', 'sent', 'S', 1, "
        "0, 'tok-soft', '2026-09-05 00:00:00')"
    )
    con.commit()
    con.close()

    r = client.post(
        "/webhooks/inbound",
        data={**_mg_signature(),
              "subject": "Re: Editor's note [ai-retro#tok-soft]",
              "sender": "rev@example.test",
              "body-plain": "the vibes column keeps repeating the lead",
              "message-headers": json.dumps([["X-Mailgun-Spf", "softfail"]])},
    )
    assert r.status_code == 200
    con = sqlite3.connect(db)
    kind, body = con.execute(
        "SELECT kind, body FROM review_comments ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    con.close()
    assert kind == "retro"
    assert "vibes column" in body


async def test_unsubscribe_and_confirm_posts_lock_the_row(session):
    """SUB-2 (2026-11-07 audit): overlapping POSTs (double-click, two tabs,
    one-click POST + the page's button) each read the old status and each
    logged an event — a first-time confirm also sent two welcomes. Both POST
    lookups take the row lock; SQLite ignores FOR UPDATE, so pin it on the
    statement as Postgres would run it."""
    from sqlalchemy.dialects import postgresql

    import server.routes as routes

    seen: list[str] = []
    real = session.execute

    async def _spy(stmt, *a, **kw):
        seen.append(str(stmt.compile(dialect=postgresql.dialect())))
        return await real(stmt, *a, **kw)

    session.execute = _spy
    await routes._do_unsubscribe("tok", session)
    await routes._subscriber_by_confirm_token("tok", session, lock=True)
    assert len(seen) == 2 and all("FOR UPDATE" in q for q in seen), seen
