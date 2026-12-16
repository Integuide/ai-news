"""Nobody locked out or misled at the door (the 2026-11-11 /improve pass).

Three edges of the subscriber lifecycle, each found by reading the routes
against what a real reader would meet:

- an address with an apostrophe (``pat.o'hara@fabrikam.example.net``) was refused
  by the shared validator, at /subscribe and at /contact;
- /subscribe answered "we've emailed a confirmation link" when the 24-hour
  throttle or a Mailgun error meant nothing was sent, and "You're already
  subscribed" to a reader with a reconfirmation pending;
- a Mailgun permanent failure unsubscribed the reader and kept nothing of
  the SMTP code that says why.
"""

from __future__ import annotations

import sqlite3

from tests.test_contact_antispam import aged_token
from tests.test_routes import _client_db_path, _tok

APOSTROPHE = "pat.o'hara@fabrikam.example.net"


def _rows(client, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
    con = sqlite3.connect(_client_db_path(client))
    con.row_factory = sqlite3.Row
    try:
        return con.execute(sql, args).fetchall()
    finally:
        con.close()


# --- An apostrophe in the address ------------------------------------------------


def test_apostrophe_address_can_subscribe_and_leave(client):
    r = client.post("/subscribe", json={**_tok(), "email": "Pat.O'Hara@fabrikam.example.net"})
    assert r.json()["ok"] is True, r.json()
    (row,) = _rows(
        client, "SELECT email, status, unsubscribe_token FROM subscribers"
    )
    assert (row["email"], row["status"]) == (APOSTROPHE, "active")

    # The pages that print the address escape it (a bare ' would end a
    # single-quoted attribute if one ever wrapped it).
    page = client.get(f"/unsubscribe?token={row['unsubscribe_token']}")
    assert page.status_code == 200
    assert "pat.o&#x27;hara@fabrikam.example.net" in page.text
    assert APOSTROPHE not in page.text

    token = row["unsubscribe_token"]
    assert client.post(f"/unsubscribe?token={token}").status_code == 200
    (row,) = _rows(client, "SELECT status FROM subscribers")
    assert row["status"] == "unsubscribed"
    after = client.get(f"/unsubscribe?token={token}")
    assert "pat.o&#x27;hara@fabrikam.example.net" in after.text
    assert APOSTROPHE not in after.text


def test_apostrophe_address_can_use_the_contact_form(client):
    r = client.post(
        "/contact",
        json={
            "form_ts": aged_token(),
            "email": APOSTROPHE,
            "body": "Please add our agency's blog.",
        },
    )
    assert r.json()["ok"] is True, r.json()
    (row,) = _rows(client, "SELECT email FROM contact_messages")
    assert row["email"] == APOSTROPHE


# --- /subscribe says what happened to the confirmation email ---------------------


def _mailgun(monkeypatch, *, result=None, raises: Exception | None = None) -> list[str]:
    """A configured Mailgun whose ``send`` returns ``result`` (None = an API
    error, as the real client reports one) or raises. Returns the send log."""
    import integuide.email as integuide_email

    sent: list[str] = []

    async def fake_send(self, to, subject, text, **kw):
        sent.append(to)
        if raises is not None:
            raise raises
        return result

    async def fake_unsuppress(self, address):
        return True

    monkeypatch.setattr(integuide_email.MailgunClient, "send", fake_send)
    monkeypatch.setattr(integuide_email.MailgunClient, "delete_suppressions", fake_unsuppress)
    monkeypatch.setattr(
        integuide_email.MailgunClient, "is_configured", property(lambda self: True)
    )
    return sent


def _leave(client, email: str) -> None:
    """Subscribe, then unsubscribe through the reader's own link."""
    client.post("/subscribe", json={**_tok(), "email": email})
    (row,) = _rows(
        client, "SELECT unsubscribe_token FROM subscribers WHERE email=?", (email,)
    )
    client.post(f"/unsubscribe?token={row['unsubscribe_token']}")


def _risky(monkeypatch) -> None:
    from ai_news import signup_risk

    async def assess(ip):
        return "test: risky network"

    monkeypatch.setattr(signup_risk, "assess", assess)


def test_throttled_return_says_no_new_email_was_sent(client, monkeypatch):
    from server import routes

    # The reply names the window in words; this pins the two together.
    assert routes._CONFIRM_RESEND_WINDOW_S == 24 * 3600

    _leave(client, "back@example.net")
    sent = _mailgun(monkeypatch, result={"id": "<ok@mailgun>"})

    first = client.post("/subscribe", json={**_tok(), "email": "back@example.net"}).json()
    assert first["ok"] is True
    assert "We've emailed a confirmation link" in first["message"]

    second = client.post("/subscribe", json={**_tok(), "email": "back@example.net"}).json()
    assert sent == ["back@example.net"]  # one email, not two
    assert second["ok"] is True
    assert "We've emailed" not in second["message"]
    assert "in the last 24 hours" in second["message"]
    assert "spam" in second["message"]
    assert "tomorrow" in second["message"]


def test_failed_confirm_send_is_not_reported_as_sent(client, monkeypatch):
    _leave(client, "blip@example.net")
    sent = _mailgun(monkeypatch, result=None)  # Mailgun API error

    body = client.post("/subscribe", json={**_tok(), "email": "blip@example.net"}).json()
    assert sent == ["blip@example.net"]
    assert body["ok"] is False
    assert "emailed" not in body["message"]
    assert "try again" in body["message"]
    # The page reads a `suggestion` on a refusal as "probable typo, press
    # Subscribe again to confirm"; a failed send must not look like one.
    assert body.get("suggestion") is None

    # Nothing was stamped, so the retry really does send (and now says so).
    (row,) = _rows(client, "SELECT confirm_sent_at, status FROM subscribers")
    assert (row["confirm_sent_at"], row["status"]) == (None, "unsubscribed")
    sent2 = _mailgun(monkeypatch, result={"id": "<ok@mailgun>"})
    again = client.post("/subscribe", json={**_tok(), "email": "blip@example.net"}).json()
    assert sent2 == ["blip@example.net"]
    assert again["ok"] is True and "We've emailed" in again["message"]


def test_confirm_send_that_raises_is_a_failure_reply_not_a_500(client, monkeypatch):
    _leave(client, "timeout@example.net")
    _mailgun(monkeypatch, raises=RuntimeError("connect timeout"))
    r = client.post("/subscribe", json={**_tok(), "email": "timeout@example.net"})
    assert r.status_code == 200
    assert r.json()["ok"] is False
    assert "try again" in r.json()["message"]


def test_risk_gated_first_signup_reports_a_failed_or_throttled_send(client, monkeypatch):
    _risky(monkeypatch)
    sent = _mailgun(monkeypatch, result=None)
    body = client.post("/subscribe", json={**_tok(), "email": "new@example.net"}).json()
    assert sent == ["new@example.net"]
    assert body["ok"] is False and "try again" in body["message"]
    # The row exists, suppressed, so the retry is the first-time confirm again.
    (row,) = _rows(client, "SELECT status, confirmed_at, confirm_sent_at FROM subscribers")
    assert tuple(row) == ("unsubscribed", None, None)

    sent = _mailgun(monkeypatch, result={"id": "<ok@mailgun>"})
    ok = client.post("/subscribe", json={**_tok(), "email": "new@example.net"}).json()
    assert sent == ["new@example.net"]
    assert ok["ok"] is True and "Almost done" in ok["message"]

    throttled = client.post("/subscribe", json={**_tok(), "email": "new@example.net"}).json()
    assert sent == ["new@example.net"]
    assert throttled["ok"] is True
    assert "Almost done" not in throttled["message"]
    assert "in the last 24 hours" in throttled["message"]


def test_pending_reconfirmation_is_told_to_click_and_stays_pending(client, monkeypatch):
    """A reader who distrusts the "confirm you want to stay" email and goes to
    the site instead was told "You're already subscribed", and was removed at
    the deadline. Typing the address is not the confirmation (anyone can type
    one), so the row stays pending; the reply says where the answer is."""
    from datetime import datetime, timezone

    client.post("/subscribe", json={**_tok(), "email": "asked@example.net"})
    con = sqlite3.connect(_client_db_path(client))
    con.execute(
        "UPDATE subscribers SET confirm_token='tok-asked', confirm_sent_at=?",
        (datetime.now(timezone.utc).isoformat(),),
    )
    con.commit()
    con.close()
    sent = _mailgun(monkeypatch, result={"id": "<ok@mailgun>"})

    body = client.post("/subscribe", json={**_tok(), "email": "asked@example.net"}).json()
    assert body["ok"] is True
    assert "already subscribed" not in body["message"].lower()
    assert "Click the link in that email" in body["message"]
    assert "daily digest" in body["message"]
    assert sent == []  # the form sends nothing for an active row

    (row,) = _rows(client, "SELECT status, confirm_token FROM subscribers")
    assert tuple(row) == ("active", "tok-asked")
    events = [r["event"] for r in _rows(client, "SELECT event FROM subscriber_events")]
    assert "reconfirmed" not in events


def test_active_reader_with_nothing_pending_is_still_already_subscribed(client):
    client.post("/subscribe", json={**_tok(), "email": "here@example.net"})
    body = client.post("/subscribe", json={**_tok(), "email": "here@example.net"}).json()
    assert body == {
        "ok": True, "message": "You're already subscribed.",
        "suggestion": None, "suggested_email": None,
    }


# --- A bounce keeps the SMTP code that says why -----------------------------------

# What a recipient server typically answers. The text names the address, which
# is why it is never stored: the churn report is posted to a GitHub issue.
_SMTP_TEXT = (
    "550 5.1.1 <gone@contoso.example.net>: Recipient address rejected: User unknown "
    "in virtual mailbox table"
)


def _signed_event(event: str, recipient: str, **extra) -> dict:
    from tests.test_observability import _mg_event

    return _mg_event(event, recipient, **extra)


def _webhook_ready(monkeypatch) -> dict:
    from ai_news import config
    from tests.test_observability import _SIGNING_KEY

    monkeypatch.setattr(config, "ADMIN_TOKEN", "secret", raising=False)
    monkeypatch.setattr(config, "MAILGUN_WEBHOOK_SIGNING_KEY", _SIGNING_KEY)
    return {"X-Admin-Token": "secret"}


def test_smtp_status_reads_the_codes_and_never_the_text():
    from server.review_routes import _smtp_status

    # Mailgun's own field, when it sends one.
    assert _smtp_status({"delivery-status": {
        "code": 550, "enhanced-code": "5.1.1", "message": _SMTP_TEXT,
    }}) == {"code": 550, "enhanced": "5.1.1"}
    # Otherwise the enhanced code is read out of the server's reply text.
    assert _smtp_status({"delivery-status": {"code": 550, "message": _SMTP_TEXT}}) == {
        "code": 550, "enhanced": "5.1.1",
    }
    assert _smtp_status({"delivery-status": {
        "code": "552", "message": "", "description": "552-5.2.2 mailbox is full",
    }}) == {"code": 552, "enhanced": "5.2.2"}
    # Mailgun's own non-SMTP code for a do-not-send drop: a code, no status.
    assert _smtp_status({"delivery-status": {
        "code": 605, "description": "Not delivering to previously bounced address",
    }}) == {"code": 605}
    # An IP address in the text is not a status code.
    assert _smtp_status({"delivery-status": {
        "code": 554, "message": "554 blocked: 198.51.100.200 is listed",
    }}) == {"code": 554}
    assert _smtp_status({"delivery-status": {
        "code": 550, "message": "host 192.0.2.5.1.1 said no",
    }}) == {"code": 550}


def test_smtp_status_ignores_anything_that_is_not_a_code():
    """The payload is outside-world JSON: only a three-digit number and a
    class.subject.detail triple ever reach the event log."""
    from server.review_routes import _smtp_status

    for data in (
        {},
        {"delivery-status": None},
        {"delivery-status": "550 5.1.1"},
        {"delivery-status": []},
        {"delivery-status": {"code": True, "enhanced-code": 5.1}},
        {"delivery-status": {"code": "abc", "message": ["5.1.1"]}},
        {"delivery-status": {"code": 55000, "enhanced-code": "gone@contoso.example.net"}},
        {"delivery-status": {"code": -550, "enhanced-code": "5.1.1 <gone@contoso.example.net>"}},
        {"delivery-status": {"code": {"x": 1}, "message": "no status here"}},
    ):
        assert _smtp_status(data) == {}, data


def test_permanent_failure_stores_codes_and_churn_shows_them(client, monkeypatch):
    hdr = _webhook_ready(monkeypatch)
    client.post("/subscribe", json={**_tok(), "email": "gone@contoso.example.net"})
    r = client.post("/webhooks/mailgun/events", json=_signed_event(
        "failed", "gone@contoso.example.net", severity="permanent", reason="bounce",
        **{"delivery-status": {
            "attempt-no": 1, "code": 550, "message": _SMTP_TEXT,
            "description": "", "mx-host": "mx.contoso.example.net",
        }},
    ))
    assert r.status_code == 200

    # Which failures suppress is unchanged: a permanent failure still removes.
    (sub,) = _rows(client, "SELECT status FROM subscribers")
    assert sub["status"] == "unsubscribed"

    import json

    (ev,) = _rows(client, "SELECT meta FROM subscriber_events WHERE event='bounced'")
    meta = json.loads(ev["meta"])
    assert meta["code"] == 550 and meta["enhanced"] == "5.1.1"
    assert set(meta) == {"email", "reason", "severity", "lists", "code", "enhanced"}
    # Nothing of the server's sentence, and nothing else from delivery-status.
    assert "Recipient" not in ev["meta"] and "mx.contoso.example.net" not in ev["meta"]

    churn = client.get("/admin/api/churn", headers=hdr)
    (row,) = churn.json()["departed"]
    assert row["reason"] == "permanent: bounce: SMTP 550 5.1.1"
    assert "gone@contoso.example.net" not in churn.text and "Recipient" not in churn.text


def test_label_keeps_a_label_and_drops_anything_else():
    from server.review_routes import _label

    for ok in ("bounce", "generic", "suppress-bounce", "espblock", "permanent",
               "no such user", "old_style", " bounce "):
        assert _label(ok) == ok.strip(), ok
    for bad in ("", "   ", _SMTP_TEXT, "gone@contoso.example.net", "<gone>", "5.1.1",
                "user unknown: gone", "-bounce", "x" * 61, "two\nlines"):
        assert _label(bad) == "", bad


def test_a_reason_that_is_a_sentence_is_neither_stored_nor_logged(client, monkeypatch, caplog):
    """/privacy says a bounce keeps labels and codes, never the server's
    message, and that the application log shortens addresses. ``reason`` is
    Mailgun's label, but nothing held it to one (PR #957 review)."""
    import json

    hdr = _webhook_ready(monkeypatch)
    client.post("/subscribe", json={**_tok(), "email": "gone@contoso.example.net"})
    caplog.clear()

    with caplog.at_level("INFO", logger="server.review_routes"):
        # A soft bounce only logs.
        assert client.post("/webhooks/mailgun/events", json=_signed_event(
            "failed", "full@contoso.example.net", severity="temporary",
            reason="452 4.2.2 <full@contoso.example.net>: mailbox full")).status_code == 200
        # A permanent one stores an event.
        assert client.post("/webhooks/mailgun/events", json=_signed_event(
            "failed", "gone@contoso.example.net", severity="permanent", reason=_SMTP_TEXT,
            **{"delivery-status": {"code": 550, "message": _SMTP_TEXT}})).status_code == 200
        # An event name we don't know is logged, and it is outside-world text too.
        assert client.post("/webhooks/mailgun/events", json=_signed_event(
            "opened by <gone@contoso.example.net>", "gone@contoso.example.net")).status_code == 200

    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "soft-bounce for f***@contoso.example.net (no label)" in logged
    assert "gone@contoso.example.net" not in logged and "full@contoso.example.net" not in logged

    (ev,) = _rows(client, "SELECT meta FROM subscriber_events WHERE event='bounced'")
    meta = json.loads(ev["meta"])
    assert "reason" not in meta and meta["severity"] == "permanent"
    assert (meta["code"], meta["enhanced"]) == (550, "5.1.1")
    assert "Recipient" not in ev["meta"]

    (row,) = client.get("/admin/api/churn", headers=hdr).json()["departed"]
    assert row["reason"] == "permanent: SMTP 550 5.1.1"


def test_legacy_form_webhook_keeps_its_code(client, monkeypatch):
    """The old form-encoded webhook carries ``code`` and a free-text ``error``."""
    import json

    _webhook_ready(monkeypatch)
    client.post("/subscribe", json={**_tok(), "email": "old@contoso.example.net"})
    signed = _signed_event("bounced", "old@contoso.example.net")["signature"]
    r = client.post("/webhooks/mailgun/events", data={
        **signed, "event": "bounced", "recipient": "old@contoso.example.net",
        "code": "550", "error": "5.1.1 <old@contoso.example.net> user unknown",
    })
    assert r.status_code == 200
    (ev,) = _rows(client, "SELECT meta FROM subscriber_events WHERE event='bounced'")
    meta = json.loads(ev["meta"])
    assert (meta["code"], meta["enhanced"]) == (550, "5.1.1")
    assert "user unknown" not in ev["meta"]


def test_legacy_form_webhook_expired_delivery_keeps_the_reader(client, monkeypatch):
    """The form-encoded webhook names a hard bounce ``bounced`` and carries
    Mailgun's 602 as a string: still an expired delivery, not a bounce."""
    import json

    hdr = _webhook_ready(monkeypatch)
    client.post("/subscribe", json={**_tok(), "email": "slow@contoso.example.net"})
    signed = _signed_event("bounced", "slow@contoso.example.net")["signature"]
    r = client.post("/webhooks/mailgun/events", data={
        **signed, "event": "bounced", "recipient": "slow@contoso.example.net",
        "code": "602", "error": "Too old",
    })
    assert r.status_code == 200
    assert _rows(client, "SELECT id FROM subscriber_events WHERE event='bounced'") == []
    (ev,) = _rows(client, "SELECT meta FROM subscriber_events WHERE event='delivery_expired'")
    assert json.loads(ev["meta"]) == {"code": 602, "lists": ["digest"]}
    churn = client.get("/admin/api/churn", headers=hdr).json()
    assert churn["departed"] == []
    assert [row["still_active"] for row in churn["delivery_expired"]] == [True]


def test_event_without_delivery_status_reads_as_before(client, monkeypatch):
    hdr = _webhook_ready(monkeypatch)
    client.post("/subscribe", json={**_tok(), "email": "plain@contoso.example.net"})
    client.post("/webhooks/mailgun/events", json=_signed_event(
        "failed", "plain@contoso.example.net", severity="permanent", reason="bounce"))
    (row,) = client.get("/admin/api/churn", headers=hdr).json()["departed"]
    assert row["reason"] == "permanent: bounce"
