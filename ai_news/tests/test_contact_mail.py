"""Where a contact-form message goes (``server/routes.contact``):
``CONTACT_EMAIL``, with its Reply-To the same inbox. The maintainer asked on
2026-12-19 for these to reach the site's public contact address instead of
his own inbox; production sets the address, and unset it falls back to
``MAINTAINER_EMAIL``, as it was."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from tests.test_contact_antispam import _mint

ROOT = Path(__file__).resolve().parent.parent


def _capture(monkeypatch):
    from integuide.email import MailgunClient

    sent: list[dict] = []

    async def fake_send(self, **kw):
        sent.append(kw)
        return "id"

    monkeypatch.setattr(MailgunClient, "send", fake_send)
    return sent


def test_a_contact_message_goes_to_the_contact_inbox_and_replies_there(client, monkeypatch):
    from ai_news import config

    monkeypatch.setattr(config, "MAINTAINER_EMAIL", "maintainer@example.com")
    monkeypatch.setattr(config, "CONTACT_EMAIL", "contact@example.org")
    sent = _capture(monkeypatch)
    r = client.post("/contact", json={"email": "Writer@Example.net", "form_ts": _mint(age=10),
                                      "body": "A source you might like."})
    assert r.status_code == 200 and r.json()["ok"] is True
    (mail,) = sent
    assert mail["to"] == "contact@example.org" and mail["reply_to"] == "contact@example.org"
    assert mail["subject"] == "[ai_news] contact message"
    # The writer's address is in the body, never in a header.
    assert mail["text"].startswith("From: writer@example.net\n")
    assert "maintainer@example.com" not in repr(mail)


def test_no_contact_inbox_no_mail(client, monkeypatch):
    from ai_news import config

    monkeypatch.setattr(config, "CONTACT_EMAIL", "")
    sent = _capture(monkeypatch)
    r = client.post("/contact", json={"email": None, "form_ts": _mint(age=10),
                                      "body": "Hello there."})
    assert r.status_code == 200 and sent == []


def _contact_email(env: dict) -> str:
    """``config.CONTACT_EMAIL`` as a fresh process reads it from ``env``
    (set in the environment, so the clone's own .env never decides it)."""
    out = subprocess.run(
        [sys.executable, "-c", "from ai_news import config; print(config.CONTACT_EMAIL)"],
        cwd=ROOT, env={**os.environ, **env}, capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_contact_email_falls_back_to_the_maintainer_address():
    assert _contact_email({"MAINTAINER_EMAIL": "m@example.com", "CONTACT_EMAIL": ""}) == (
        "m@example.com")
    assert _contact_email({"MAINTAINER_EMAIL": "m@example.com",
                           "CONTACT_EMAIL": " contact@example.org "}) == "contact@example.org"


def test_the_overview_names_where_contact_mail_and_reader_replies_go(client, monkeypatch):
    """So the production setting can be checked with the read token, masked."""
    from ai_news import config

    monkeypatch.setattr(config, "ADMIN_TOKEN", "f" * 40)
    monkeypatch.setattr(config, "ADMIN_READ_TOKEN", "r" * 40)
    monkeypatch.setattr(config, "CONTACT_EMAIL", "contact@example.org")
    monkeypatch.setattr(config, "DIGEST_REPLY_TO", "replies@example.org")
    full = client.get("/admin/api/overview", headers={"X-Admin-Token": "f" * 40}).json()["env"]
    assert (full["contact_email"], full["digest_reply_to"]) == (
        "contact@example.org", "replies@example.org")
    read = client.get("/admin/api/overview", headers={"X-Admin-Token": "r" * 40}).json()["env"]
    assert (read["contact_email"], read["digest_reply_to"]) == (
        "c***@example.org", "r***@example.org")
