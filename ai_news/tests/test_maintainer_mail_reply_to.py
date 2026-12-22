"""Every mail to the maintainer either is answered through the review webhook
on purpose, or carries a Reply-To back to the inbox it went to.

Our From's inbound route is the review webhook (DEPLOY.md 6.5, a catch-all),
and a reply there with no token, from his own address, is read as a reply to
the edition in review (``review._issue_for_reply``'s fallback): during a
review window his "thanks" to a failure alert would commit the morning's send,
and anything longer would reach the editor as an edit. So an alert or notice
that is not part of the review loop says ``reply_to=<its own to>``, and the
review loop's own mails are named below.
"""
from __future__ import annotations

import ast

from tests.test_restore_hold import MAINTAINER, _modules

# Mails whose replies are meant to reach the webhook: the preview, the review
# loop's notices that carry the edition's token (or point him at the preview),
# the editor's note and correction acks (the retro thread), and the author
# notes' approval request. A new one is added here on purpose.
ANSWERED_BY_WEBHOOK = {
    "ai_news/pipeline/review.py::send_preview",
    "ai_news/pipeline/review.py::_notify_unconfirmed_correction",
    "ai_news/pipeline/review.py::_notify_late_reply",
    "ai_news/pipeline/review.py::_notify_reply_to_expired",
    "ai_news/pipeline/review.py::_send_revise_note",
    "ai_news/pipeline/review.py::_alert_revise_failure",
    "ai_news/pipeline/review.py::_alert_stub_hold",
    "ai_news/pipeline/review.py::notify_hold_expired",
    "ai_news/pipeline/corrections.py::_send_ack",
    "ai_news/pipeline/corrections.py::_send_not_applied",
    "ai_news/pipeline/author_notes.py::_send_approval_email",
}


def maintainer_sends(source: str, where: str) -> tuple[list[str], set[str]]:
    """(sends to the maintainer with no Reply-To, functions holding one)."""
    bare, holders = [], set()
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for c in ast.walk(fn):
            if not isinstance(c, ast.Call):
                continue
            if getattr(c.func, "id", getattr(c.func, "attr", None)) not in ("send", "send_checked"):
                continue
            kw = {k.arg: ast.unparse(k.value) for k in c.keywords if k.arg}
            if kw.get("to") not in MAINTAINER or "reply_to" in kw:
                continue
            key = f"{where}::{fn.name}"
            holders.add(key)
            if key not in ANSWERED_BY_WEBHOOK:
                bare.append(f"{key}:{c.lineno}")
    return bare, holders


def test_every_maintainer_mail_is_answered_by_the_webhook_or_carries_a_reply_to():
    bare, holders, modules = [], set(), 0
    for where, source in _modules():
        modules += 1
        b, h = maintainer_sends(source, where)
        bare += b
        holders |= h
    assert modules > 100  # it read the tree
    assert bare == [], "a reply to this mail would reach the review webhook: pass reply_to=<its to>"
    assert holders == ANSWERED_BY_WEBHOOK, "a webhook-answered mail moved or went: update the set"


def test_the_walker_catches_an_alert_with_no_reply_to():
    planted = (
        "async def new_alert(client):\n"
        "    await send_checked(client, to=config.ALERT_EMAIL, subject='s', text='t', what='w')\n"
        "async def fixed_alert(client):\n"
        "    await client.send(to=config.MAINTAINER_EMAIL, subject='s', text='t',\n"
        "                      reply_to=config.MAINTAINER_EMAIL)\n"
        "async def to_a_reader(client, sub):\n"
        "    await client.send(to=sub.email, subject='s', text='t')\n"
    )
    bare, holders = maintainer_sends(planted, "ai_news/new.py")
    assert [b.split(":")[2] for b in bare] == ["new_alert"]
    assert holders == {"ai_news/new.py::new_alert"}


async def test_send_checked_puts_the_reply_to_on_the_mail():
    from ai_news.monitoring import send_checked

    sent = []

    class _Client:
        async def send(self, **kw):
            sent.append(kw)
            return {"id": "x"}

    assert await send_checked(_Client(), to="m@example.com", subject="s", text="t",
                              what="w", reply_to="m@example.com")
    assert await send_checked(_Client(), to="m@example.com", subject="s", text="t", what="w")
    assert [m["reply_to"] for m in sent] == ["m@example.com", None]


# What a Reply-To may be: an address from our own settings, or none. (The bare
# name is ``send_checked`` passing on what its caller gave, which is walked too.)
OUR_REPLY_TO = {
    "config.REVIEW_EMAIL", "config.ALERT_EMAIL", "config.MAINTAINER_EMAIL",
    "config.CONTACT_EMAIL", "config.DIGEST_REPLY_TO or None",
    "config.AUTHOR_NOTES_REPLY_TO or None",
}


def foreign_reply_tos(source: str, where: str) -> list[str]:
    """Every ``reply_to=`` in one module that isn't from our settings, and
    every "Reply-To" key written into a dict (a send's ``headers``)."""
    nodes = list(ast.walk(ast.parse(source)))
    return [
        f"{where}: {ast.unparse(k.value)}"
        for c in nodes if isinstance(c, ast.Call)
        for k in c.keywords
        if k.arg == "reply_to" and ast.unparse(k.value) not in OUR_REPLY_TO
        and not (where == "ai_news/monitoring.py" and ast.unparse(k.value) == "reply_to")
    ] + [
        f"{where}: {ast.unparse(d)}" for d in nodes if isinstance(d, ast.Dict)
        for k in d.keys if isinstance(k, ast.Constant) and str(k.value).lower() == "reply-to"
    ] + [
        f"{where}: {ast.unparse(n)}" for n in nodes if isinstance(n, ast.Subscript)
        and isinstance(n.ctx, ast.Store) and isinstance(n.slice, ast.Constant)
        and str(n.slice.value).lower() == "reply-to"
    ]


def test_no_reply_to_carries_what_a_stranger_typed():
    """Nobody has checked that a typed address is the typist's, and an answer
    to it would go wherever they chose. One kind of module is let off: a form
    that exists so that its visitor is answered, which only the maintainer's
    own deployment has (server/main.py). Each checks the address strictly and
    has tests of its own."""
    found = [f for where, source in _modules() for f in foreign_reply_tos(source, where)]
    assert [f for f in found if not f.startswith("server/own_")] == []
    for planted in ("client.send(to=X, reply_to=body.email)", "client.send(headers={'Reply-To': body.email})",
                    "headers['Reply-To'] = body.email"):
        assert foreign_reply_tos(planted, "server/new.py"), planted
