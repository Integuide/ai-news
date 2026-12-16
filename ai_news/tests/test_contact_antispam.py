"""Contact-form anti-spam: the honeypot / required-token / timing traps and the
AI-agent override (ai_news/antispam.py).

Route-level tests drive POST /contact end-to-end and assert on what was
*stored*: a dropped submission still returns the byte-identical success
response, so the response body alone can't distinguish drop from delivery —
that's the point.
"""

from __future__ import annotations

import json
import sqlite3
import time

from ai_news import antispam


def _mint(age: float = 10.0, a: int = 4, b: int = 5) -> str:
    """A signed token backdated by ``age`` seconds (real mints are age 0)."""
    payload = json.dumps({"t": time.time() - age, "a": a, "b": b}).encode("utf-8")
    return antispam._sign(payload)


def aged_token(age: float = 10.0) -> str:
    """A valid, human-plausible token for other test modules' happy paths."""
    return _mint(age=age)


def _forge(age: float = 10.0, a: int = 4, b: int = 5) -> str:
    """A WELL-FORMED token whose signature doesn't verify — what a real user's
    token looks like across a SECRET_KEY rotation (the neutral case), as
    opposed to structureless gibberish (the hard-trip case)."""
    payload = json.dumps({"t": time.time() - age, "a": a, "b": b}).encode("utf-8")
    return f"{antispam._b64(payload)}.{antispam._b64(b'not-the-real-signature-1234')}"


def _stored_count(client) -> int:
    from tests.test_routes import _client_db_path

    con = sqlite3.connect(_client_db_path(client))
    n = con.execute("SELECT count(*) FROM contact_messages").fetchone()[0]
    con.close()
    return n


def _post(client, **overrides):
    payload = {"email": None, "body": "A real message about a source.", **overrides}
    return client.post("/contact", json=payload)


# --- the challenge endpoint ---------------------------------------------------


def test_challenge_endpoint_mints_matching_token(client):
    r = client.get("/api/contact-challenge")
    assert r.status_code == 200
    data = r.json()
    tok = antispam.read_token(data["token"])
    assert tok is not None
    a, b = (int(part.strip()) for part in data["question"].split("+"))
    assert tok.answer == a + b
    # The answer itself must never appear in the payload — only the operands.
    assert str(a + b) not in data["question"]
    assert data["question"] in data["note"]


# --- trap matrix ---------------------------------------------------------------


def test_valid_token_delivers(client):
    r = _post(client, form_ts=_mint(age=10))
    assert r.json()["ok"] is True
    assert _stored_count(client) == 1


def test_missing_token_is_silently_dropped(client):
    r = _post(client)
    # Byte-identical success response, nothing stored.
    assert r.json()["ok"] is True
    assert _stored_count(client) == 0


def test_filled_honeypot_is_silently_dropped(client):
    r = _post(client, form_ts=_mint(age=10), contact_ref="http://spam.example")
    assert r.json()["ok"] is True
    assert _stored_count(client) == 0


def test_too_fast_submission_is_silently_dropped(client):
    r = _post(client, form_ts=_mint(age=0.2))
    assert r.json()["ok"] is True
    assert _stored_count(client) == 0


def test_forged_token_is_neutral(client):
    # A bad signature on an otherwise WELL-FORMED token is what a real user's
    # token looks like across a SECRET_KEY rotation/restart — neutral, never a
    # silent drop.
    r = _post(client, form_ts=_forge(age=10))
    assert r.json()["ok"] is True
    assert _stored_count(client) == 1


def test_gibberish_token_is_silently_dropped(client):
    # The live 2026-07 spam wave: bots blanket-fill every field, so form_ts
    # arrives as random gibberish. That is not even structurally one of our
    # tokens — no legitimate client can send it — so it's a hard trip, not
    # the neutral forged-signature case.
    for junk in ("kRvwLhhCaYNxLwjvdoFFEdL", "AAAA.BBBB", "a.b.c", "!!!.???"):
        r = _post(client, form_ts=junk)
        assert r.json()["ok"] is True
    assert _stored_count(client) == 0


def test_hostile_payload_shapes_never_raise():
    # The payload is parsed BEFORE the signature check now (that's how forged
    # is told apart from malformed), so the parse runs on unverified bytes and
    # must be exception-tight — a crafted token must classify as malformed,
    # never 500 the route. "1e999" parses to float('inf') and int(inf) raises
    # OverflowError (caught by the security review, reproduced live).
    hostile = [
        '{"t": 0, "a": 1e999, "b": 1}',  # OverflowError from int(inf)
        '{"t": 1e999, "a": 1, "b": 1}',  # inf age must not blow up either
        '{"t": 0, "a": null, "b": 1}',
        '[1, 2, 3]',
        '"just a string"',
        '{"t": "not a number", "a": 1, "b": 1}',
        "[" * 220,  # deep nesting under the length cap: json's own error, caught
    ]
    for payload in hostile:
        token = f"{antispam._b64(payload.encode())}.{antispam._b64(b'sig')}"
        result = antispam.read_token(token)  # must not raise
        if result is not None:  # a shape that parses cleanly is just forged
            assert result.forged is True
        v = antispam.evaluate("", token, None)
        assert v.agent_verified is False


def test_oversized_token_is_malformed_not_parsed():
    # The parse runs on unverified bytes, so a giant payload must be rejected
    # on length alone — a '['*1490 nesting bomb raises RecursionError inside
    # json.loads if it ever reaches it (the auto-review's catch).
    bomb = f"{antispam._b64(('[' * 1490).encode())}.{antispam._b64(b'sig')}"
    assert len(bomb) > antispam.MAX_TOKEN_LENGTH
    assert antispam.read_token(bomb) is None
    v = antispam.evaluate("", bomb, None)
    assert v.drop is True and v.trap_label == "bad-token"


def test_stale_token_is_neutral(client):
    # Tab left open past MAX_TOKEN_AGE: delivered.
    r = _post(client, form_ts=_mint(age=antispam.MAX_TOKEN_AGE_SECONDS + 60))
    assert _stored_count(client) == 1


# --- the AI-agent override -----------------------------------------------------


def test_agent_answer_overrides_traps(client):
    token = _mint(age=0.1, a=7, b=8)  # too-fast AND honeypot tripped
    r = _post(
        client,
        form_ts=token,
        contact_ref="filled by a thorough agent",
        body="Hello, I curate a feed you may like. AGENT: 15",
    )
    assert r.json()["ok"] is True
    assert _stored_count(client) == 1


def test_agent_answer_in_honeypot_field_counts(client):
    token = _mint(age=0.1, a=3, b=9)
    _post(client, form_ts=token, contact_ref="AGENT: 12")
    assert _stored_count(client) == 1


def test_wrong_agent_answer_still_dropped(client):
    token = _mint(age=0.1, a=7, b=8)
    _post(client, form_ts=token, body="AGENT: 99")
    assert _stored_count(client) == 0


def test_stale_token_cannot_validate_agent_answer():
    tok = antispam.read_token(_mint(age=antispam.MAX_TOKEN_AGE_SECONDS + 60, a=2, b=2))
    assert antispam.agent_answer_is_valid(tok, "AGENT: 4") is False


def test_agent_marker_not_matched_inside_words():
    tok = antispam.read_token(_mint(a=7, b=8))
    # "userAgent: 15" must not read as an agent marker (word boundary).
    assert antispam.agent_answer_is_valid(tok, "my userAgent: 15 string") is False
    assert antispam.agent_answer_is_valid(tok, "AGENT: 15") is True


# --- unit: verdict labels ------------------------------------------------------


def test_evaluate_labels_all_tripped_traps():
    v = antispam.evaluate("filled", None, "hi")
    assert v.drop is True
    assert v.trap_label == "honeypot+no-token"


def test_evaluate_clean_submission():
    v = antispam.evaluate("", _mint(age=10), "a genuine message")
    assert v.drop is False
    assert v.agent_verified is False
    assert v.trap_label == ""


def test_evaluate_labels_bad_token():
    v = antispam.evaluate("", "gibberish-from-a-blast-all-bot", None)
    assert v.drop is True
    assert v.trap_label == "bad-token"


def test_forged_token_cannot_validate_agent_answer():
    # The answer inside an unverified payload is attacker-chosen: a bot must
    # not be able to mint its own {a, b} and "answer" it for the override.
    tok = antispam.read_token(_forge(a=2, b=2))
    assert tok is not None and tok.forged is True
    assert antispam.agent_answer_is_valid(tok, "AGENT: 4") is False


def test_forged_token_skips_timing_trap():
    # A forged token's age is attacker-controlled too — a too-fresh forged
    # token stays neutral (rotation case), it doesn't trip timing.
    v = antispam.evaluate("", _forge(age=0.1), None)
    assert v.drop is False
    assert v.trap_label == ""


def test_evaluate_without_fill_time_check():
    # The signup forms skip the timing trap (browser autofill submits fast);
    # the token-shape traps still apply.
    fresh = antispam.evaluate("", _mint(age=0.1), None, check_fill_time=False)
    assert fresh.drop is False
    junk = antispam.evaluate("", "junk", None, check_fill_time=False)
    assert junk.drop is True and junk.trap_label == "bad-token"
