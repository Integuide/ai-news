"""
Anti-spam protections for the public contact form AND the two signup forms.

The contact form is an unauthenticated endpoint that stores a message and emails
the maintainer, which makes it a magnet for automated form-spam bots (the
gibberish one-liners from throwaway addresses). ``/subscribe`` is worse: the
same bots list-bomb it with *harvested real addresses* (signups that arrive alongside
contact-spam hits from Tor exits),
which under single opt-in means digests to people who never signed up, hard
bounces, and spam complaints against a young sending domain. The pre-existing
per-IP rate limit is kept but is the wrong tool alone; these zero-friction,
server-side layers sit on top:

1. **Honeypot** — a decoy field hidden from sighted humans and assistive tech
   but present in the DOM. Blast-all bots fill every input they find; a
   non-empty honeypot is a strong bot signal. The field name is intentionally
   opaque (no 'email'/'url'/'website'/'name' token) so browser and
   password-manager autofill — which target fields by recognized name — never
   populate it: a false trip is a *silent drop* of a real user, the one failure
   mode this design works hardest to avoid.

2. **Required signed token + timing trap** — one HMAC-signed token, minted by
   ``GET /api/contact-challenge`` and fetched by the page's own JS, carries both
   an issue timestamp and the challenge operands (below). Our form is JS-only:
   every legitimate submission fetched the token itself, so a **missing token is
   a hard trip** — this kills blind JSON-POST bots. A **malformed token is a
   hard trip too**: bots that
   blanket-fill every field send gibberish in ``form_ts``, and gibberish is not
   even structurally one of our tokens — no legitimate client can produce it.
   A token that verifies but is implausibly *fresh* (< MIN_FILL_SECONDS) was
   fetch-then-POSTed by a bot, not read by a human (skipped for the signup
   forms — see ``evaluate``). **Well-formed-but-unverifiable ("forged") and
   stale tokens stay neutral**: a failed signature on an otherwise well-formed
   token is what a real user's token looks like across a SECRET_KEY rotation
   or restart, and a stale one is a tab left open — never punish a human on a
   technicality.

3. **AI-agent override (the deliberate door)** — we intentionally welcome
   good-faith messages from capable AI agents (this project serves them a raw
   feed on purpose). Rather than fight an arms race to *detect* them, we invite
   them to self-identify by answering a small per-token reasoning challenge:
   include ``AGENT: <answer>`` in the message, where ``<answer>`` is the result
   of ``<a> + <b>``. A correct answer *overrides* the traps (a thorough agent
   that filled the honeypot still gets through) and the maintainer email is
   tagged. The crux of why this is safe: the *answer* never appears in the DOM
   or the challenge JSON — only the operands do — and the expected answer is
   recovered server-side from the HMAC-signed token. A page-scraping bot can
   copy the question but cannot produce the answer without actually reasoning
   over the per-mint operands. Honestly framed: trivial arithmetic is a
   low-effort-bot filter, not a reasoning gate — a scripted solver that
   bothers to fetch the token and compute the sum defeats it. That's an
   accepted speed bump (blast-all bots don't bother), and the difficulty is
   tunable in ``new_challenge()`` if the door is ever abused.

When a submission trips a trap without a valid agent answer it is *silently
dropped*: the response is byte-for-byte the success response, so bots get no
feedback to adapt against. A ``logger.info`` line (trap label, no message body)
is emitted so effectiveness can be monitored in the logs.

Known, accepted property: a token is reusable for its full
``MAX_TOKEN_AGE_SECONDS`` lifetime, so an agent (or spammer) that reasons over
the operands once can reuse it across POSTs in that window. Welcoming reasoning
agents is the point; the per-IP rate limit bounds the volume.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import random
import re
import secrets
import time
from dataclasses import dataclass

from ai_news import config

logger = logging.getLogger(__name__)

# POST field names (also used by the page JS). The honeypot name is opaque on
# purpose — see the module docstring.
HONEYPOT_FIELD = "contact_ref"
TOKEN_FIELD = "form_ts"

# Minimum plausible seconds between fetching the page (which fetches the token)
# and submitting a real message. Conservative — real users essentially never
# submit this fast from a fresh page load; bots routinely do.
MIN_FILL_SECONDS = 3
# Tokens older than this are stale (tab left open, or a replayed token): the
# timing verdict stays neutral, but a stale token can no longer validate an
# agent answer.
MAX_TOKEN_AGE_SECONDS = 60 * 60  # 1 hour

# A genuine token (json payload + sha256 sig, both base64) runs ~120 chars;
# anything much longer is not ours and is rejected before parsing — the parse
# runs on UNVERIFIED bytes, so this also bounds what a crafted payload can
# feed json.loads (a deeply-nested "[[[[..." otherwise raises RecursionError
# past ~1000 levels — caught below too, but don't even go there).
MAX_TOKEN_LENGTH = 300

# Matches an agent self-identification marker like "AGENT: 43", "AGENT:43",
# "AGENT - 43". The leading \b keeps "AGENT" from matching as a substring of an
# unrelated word a human might paste ("userAgent: 15", "reagent: 15"), which
# would otherwise mislabel a delivered message as an AI agent. The separator
# class is restricted to ':', '-', and whitespace so we don't bridge "AGENT" to
# an unrelated number elsewhere in the text.
_AGENT_ANSWER_RE = re.compile(r"\bAGENT[:\s-]*(-?\d{1,6})", re.IGNORECASE)

# Signing key: derived from the shared SECRET_KEY when configured (domain-
# separated with a context string — SECRET_KEY also signs the shared package's
# JWTs, and two protocols must never share a raw signing key), else a
# per-process random key (single-worker dev; pre-restart tokens verify as
# forged → neutral).
_KEY: bytes = hmac.new(
    (config.SECRET_KEY or secrets.token_urlsafe(32)).encode("utf-8"),
    b"ai-news-contact-antispam-v1",
    hashlib.sha256,
).digest()


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _sign(payload: bytes) -> str:
    sig = hmac.new(_KEY, payload, hashlib.sha256).digest()
    return f"{_b64(payload)}.{_b64(sig)}"


@dataclass(frozen=True)
class TokenData:
    age: float  # seconds since mint
    answer: int  # expected challenge answer
    # Well-formed payload but the signature doesn't verify: what a real user's
    # token looks like across a SECRET_KEY rotation or restart, so it stays
    # neutral — but nothing inside it (age, answer) can be trusted, so it can
    # never satisfy the timing check or validate an agent answer.
    forged: bool = False

    @property
    def stale(self) -> bool:
        return self.age > MAX_TOKEN_AGE_SECONDS


def new_challenge() -> tuple[str, str]:
    """Return ``(question_text, signed_token)`` for a fresh challenge.

    Only the operands are rendered (in ``question_text``); the answer lives
    solely inside the HMAC-signed token, so it cannot be copied off the page.
    """
    a = random.randint(2, 19)
    b = random.randint(2, 19)
    payload = json.dumps({"t": time.time(), "a": a, "b": b}).encode("utf-8")
    return f"{a} + {b}", _sign(payload)


def read_token(token: str | None) -> TokenData | None:
    """Verify + decode a token.

    ``None`` means missing or **malformed** — not even structurally one of our
    tokens (no ``payload.sig`` shape, undecodable base64, or a payload that
    isn't our JSON). Bots that blanket-fill every form field send gibberish
    here, and that's a hard bot signal (a form-filling bot passed the old
    neutral-on-anything rule exactly this way). A token whose payload
    parses but whose *signature* doesn't verify returns ``TokenData(forged=
    True)`` instead: that's what a real user's token looks like across a
    SECRET_KEY rotation, so it stays neutral. (A determined attacker can craft
    a well-formed payload to reach the neutral bucket — the accepted price of
    never punishing a human on a technicality; blast-all bots don't bother.)
    """
    if not token:
        return None
    if len(token) > MAX_TOKEN_LENGTH:
        return None  # not even shaped like ours — malformed
    try:
        payload_b64, sig_b64 = token.split(".", 1)
        payload = _unb64(payload_b64)
        data = json.loads(payload)
        age = time.time() - float(data["t"])
        answer = int(data["a"]) + int(data["b"])
        sig = _unb64(sig_b64)
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
        # Malformed — no legitimate client ever sends this. This parse now runs
        # on UNVERIFIED bytes (signature is checked after, so forged-vs-
        # malformed can be told apart), so it must be exception-tight:
        # OverflowError covers int(float('inf')) from a JSON "1e999" literal,
        # RecursionError a deeply-nested payload (also pre-empted by
        # MAX_TOKEN_LENGTH — belt and braces for direct callers).
        return None
    expected = hmac.new(_KEY, payload, hashlib.sha256).digest()
    return TokenData(age=age, answer=answer, forged=not hmac.compare_digest(sig, expected))


def agent_answer_is_valid(token_data: TokenData | None, *texts: str | None) -> bool:
    """True if any of ``texts`` contains an ``AGENT: <n>`` marker whose number
    equals the answer encoded in the (fresh, verified) token."""
    if token_data is None or token_data.forged or token_data.stale:
        return False
    for text in texts:
        if not text:
            continue
        for match in _AGENT_ANSWER_RE.finditer(text):
            try:
                if int(match.group(1)) == token_data.answer:
                    return True
            except (TypeError, ValueError):
                continue
    return False


@dataclass(frozen=True)
class SpamVerdict:
    drop: bool  # silently drop the submission
    agent_verified: bool  # a valid AGENT answer rode the message
    trap_label: str  # which trap(s) fired, for logs + the maintainer email


def evaluate(
    honeypot: str | None,
    token: str | None,
    body_text: str | None,
    *,
    check_fill_time: bool = True,
) -> SpamVerdict:
    """Run the layered evaluation for one submission.

    ``check_fill_time=False`` skips the too-fast-to-be-human trap: the signup
    forms use it, because a returning reader with browser autofill can
    legitimately submit within seconds of page load — and silently dropping a
    real subscriber is the one failure mode this design must never have. The
    honeypot + token-shape traps alone stop the observed bots (they blanket-
    fill every field with gibberish).
    """
    data = read_token(token)
    traps = []
    if (honeypot or "").strip():
        traps.append("honeypot")
    if not (token or "").strip():
        traps.append("no-token")
    elif data is None:
        traps.append("bad-token")  # sent, but not even shaped like our token
    elif (
        check_fill_time and not data.forged and not data.stale
        and data.age < MIN_FILL_SECONDS
    ):
        traps.append("timing")
    # forged (well-formed but unverifiable — key rotation) and stale tokens
    # add no trap: neutral.

    agent = agent_answer_is_valid(data, body_text, honeypot)
    label = "+".join(traps)
    return SpamVerdict(drop=bool(traps) and not agent, agent_verified=agent, trap_label=label)
