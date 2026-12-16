"""Run-scoped operational-anomaly ledger — pipeline problems, made reviewer-visible.

The 2026-08-05 review: the X API ran out of credits, the reply-link
materializer silently lost one of three requested posts (it is best-effort by
design), and the revise editor — with no way to learn why — guessed a wrong
explanation in its note. Every one of those failures was already a WARNING in
journald, where nobody looks until the weekly /check-logs. This module is the
same-day channel: failure paths call :func:`note_anomaly` alongside their
existing log line, and the pipeline drains the ledger onto the day's
``Issue.ops_notes`` — rendered as a reviewer-only OPERATIONAL NOTES block in
the preview email, and fed to the revise call as trusted context so the editor
explains problems from evidence instead of guessing around them.

Design mirrors the provider's in-memory LLM cost ledger (``llm/usage.py``):
a process-global list the pipeline drains at its own points — the provider and
the adapters are session-free, so they can't write the DB themselves. Repeat
anomalies (60 X accounts failing the same way) dedupe onto one entry with a
count, and the ledger is capped so a failure storm can't grow unbounded.

The contract on ``message``: it must be OUR OWN composed text — status codes,
counts, hostnames, exception class names — never raw third-party bytes (no
response bodies, no fetched titles). The notes render unfenced in the preview
email and the revise prompt precisely because they are trusted pipeline
telemetry; pasting attacker-controlled content into them would break that.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# Distinct (stage, message) entries kept before further NEW anomalies are
# counted but not stored — a failure storm must stay a bounded, readable list.
_MAX_ENTRIES = 40

_entries: list[dict] = []
_overflow = 0


# Notes that mean the EDITION ITSELF is worse than a normal day's, as opposed
# to the routine ones a healthy run carries (a fetch 403, a model failover, a
# dropped card): assembled by the deterministic stub, a section lost to a
# failure, new items left unscored. The preview leads its banner with these
# and marks its subject (review.render_preview); until 2026-11-11 a
# stub-assembled edition read like any other until the notes block, about 17
# phone screens down, and it shipped on silence (it is now held there:
# ``stub_assembled``; the other degraded editions still ship).
#
# Matched as (stage, a phrase of the message) because that is all a stored
# note is: Issue.ops_notes holds {stage, message, count, at}, with no severity,
# and the notes are written from a dozen call sites in four modules. A rule
# here needs no change at any of them and classifies the notes already stored;
# the cost is that rewording a note can silently unmatch it, so
# tests/test_review_maintainer_loop.py pins each phrase to the source file
# that writes it.
# The one note that means no editor chose, ordered or wrote the edition:
# ClaudeProvider.assemble's degrade to the deterministic stub. It is the only
# record of that (no column says it), and the only degraded note the review
# loop refuses to ship on silence (``stub_assembled``).
_STUB_ASSEMBLY = ("assembly", "deterministic fallback")

_DEGRADED_MARKERS: tuple[tuple[str, str], ...] = (
    _STUB_ASSEMBLY,                              # provider.assemble's stub degrade
    ("pipeline", "no retrospective sections"),   # run.py: the check-in step raised
    ("checkin", "check-in writer failed"),       # provider.write_checkin
    ("pipeline", "Vibes step failed"),           # run.py: the Vibes step raised
    ("vibes", "Vibes writer failed"),            # provider.write_vibes
    ("scoring", "could not be scored"),          # score.py: items left NEW
    ("llm-batch", "left unscored"),              # provider: refused groups over the cap
)


def is_degraded(note) -> bool:
    """Does this stored note say today's edition itself is degraded?"""
    if not isinstance(note, dict):
        return False
    stage, message = note.get("stage"), str(note.get("message") or "")
    return any(stage == s and marker in message for s, marker in _DEGRADED_MARKERS)


def stub_assembled(notes) -> bool:
    """Was the edition these notes belong to assembled by the stub fallback?

    True when ``Issue.ops_notes`` carries the note ``ClaudeProvider.assemble``
    files as it degrades. Such an edition is held, not sent, when nobody
    replies to its preview (``review.finalize_issue``). Narrower than
    :func:`is_degraded` on purpose: an edition that lost its Vibes or its
    check-in, or left items unscored, was still chosen and written by the
    editor, and ships on silence.
    """
    stage, marker = _STUB_ASSEMBLY
    return any(
        isinstance(n, dict) and n.get("stage") == stage
        and marker in str(n.get("message") or "")
        for n in notes or []
    )


def make_note(stage: str, message: str) -> dict:
    """One ledger entry, in the shape ``Issue.ops_notes`` stores.

    ``note_anomaly`` builds its entries with this. A caller that already
    holds the issue a note is about (``review.expire_superseded_hold``) can
    ``merge_notes(issue.ops_notes, [make_note(...)])`` instead of going
    through the run-scoped ledger, whose drain would also move every other
    pending note onto that issue.
    """
    return {
        "stage": stage,
        "message": message,
        "count": 1,
        # Date included: a note can be drained a process later (finalize
        # reads the morning run's ledger) and the Sydney-morning run
        # crosses UTC midnight, so bare HH:MM would be ambiguous.
        "at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }


def note_anomaly(stage: str, message: str) -> None:
    """Record an operational anomaly for same-day reviewer surfacing.

    ``stage`` is a short label for where it happened ("x-api", "fetch",
    "scoring", "editorial-model", …); ``message`` is our own composed
    description (see the module docstring's contract — never raw third-party
    bytes). Callers keep their own WARNING log line; this only records.
    Repeats of the same (stage, message) increment a count instead of
    stacking. Never raises — telemetry must not be able to break a run.
    """
    global _overflow
    try:
        for e in _entries:
            if e["stage"] == stage and e["message"] == message:
                e["count"] += 1
                return
        # The cap is for a storm of routine notes. A note that says the
        # edition itself is degraded is always kept: the run drains once,
        # after assembly, so on a morning with 40 distinct fetch failures the
        # stub-assembly note arrived last and was dropped, and with it the
        # preview's DEGRADED lead and the hold that reads it (stub_assembled).
        # They are a handful of fixed phrases, so this cannot grow the list.
        if len(_entries) >= _MAX_ENTRIES and not is_degraded(
            {"stage": stage, "message": message}
        ):
            _overflow += 1
            return
        _entries.append(make_note(stage, message))
    except Exception:  # pragma: no cover — belt for exotic inputs
        logger.exception("failed to record anomaly")


def drain_anomalies() -> list[dict]:
    """Return everything recorded since the last drain, and clear the ledger.

    Entries are ``{"stage", "message", "count", "at"}`` in arrival order, plus
    a final synthetic entry when the cap dropped further distinct anomalies.
    The pipeline drains onto ``Issue.ops_notes`` after assembly/check-ins AND
    after the preview/send step (a scheduled run is one process — a note left
    for "the next drain" would die with it), and ``apply_feedback`` drains
    both before the revise call (the reply-link fetch) and after it (an
    editorial failover during revise). A run that aborts before its drain
    points has its leftovers logged and discarded by ``_run_with_session``'s
    finally — never attached to a later run's issue. Anything noted outside a run
    (a probe, a webhook in the server process) rides along at that process's
    next drain, date-stamped so a stale note is legible.
    """
    global _overflow
    out = list(_entries)
    if _overflow:
        out.append({
            "stage": "anomalies",
            "message": f"{_overflow} further distinct anomalie(s) not listed "
                       f"(ledger capped at {_MAX_ENTRIES})",
            "count": 1,
            "at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        })
    _entries.clear()
    _overflow = 0
    return out


def merge_notes(existing: list | None, new: list[dict]) -> list[dict]:
    """Fold freshly-drained notes into an issue's stored ``ops_notes``.

    ``note_anomaly`` dedupes only within one drain; a retried finalize
    (a held reply re-run by a later catch-up tick) re-hits the same failure
    and would append the same entry to ``Issue.ops_notes`` again. Merging by
    ``(stage, message)`` instead sums the counts — honest ("failed N times
    across retries") without duplicate lines — and keeps the FIRST sighting's
    date-stamp. Returns a fresh list (JSON column mutation isn't
    change-tracked, so callers must reassign anyway); non-dict entries in a
    stored legacy value are passed through untouched.
    """
    merged: list = [dict(n) if isinstance(n, dict) else n for n in existing or []]
    by_key = {
        (n["stage"], n["message"]): n
        for n in merged
        if isinstance(n, dict) and "stage" in n and "message" in n
    }
    for n in new:
        prior = by_key.get((n.get("stage"), n.get("message")))
        if prior is not None:
            prior["count"] = prior.get("count", 1) + n.get("count", 1)
        else:
            merged.append(dict(n))
            by_key[(n.get("stage"), n.get("message"))] = merged[-1]
    return merged


# --- Memory across mornings (render-time only) --------------------------------

_DIGITS_RE = re.compile(r"\d+")


def note_key(note) -> tuple[str, str] | None:
    """A note's identity ACROSS editions: its stage and its message with every
    run of digits collapsed ("no citation signal for 37 paper(s)" and "… for 9
    paper(s)" are the same failure on two mornings). None for a legacy
    non-dict entry."""
    if not isinstance(note, dict) or "stage" not in note or "message" not in note:
        return None
    return str(note["stage"]), _DIGITS_RE.sub("#", str(note["message"]))


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def repeat_mornings(
    notes: list | None, history: list[list | None], *, lookback: int | None = None,
) -> dict[tuple[str, str], tuple[int, str]]:
    """Which of today's notes earlier editions also carried.

    ``history`` is the ``ops_notes`` of the previous SENT editions, newest
    first. Returns ``{note_key: (mornings, label)}`` for every note of
    ``notes`` that at least one of them carried, ``mornings`` counting today:
    "4th morning running" when the appearances are an unbroken run up to
    yesterday, "on 3 of the last 5 mornings" when there is a gap, and "8+
    mornings running" when every edition looked at carried it and there were
    ``lookback`` of them (the run may be longer than we looked).

    Pure, and for the preview's rendering only: the result is never stored.
    ``Issue.ops_notes`` stays the run's own ledger, which the post-send ack
    diffs and the revise prompt reads.
    """
    days = [{k for k in map(note_key, h or []) if k} for h in history]
    out: dict[tuple[str, str], tuple[int, str]] = {}
    for key in filter(None, map(note_key, notes or [])):
        seen = sum(key in day for day in days)
        if not seen:
            continue
        streak = next((i for i, day in enumerate(days) if key not in day), len(days))
        if streak < seen:
            label = f"on {seen + 1} of the last {len(days) + 1} mornings"
        elif lookback and seen >= lookback:
            label = f"{seen + 1}+ mornings running"
        else:
            label = f"{_ordinal(seen + 1)} morning running"
        out[key] = (seen + 1, label)
    return out
