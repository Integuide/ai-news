#!/usr/bin/env python
"""Weekly "subscribers leaving" audit — a plain-text report for a GitHub issue.

Reads ``GET /admin/api/churn`` (one pseudonymised row per departure) and
``GET /admin/api/analytics`` (gained/lost totals + the daily series) from a
running ai_news server and prints a markdown-ish report to stdout:

    AINEWS_ADMIN_READ_TOKEN=... python scripts/churn_report.py --days 8

(the read-only admin token is enough; the full AINEWS_ADMIN_TOKEN works too)

The output never contains an email address (the endpoint doesn't return any)
and this script never prints the token. The prior-window comparison comes from
a second analytics call with ``days=2N``: its dense daily series' first N days
ARE the prior window, so no date arithmetic happens here.

Exit codes: 0 = report printed, 1 = HTTP/network failure (status + body head
on stderr), 2 = neither token set. Every failure is non-zero so a CI
``set -o pipefail`` + ``tee`` guard catches it.
"""

from __future__ import annotations

import argparse
import os
import sys

import httpx

DEFAULT_BASE_URL = "https://news.integuide.com"
# The read-only token first: it is the one a session or CI job should hold.
TOKEN_VARS = ("AINEWS_ADMIN_READ_TOKEN", "AINEWS_ADMIN_TOKEN")

_DEPARTURE_EVENTS = ("unsubscribed", "bounced", "complained")


def _day(iso: str | None) -> str:
    """YYYY-MM-DD of an ISO timestamp (the table doesn't need the time)."""
    return (iso or "")[:10] or "-"


def _tenure(days: int | None) -> str:
    return f"{days}d" if days is not None else "-"


def _utm(utm: dict | None) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted((utm or {}).items())) or "-"


def _signed(n: int) -> str:
    return f"{n:+d}"


def _cell(value, limit: int = 120) -> str:
    """A markdown table cell. UTM strings, referrers and bounce reasons are
    outside-world text and the report is pasted into a fenced code block in a
    GitHub issue: pipes would split the column, newlines would break the table,
    and a backtick run could close the fence — so all three go, and the cell is
    capped."""
    text = str(value if value not in (None, "") else "-")
    text = text.replace("|", "/").replace("`", "'")
    text = " ".join(text.split())  # collapses newlines/tabs/runs of spaces
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _window_totals(series: list[dict]) -> dict:
    gained = sum(d.get("subscribed", 0) + d.get("resubscribed", 0) for d in series)
    lost = sum(sum(d.get(e, 0) for e in _DEPARTURE_EVENTS) for d in series)
    return {"gained": gained, "lost": lost, "net": gained - lost}


def render_report(churn: dict, analytics: dict, analytics_2n: dict | None = None) -> str:
    """The report text. ``analytics_2n`` is the analytics payload for a window
    twice as long; its first N daily points are the prior window."""
    days = int(churn.get("window_days") or analytics.get("window_days") or 0)
    series = analytics.get("series") or []
    totals = analytics.get("totals") or _window_totals(series)
    summary = churn.get("summary") or {}
    departed = churn.get("departed") or []
    by_event = summary.get("by_event") or {}

    prior_series = (analytics_2n or {}).get("series") or []
    if analytics_2n and len(prior_series) >= 2 * days:
        p = _window_totals(prior_series[:days])
        prior = f"prior window: {_signed(p['gained'])} / -{p['lost']} / net {_signed(p['net'])}"
    else:
        prior = "prior window: n/a"

    end = series[-1]["date"] if series else "?"
    out = [
        f"# ai_news churn audit — last {days} days (to {end} UTC)",
        "",
        f"Active digest subscribers: {churn.get('active_subscribers', analytics.get('active_subscribers', '?'))}",
        f"This window: {_signed(totals.get('gained', 0))} gained / "
        f"-{totals.get('lost', 0)} lost / net {_signed(totals.get('net', 0))}   ({prior})",
        f"Departures: {len(departed)} ("
        + ", ".join(f"{e} {by_event.get(e, 0)}" for e in _DEPARTURE_EVENTS)
        + f"); resubscribed: {summary.get('resubscribed_in_window', 0)}",
    ]
    # A departure with no ``list`` had no subscriber row at all (the endpoint
    # fills list/tenure/signup from the row): a Mailgun event on a send to a
    # non-subscriber — an author thank-you note, an ops-panel test send. It is
    # counted in "lost" (it is a deliverability event) but it is not a reader
    # leaving, and the 2026-09-11 report read as one until this line. The event
    # names come from the rows: usually a bounce/complaint, but a Mailgun-side
    # ``unsubscribed`` for an unknown address lands here too
    # (``review_routes._apply_delivery_event`` records it with no subscriber).
    unmatched = [r for r in departed if r.get("list") is None]
    if unmatched:
        events = ", ".join(
            f"{e} {n}" for e in _DEPARTURE_EVENTS
            if (n := sum(1 for r in unmatched if r.get("event") == e))
        )
        out.append(
            f"Unmatched: {len(unmatched)} of {len(departed)} ({events or 'other'}) — "
            "no subscriber row for these addresses: a send to a non-subscriber "
            "(an author thank-you note, an ops-panel test send); deliverability "
            "signal, not list churn"
        )
    # Messages Mailgun stopped retrying ("old", code 602): the receiving server
    # kept deferring and nothing refused the address, so the reader was kept
    # and these are not departures. Printed only when there are some, like the
    # Unmatched line (a week with none, or an older server whose payload has
    # no such key, prints nothing), one entry per address with its count.
    expired = churn.get("delivery_expired") or []
    if expired:
        per_id: dict[tuple[str, str], int] = {}
        for r in expired:
            key = (_cell(r.get("id"), 20), _cell(r.get("email_domain"), 40))
            per_id[key] = per_id.get(key, 0) + 1
        detail = ", ".join(f"{i} ×{n} ({d})" for (i, d), n in per_id.items())
        out.append(
            f"Expired deliveries: {len(expired)} — {detail}"
            " (Mailgun's retries ran out; reader kept, not a departure)"
        )
    out += [
        "",
        "## Departures (newest first)",
        "",
    ]
    if departed:
        out += [
            "| id | left (UTC) | event | list | source | tenure | signup source | signup utm | reason | domain |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in departed:
            out.append("| " + " | ".join(_cell(v) for v in (
                r.get("id"), _day(r.get("left_at")), r.get("event"), r.get("list"),
                r.get("source"), _tenure(r.get("tenure_days")), r.get("signup_source"),
                _utm(r.get("signup_utm")), r.get("reason"), r.get("email_domain"),
            )) + " |")
    else:
        out.append("No departures in the window.")

    def _kv(pairs) -> str:
        """A ``key count, key count`` line. A source is a visitor's utm_source,
        so each key gets the table cells' sanitizing, and its commas become
        ``;`` so that a source like ``x 99, web`` can't forge an extra entry.
        Keys that sanitize to the same string are summed, not overwritten."""
        merged: dict[str, int] = {}
        for k, v in pairs:
            key = _cell(k, 40).replace(",", ";")
            merged[key] = merged.get(key, 0) + v
        return ", ".join(f"{k} {v}" for k, v in merged.items()) or "none"

    # The gain side: the analytics payload counts each subscribed /
    # resubscribed event by its source (a signup's utm_source, else "web";
    # a confirm-to-return is "email-confirm").
    gained_by_source = [
        (s["source"], s["count"]) for s in analytics.get("signups_by_source") or []
    ]
    median = summary.get("median_tenure_days")
    out += [
        "",
        "## Summary",
        "",
        f"- by list: {_kv((summary.get('by_list') or {}).items())}",
        f"- by source: {_kv((summary.get('by_source') or {}).items())}",
        f"- gained by source: {_kv(gained_by_source)}",
        f"- tenure: {' · '.join(f'{k} {v}' for k, v in (summary.get('tenure_buckets') or {}).items()) or 'none'}"
        f" · median {'n/a' if median is None else f'{median:g}d'}",
        "",
        "## Daily (UTC): date gained lost",
        "",
    ]
    for d in series:
        gained = d.get("subscribed", 0) + d.get("resubscribed", 0)
        lost = sum(d.get(e, 0) for e in _DEPARTURE_EVENTS)
        out.append(f"{d['date']}  {gained}  {lost}")
    return "\n".join(out) + "\n"


def _get(client: httpx.Client, path: str, days: int) -> dict:
    """GET a JSON admin endpoint; exit 1 on any non-2xx / network failure."""
    try:
        r = client.get(path, params={"days": days})
    except httpx.HTTPError as e:
        print(f"FAIL: {path} — {type(e).__name__}: {e}", file=sys.stderr)
        raise SystemExit(1)
    if not 200 <= r.status_code < 300:
        print(f"FAIL: {path} returned HTTP {r.status_code}: {r.text[:300]}", file=sys.stderr)
        raise SystemExit(1)
    return r.json()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    # 8, as the weekly workflow pulls: a week plus the Friday it overlaps
    # (.github/workflows/ainews-subscriber-churn.yml says why).
    ap.add_argument("--days", type=int, default=8, help="window length (default 8)")
    ap.add_argument(
        "--base-url",
        default=os.getenv("AINEWS_BASE_URL") or DEFAULT_BASE_URL,
        help=f"server base URL (default: $AINEWS_BASE_URL or {DEFAULT_BASE_URL})",
    )
    args = ap.parse_args(argv)

    token = next((t for t in (os.getenv(v, "").strip() for v in TOKEN_VARS) if t), "")
    if not token:
        print(f"FAIL: neither {' nor '.join(TOKEN_VARS)} is set — export one and re-run.",
              file=sys.stderr)
        return 2
    days = max(1, min(args.days, 365))

    with httpx.Client(
        base_url=args.base_url.rstrip("/"),
        headers={"X-Admin-Token": token},
        timeout=30.0,
    ) as client:
        churn = _get(client, "/admin/api/churn", days)
        analytics = _get(client, "/admin/api/analytics", days)
        # The prior window needs 2N days; the endpoint caps at 365.
        analytics_2n = _get(client, "/admin/api/analytics", 2 * days) if 2 * days <= 365 else None

    sys.stdout.write(render_report(churn, analytics, analytics_2n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
