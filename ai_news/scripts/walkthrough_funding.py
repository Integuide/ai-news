#!/usr/bin/env python
"""Walkthrough of Funding and Fellowships, day by day (docs/funding.md).

Correctness here lives in how the days compose, not in one function: a lead
is read, a row is made, an edition lists it once, the row is re-read, the
reminder goes out once, an extension re-arms it, a removal takes it off
everywhere. This script runs the REAL step, selection, SENT stamps, removal
and renderers over a month of invented days and prints what each one did:

  DAY 1   four items in the day's reporting: three leads, one company funding
          round that must never be one. A dated page, a rolling fund, and a
          page whose only date is an OPENING date the model nominates anyway.
  DAY 2   nothing new: no reads, no section.
  DAY 9   the weekly re-read of every open row; nothing is listed twice.
  DAY 15  the dated row is inside its reminder window: read again, "Closing
          soon". The maintainer removes the rolling fund by a Correction.
  DAY 16  reminded already: the fellowship is not read or listed again (the
          school's weekly re-read falls today).
  DAY 19  the date has passed everywhere: one last look finds an extension.
  DAY 25  inside the new window: reminded once more.
  DAY 29  the last look after the new date: the row is closed.
  /grants what the public page lists at the end.

Offline and deterministic: pages come from a dict, the model's answers from a
dict, the database is a throwaway SQLite file. No network, no key.

Run:  python scripts/walkthrough_funding.py
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
_TMP = tempfile.mkdtemp(prefix="walkthrough-funding-")
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_TMP}/walk.db"
os.environ["MAILGUN_API_KEY"] = ""
os.environ["AI_FUNDING_ENABLED"] = "true"
os.environ["AI_FUNDING_SCOUT_ENABLED"] = "false"

from sqlalchemy import select  # noqa: E402

from ai_news import config, db, digest, funding  # noqa: E402
from ai_news.anomalies import drain_anomalies  # noqa: E402
from ai_news.llm.provider import StubProvider  # noqa: E402
from ai_news.models import FundingLead, FundingOpportunity, Issue, IssueStatus, Item  # noqa: E402
from ai_news.pipeline import funding as step  # noqa: E402
from ai_news.pipeline import itemops, review  # noqa: E402
from server import templates  # noqa: E402

DAY1 = datetime(2027, 1, 10, 21, 0, tzinfo=timezone.utc)  # 08:00 11 Jan in Sydney

FELLOW = "https://fellowship.example/apply"
FUND = "https://fund.example/grants"
SCHOOL = "https://school.example/winter"
ROUND = "https://news.example/acme-raises"

_ABOUT = ("<p>Participants receive a stipend, mentorship from experienced researchers, compute "
          "credits and a cohort of peers working on the same problems. They may work remotely "
          "or from our offices, and we cover travel to two in-person workshops.</p>")


def _page(name: str, sentence: str) -> str:
    return (f"<html><head><title>{name}</title></head><body><h1>{name}</h1>"
            f"<p>We fund <b>technical AI safety</b> research.</p>{_ABOUT}<p>{sentence}</p>"
            "</body></html>")


def _answer(name, kind, note, **over) -> dict:
    base = {"page": "own_page", "official_urls": [], "same_as": None, "name": name,
            "funder": "Example Institute", "kind": kind, "note": note, "status": "open",
            "deadline": None, "rolling": False, "open_quote": None,
            "size_quote": None, "length_quote": None, "place": None, "remote": False}
    base.update(over)
    return base


PAGES = {
    FELLOW: _page("Example Alignment Fellowship", "The fellowship runs for three months in "
                  "London, with a monthly stipend of £3,000. Applications close 27 January 2027."),
    FUND: _page("Open Research Fund", "Typical grants are $10,000 to $150,000. We accept "
                "applications on a rolling basis."),
    SCHOOL: _page("Winter School on Evaluations", "Applications open on 3 February 2027."),
}
ANSWERS = {
    FELLOW: _answer("Example Alignment Fellowship", "fellowship",
                    "for early-career researchers", deadline="2027-01-27",
                    size_quote="a monthly stipend of £3,000", length_quote="three months",
                    place="London"),
    FUND: _answer("Open Research Fund", "grant", "for early-stage projects",
                  size_quote="$10,000 to $150,000", rolling=True, open_quote="We accept applications on a rolling basis."),
    # The model nominates the OPENING date as the deadline: our code must refuse it.
    SCHOOL: _answer("Winter School on Evaluations", "programme",
                    "for early-career researchers", deadline="2027-02-03"),
}


class Web:
    def __init__(self):
        self.fetched: list[str] = []

    async def __call__(self, url):
        self.fetched.append(url)
        if url not in PAGES:
            raise RuntimeError("404")
        return PAGES[url], url


class Reader(StubProvider):
    def __init__(self):
        self.reads: list[str] = []

    async def read_funding_page(self, url, page_text, links, open_rows, today, *,
                                repair=None):
        self.reads.append(url)
        return ANSWERS[url]


def say(text: str = "") -> None:
    print(text)


def head(title: str) -> None:
    say()
    say("=" * 80)
    say(f"  {title}")
    say("=" * 80)


WEB, READER = Web(), Reader()


async def day(n: int, title: str, *, items=(), send=True) -> Issue:
    """One morning: the step, then the edition's snapshot, then (``send``) the
    SENT stamps, exactly as ``pipeline/run.py`` and ``digest.send_issue`` order them."""
    now = DAY1 + timedelta(days=n - 1)
    run_date = config.editorial_today(now)
    head(f"DAY {n} — edition dated {run_date}: {title}")
    WEB.fetched.clear()
    READER.reads.clear()
    async with db.session_scope() as s:
        for url, text in items:
            s.add(Item(url=url, title=text, summary="", fetched_at=now - timedelta(hours=2),
                       categories={}))
            lead = bool(funding.LEAD_PATTERN.search(text))
            say(f"  item: {text!r}\n        -> {'a lead' if lead else 'NOT a lead'}")
        await s.flush()
        res = await step.run_funding_step(s, READER, run_date=run_date, scheduled_run=True,
                                          now=now)
        hosts = [u.split("/")[2].split(".")[0] for u in READER.reads]
        say(f"  fetched {len(WEB.fetched)}, model read {hosts or 'nothing'}, "
            f"outcomes {res.outcomes or '{}'}")
        issue = Issue(run_date=run_date, status=IssueStatus.ASSEMBLED,
                      subject=f"Digest {run_date}")
        s.add(issue)
        await s.flush()
        await step.snapshot_for_issue(s, issue, now=now)
        new, closing = digest.split_funding(digest._issue_funding(issue))
        if not (new or closing):
            say("  the edition has no Funding and Fellowships section")
        for e in new:
            say("  " + "\n  ".join(digest._funding_line_text(e)))
        if closing:
            say("  Closing soon:")
        for e in closing:
            say("  " + "\n  ".join(digest._funding_line_text(e, closing=True)))
        if new or closing:
            say()
            say("  what the reviewer's preview adds:")
            for line in review._render_funding_check_section(issue).splitlines()[10:]:
                say("    " + line)
        if send:
            issue.status = IssueStatus.SENT
            issue.sent_at = now
            await s.flush()
            await funding.mark_listed(s, issue)
        await _rows(s, now)
    for n_ in drain_anomalies():
        say(f"  ops note [{n_['stage']}]: {n_['message']}")
    return issue


async def _rows(s, now) -> None:
    today = funding.today_anywhere(now)
    rows = (await s.execute(select(FundingOpportunity)
                            .order_by(FundingOpportunity.name))).scalars().all()
    say()
    say("  rows after this run:")
    for r in rows:
        say(f"    {r.name[:30]:30} {funding.state(r, today):9} "
            f"{digest.funding_when(r.deadline, r.rolling):22} "
            f"{' · '.join(v for v in (r.size, r.length, r.place) if v):34} "
            f"announced={'yes' if r.announced_issue_id else 'no':3} "
            f"reminded={'yes' if r.reminded_issue_id else 'no'}")


async def main() -> None:
    db.init_db(os.environ["DATABASE_URL"])
    await db.create_all()
    itemops._fetch_page = WEB

    first = await day(1, "three leads and a company funding round", items=[
        (FELLOW, "Example Alignment Fellowship: applications now open"),
        (FUND, "Open Research Fund is accepting applications for safety projects"),
        (SCHOOL, "Winter School on Evaluations: apply now"),
        (ROUND, "Acme AI raises $400M Series C funding round at a $6B valuation"),
    ])
    async with db.session_scope() as s:
        leads = (await s.execute(select(FundingLead))).scalars().all()
        say(f"\n  leads on file: {sorted((l.url, l.outcome) for l in leads)}")
        say("  (the funding round is not among them: it was never fetched or read)")

    await day(2, "nothing new")
    await day(9, "the weekly re-read")

    head("DAY 15, before the run: a Correction on the DAY 1 edition removes the rolling fund")
    async with db.session_scope() as s:
        issue = await s.get(Issue, first.id)
        fund = (await s.execute(select(FundingOpportunity).where(
            FundingOpportunity.name == "Open Research Fund"))).scalar_one()
        removed = await funding.remove_lines(s, issue, [str(fund.id)],
                                             now=DAY1 + timedelta(days=14))
        say(f"  removed: {[r['name'] for r in removed]}; sent editions that keep their line "
            f"until corrected: {removed.sent_run_dates}")
        say(f"  DAY 1's stored lines now: "
            f"{[e['name'] for e in digest._issue_funding(issue)]}")
    await day(15, "inside the reminder window")
    await day(16, "the fellowship was reminded yesterday; only the school's weekly re-read")

    PAGES[FELLOW] = _page("Example Alignment Fellowship",
                          "The deadline has been extended to 6 February 2027.")
    ANSWERS[FELLOW] = dict(ANSWERS[FELLOW], deadline="2027-02-06")
    await day(19, "the date has passed everywhere; the page now gives an extension")
    await day(25, "inside the new window")
    await day(29, "after the new date: one last look, then closed")

    head("/grants at the end")
    async with db.session_scope() as s:
        opened, closed = await funding.public_rows(s, now=DAY1 + timedelta(days=28))
        say(f"  open:   {[(r.name, digest.funding_when(r.deadline, r.rolling)) for r in opened]}")
        say(f"  closed: {[(r.name, str(funding.closed_on(r))) for r in closed]}")
        html = templates.render_grants_page(opened, closed)
        say(f"  the page renders ({len(html)} chars); 'Open Research Fund' on it: "
            f"{'Open Research Fund' in html}")


if __name__ == "__main__":
    asyncio.run(main())
