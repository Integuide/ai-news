"""Pydantic request/response schemas for the web service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SubscribeRequest(BaseModel):
    email: str = Field(..., max_length=320)
    # True on the second submit after a "Did you mean …?" warning — the user
    # has seen the suggested correction and wants the typed address anyway.
    confirmed: bool = False
    # Which mailing list to join: the curated daily digest (default) or the
    # unfiltered raw feed (the deliberate-opt-in form on /sources). Validated
    # here so an unknown list is a 422, never a silent digest signup.
    list: Literal["digest", "raw"] = "digest"
    # Optional attribution — the landing page may forward UTM params / the page
    # URL so we can tell where signups come from. All best-effort; the route also
    # falls back to parsing the Referer header. We never collect IPs.
    utm_source: str | None = Field(default=None, max_length=64)
    utm_medium: str | None = Field(default=None, max_length=64)
    utm_campaign: str | None = Field(default=None, max_length=120)
    referrer: str | None = Field(default=None, max_length=500)
    # Anti-spam (ai_news/antispam.py): the signed challenge token the page JS
    # fetched at load, and the hidden honeypot field. Same machinery as the
    # contact form — /subscribe was being list-bombed with harvested addresses.
    form_ts: str | None = Field(default=None, max_length=1000)
    contact_ref: str | None = Field(default=None, max_length=500)


class SubscribeResponse(BaseModel):
    ok: bool
    message: str
    suggestion: str | None = None
    # The bare corrected address parsed out of ``suggestion`` ("you@gmail.com"),
    # so the client can prefill it instead of re-parsing prose.
    suggested_email: str | None = None


class ContactRequest(BaseModel):
    email: str | None = Field(default=None, max_length=320)
    body: str = Field(..., min_length=1, max_length=5000)
    # "contact" or "source_suggestion"; anything else is stored as "contact"
    # ("reply" and "tip" are the inbound webhooks' kinds: routes.contact).
    kind: str = Field(default="contact", max_length=30)
    # Anti-spam (ai_news/antispam.py): the decoy honeypot field (real users'
    # JS sends it empty) and the signed challenge token the page JS fetched
    # from /api/contact-challenge.
    contact_ref: str | None = Field(default=None, max_length=1000)
    form_ts: str | None = Field(default=None, max_length=1000)


class ContactResponse(BaseModel):
    ok: bool
    message: str


class ContactChallengeResponse(BaseModel):
    """A minted anti-spam token + the agent reasoning challenge (see
    ai_news/antispam.py — the answer is only recoverable server-side)."""

    token: str
    question: str
    note: str


class IssueSummary(BaseModel):
    id: str
    run_date: str
    subject: str | None
    item_count: int
    sent_at: str | None


class ArchiveResponse(BaseModel):
    issues: list[IssueSummary]


class ArchiveSearchTerm(BaseModel):
    term: str
    phrase: bool
    # Everything the term matched as (itself + synonyms); a phrase has one.
    variants: list[str]


class ArchiveSearchMatch(BaseModel):
    kind: str            # subject | intro | story | take | icymi | release | checkin | funding | vibes | lighter
    label: str
    heading: str
    url: str | None = None
    snippet: str


class ArchiveSearchResult(BaseModel):
    id: str
    run_date: str
    subject: str
    score: int
    matches: list[ArchiveSearchMatch]
    # Further passages in this edition that matched but aren't listed.
    more_matches: int = 0


class ArchiveSearchResponse(BaseModel):
    query: str
    terms: list[ArchiveSearchTerm]
    total: int                     # matching editions across every page
    results: list[ArchiveSearchResult]
    sort: str = "newest"           # newest | oldest | relevance
    section: str = ""              # stories | takes | releases | checkins | vibes, "" = all
    # "Did you mean": the query with a word the archive never uses corrected,
    # only when nothing matched and the correction finds something.
    suggestion: str | None = None
    page: int = 1
    # Another page follows (?page=page+1). A page past the last one is not an
    # error: it returns empty ``results`` with ``total`` unchanged.
    has_more: bool = False
    # The effective date bounds (the range preset ∩ the query's after:/before:/in:),
    # inclusive ISO dates, or null for unbounded.
    date_from: str | None = None
    date_to: str | None = None


class LatestIssue(BaseModel):
    id: str
    run_date: str
    subject: str | None
    sent_at: str | None
    # The digest's plain-text body as it was emailed, ending at the AI caveat:
    # no reply / forward / unsubscribe footer (mailbox lines, not content).
    text: str
    # The same edition as web HTML, from the renderer the archive's single-issue
    # page uses (``templates.render_issue_body``) — content only, no page chrome.
    # The landing page injects this so "Today's Issue" reads like the archive.
    html: str


class LatestIssueResponse(BaseModel):
    # ``None`` until the first edition has been sent.
    issue: LatestIssue | None = None


class RawFeedItem(BaseModel):
    """One item in the public raw-feed API (GET /api/raw).

    ``url`` is the stored third-party link, returned verbatim as data — a
    consumer rendering it as a hyperlink must apply its own http(s) scheme
    allowlist, as our surfaces do.
    """

    title: str
    url: str
    source: str | None = None
    author: str | None = None
    summary: str | None = None
    relevance_score: int | None = None
    # Scorer flag: substantive shortform (quote-card material). Flagged items
    # appear regardless of relevance_score — the scorer kept them alive below
    # the digest bar, so the raw feed carries them too.
    quick_take: bool = False
    # Deprecated (2026-08-08, The Lighter Side retired): permanently False, kept
    # so external consumers reading item["lighter_side"] don't KeyError — the
    # same no-deprecation-window reasoning that kept the DB columns. Retire the
    # field in a later release.
    lighter_side: bool = False
    categories: dict = Field(default_factory=dict)
    published_at: str | None = None
    fetched_at: str | None = None


class RawFeedResponse(BaseModel):
    window_hours: int
    total: int  # every item in the window; count is this response's share
    offset: int = 0
    count: int
    items: list[RawFeedItem]
