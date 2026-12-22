"""SQLAlchemy models for ai_news.

All tables live in the ``ai_news`` schema (isolated from the shared package's
``shared`` schema). They inherit the shared declarative ``Base`` so their
metadata flows into the same migration tooling.

Design notes / seams:
- ``Item.categories`` is the **categorisation contract** the post-MVP trends
  layer queries — a stable JSON shape ``{capability_area, risk_type,
  governance_area, lab, topic, tags}``. Keep it additive (it's a schemaless JSON
  column, so adding a key needs no migration).
- ``Source.type`` + ``Source.config`` back the **source-adapter seam**: adding
  X/Slack later is a new ``type`` + adapter, no schema change.
- We **keep all history** — items and issues are never deleted; the assembly
  step dedupes new candidates against recent issues instead.

Status fields are plain strings (portable across SQLite/Postgres) with
``StrEnum`` vocabularies for use in code.
"""

import enum
import secrets
import uuid
from datetime import date, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ai_news.config import DB_SCHEMA
from ai_news.db import Base

# Shared mixins live in integuide.db; re-import for local use.
from integuide.db import TimestampMixin, UUIDMixin


# --- Vocabularies -----------------------------------------------------------


class SubscriberStatus(enum.StrEnum):
    # Single opt-in (Substack default): a subscriber is ACTIVE on signup. There
    # is no PENDING/verification state — double opt-in was dropped (see PLAN.md).
    ACTIVE = "active"
    UNSUBSCRIBED = "unsubscribed"


class SubscriberList(enum.StrEnum):
    """Which mailing list a Subscriber row belongs to.

    ``DIGEST`` is the curated daily digest (the default, the main product).
    ``RAW`` is the unfiltered raw feed: every AI-related item the pipeline
    ingested, sent daily with no assembly/curation — for readers who plug the
    links into their own tooling. One address may hold a row on each list
    (unique constraint is ``(email, list_key)``), each row with its own
    unsubscribe token so the per-list unsubscribe flow works unchanged.
    """

    DIGEST = "digest"
    RAW = "raw"


class SubscriberEventType(enum.StrEnum):
    """The subscriber-lifecycle transitions recorded in ``SubscriberEvent``."""

    SUBSCRIBED = "subscribed"  # brand-new signup
    RESUBSCRIBED = "resubscribed"  # a previously-unsubscribed address came back
    UNSUBSCRIBED = "unsubscribed"  # user-initiated (link click / one-click)
    BOUNCED = "bounced"  # hard bounce reported by Mailgun → auto-suppressed
    COMPLAINED = "complained"  # spam complaint reported by Mailgun → auto-suppressed
    # An active subscriber clicked a reconfirmation link (ai_news/reconfirm.py).
    # No status change, so analytics' gained/lost totals skip it; it is the
    # durable record that a human stands behind the address.
    RECONFIRMED = "reconfirmed"
    # Mailgun gave up on ONE message after its retry window ("old", code 602).
    # No status change and not a departure: the reader stays on the list, and
    # the row is what lets a run of them be noticed (review_routes).
    DELIVERY_EXPIRED = "delivery_expired"


class SourceType(enum.StrEnum):
    RSS = "rss"  # RSS / Atom / Substack / org blogs
    HTML = "html"  # server-rendered blog index pages that expose no feed (e.g. Anthropic)
    WEB_SEARCH = "web_search"  # general web-search agent
    MANIFOLD = "manifold"  # Manifold prediction-market swing monitor (component 11)
    X = "x"  # specific X/Twitter accounts' recent posts (official API, app-only read)
    HACKERNEWS = "hackernews"  # Hacker News front-page stories with traction (read-only Algolia API)
    LESSWRONG_SHORTFORM = "lesswrong_shortform"  # LessWrong Quick Takes (ForumMagnum GraphQL, no key)
    # Post-MVP adapters register their own types (slack, ...).


class ManifoldOutcome(enum.StrEnum):
    """The Manifold market shapes we track."""

    BINARY = "BINARY"  # a single YES probability
    MULTIPLE_CHOICE = "MULTIPLE_CHOICE"  # several answers, each with its own probability
    NUMBER = "NUMBER"  # numeric market: sum-to-one range buckets; tracked by expected value
    MULTI_NUMERIC = "MULTI_NUMERIC"  # newer numeric variant, same bucket shape
    DATE = "DATE"  # date market: range buckets over time; tracked by expected value


# Numeric markets carry no single YES probability — they're range buckets whose
# expected value moves. The monitor tracks them by that aggregate, not per-bucket.
NUMERIC_OUTCOMES: frozenset[str] = frozenset(
    {ManifoldOutcome.NUMBER, ManifoldOutcome.MULTI_NUMERIC, ManifoldOutcome.DATE}
)


class ItemStatus(enum.StrEnum):
    NEW = "new"  # ingested, not yet scored
    SCORED = "scored"  # relevance-scored (the assembly candidate pool)
    INCLUDED = "included"  # made it into an issue
    DROPPED = "dropped"  # scored below threshold / deduped out


class IssueStatus(enum.StrEnum):
    DRAFT = "draft"
    ASSEMBLED = "assembled"
    IN_REVIEW = "in_review"  # preview sent to the maintainer; awaiting reply / window
    SENT = "sent"
    # A held edition nobody answered, ended once a newer edition was SENT
    # (review.expire_superseded_hold, 2026-11-16). Terminal and never public:
    # the row stays (its token still routes a late reply to it, and its
    # ops_notes and draft_snapshot are the record) and its items went back to
    # the pool. Not "live": ux_issues_live_run_date does not count it.
    EXPIRED = "expired"
    # No FAILED state on purpose: a 0/N broadcast raises DigestDeliveryError and
    # leaves the issue retryable (see digest.send_issue).


class AuthorNoteStatus(enum.StrEnum):
    """Lifecycle of an author thank-you note (see pipeline/author_notes.py).

    Everything starts PENDING (drafted, awaiting the maintainer's reply
    approval) and only an explicit approval sends — the safe default for cold
    outreach is silence.
    """

    PENDING = "pending"  # drafted; nothing sends without approval
    # Claimed for a send (committed before the Mailgun call). Left here by a
    # crash or a failed commit, Mailgun may have accepted it: never re-sent.
    SENDING = "sending"
    SENT = "sent"  # approved by reply and delivered to the author
    DECLINED = "declined"  # the reply approved a subset that excluded it (or said no)
    EXPIRED = "expired"  # the approval window lapsed with no decision


class ReviewCommentKind(enum.StrEnum):
    """Which channel a maintainer reply came in on.

    ``REVIEW`` is the preview-email reply that the finalize step applies to that
    morning's edition. ``RETRO`` is the reply to the post-send editor's note —
    feedback written with the sent edition in hand, deliberately NOT applied to
    any edition (it arrives after the send by construction); it exists to reach
    the weekly ``/editorial-retro`` run, which is where a recurring complaint
    becomes a permanent prompt/source/config fix.
    """

    REVIEW = "review"
    RETRO = "retro"
    # A reply on either thread whose body begins "Correction:", on an edition
    # that is already SENT (``pipeline/corrections.py``): the one channel that
    # changes a sent edition's archive copy. Stored unprocessed; the next
    # finalize tick applies it. Never a late reply, never a retro item.
    CORRECTION = "correction"


class ContactKind(enum.StrEnum):
    CONTACT = "contact"
    SOURCE_SUGGESTION = "source_suggestion"
    REPLY = "reply"  # inbound email reply that didn't match an in-review issue
    TIP = "tip"  # tips-address mail we couldn't accept as a TipSubmission (fail-closed)


def _unsubscribe_token() -> str:
    return secrets.token_urlsafe(32)


# --- Models -----------------------------------------------------------------


class Subscriber(UUIDMixin, TimestampMixin, Base):
    """A mailing-list subscriber.

    A brand-new signup is ``active`` immediately — **single opt-in**, matching
    Substack's default (no double-opt-in verification for new addresses; see
    PLAN.md). ``confirmed_at`` records the signup/resubscribe time, not a
    separate confirmation step. The one exception is **confirm-to-return**: an
    address that previously left (unsubscribed, hard-bounced, or complained —
    all end up ``unsubscribed``) is never reactivated by a bare ``/subscribe``
    submit; it gets a ``confirm_token`` email and stays suppressed until the
    link is clicked (see ``/confirm`` in ``server/routes.py``).

    An ACTIVE row carrying a ``confirm_token`` is a pending **reconfirmation**
    (``ai_news/reconfirm.py``): it keeps receiving mail until the click, or
    until the daily sweep unsubscribes it ``RECONFIRM_DAYS`` after
    ``confirm_sent_at``. No other path leaves a token on an active row; keep it
    that way, since the pair is the marker.
    """

    __tablename__ = "subscribers"
    __table_args__ = (
        UniqueConstraint("email", "list_key", name="uq_subscribers_email_list"),
        Index("ix_subscribers_email_normalized", "email_normalized"),
        Index("ix_subscribers_status", "status"),
        # Unique among non-null tokens (migration 0013; both engines allow
        # multiple NULLs under a unique index) — the /confirm link credential.
        Index("ux_subscribers_confirm_token", "confirm_token", unique=True),
        {"schema": DB_SCHEMA},
    )

    email: Mapped[str] = mapped_column(String(320), nullable=False)
    email_normalized: Mapped[str] = mapped_column(String(320), nullable=False)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=SubscriberStatus.ACTIVE
    )
    # Which mailing list this row is a membership of (SubscriberList vocabulary).
    # Named list_key, not `list`, so the attribute never shadows the builtin in
    # queries/comprehensions. The column itself is also "list_key".
    list_key: Mapped[str] = mapped_column(
        String(20), nullable=False, default=SubscriberList.DIGEST
    )
    # One-click unsubscribe token (kept stable for the life of the subscriber).
    unsubscribe_token: Mapped[str] = mapped_column(
        String(64), nullable=False, default=_unsubscribe_token, unique=True
    )
    signup_source: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confirmed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    unsubscribed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Confirm-to-return: set while a previously-unsubscribed address has a
    # pending resubscribe confirmation (stable across re-submits; cleared on
    # confirm). ``confirm_sent_at`` throttles resends so the public signup form
    # can't be used to mail-bomb the address it names.
    confirm_token: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confirm_sent_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    @property
    def is_active(self) -> bool:
        return self.status == SubscriberStatus.ACTIVE


class SubscriberEvent(UUIDMixin, Base):
    """Append-only subscriber-lifecycle log — the demand-side history.

    The current-state columns on :class:`Subscriber` can't reconstruct growth,
    churn, or tenure (``confirmed_at`` is overwritten on resubscribe), so every
    transition is recorded here instead. ``source`` is where it originated
    (``web`` / a UTM source / ``mailgun`` / ``admin``); ``meta`` is a schemaless
    JSON bag — UTM + referrer for signups, bounce reason/severity for
    deliverability. We deliberately do **not** store IP addresses (GDPR/PECR).

    ``subscriber_id`` is nullable so an unmatched deliverability event (a bounce
    for an address we don't have) is still recorded, with the email in ``meta``.
    """

    __tablename__ = "subscriber_events"
    __table_args__ = (
        Index("ix_subscriber_events_subscriber_id", "subscriber_id"),
        Index("ix_subscriber_events_event", "event"),
        Index("ix_subscriber_events_created_at", "created_at"),
        {"schema": DB_SCHEMA},
    )

    subscriber_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.subscribers.id", ondelete="CASCADE"), nullable=True
    )
    event: Mapped[str] = mapped_column(String(20), nullable=False)
    source: Mapped[str | None] = mapped_column(String(64), nullable=True)
    meta: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Source(UUIDMixin, TimestampMixin, Base):
    """A configured ingestion source (the structured form of ``sources.md``)."""

    __tablename__ = "sources"
    __table_args__ = (
        UniqueConstraint("key", name="uq_sources_key"),
        {"schema": DB_SCHEMA},
    )

    key: Mapped[str] = mapped_column(String(80), nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    type: Mapped[str] = mapped_column(String(40), nullable=False, default=SourceType.RSS)
    url: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    # Adapter-specific configuration (feed overrides, query terms, ...).
    config: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    cursor: Mapped["SourceCursor"] = relationship(
        back_populates="source", uselist=False, cascade="all, delete-orphan"
    )


class SourceCursor(UUIDMixin, Base):
    """Per-source 'what's new since last run' marker."""

    __tablename__ = "source_cursors"
    __table_args__ = (
        UniqueConstraint("source_id", name="uq_source_cursors_source_id"),
        {"schema": DB_SCHEMA},
    )

    source_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.sources.id", ondelete="CASCADE"), nullable=False
    )
    last_seen_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_item_key: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    source: Mapped[Source] = relationship(back_populates="cursor")


class XIngestStat(UUIDMixin, Base):
    """Per-(run_date, X account, post-type) count — the cost-tracking ledger.

    One row per (source, kind) per day, written by ``ingest`` for ``x`` sources.
    Lets us see, per account and per type (original/reply/quote/retweet), how many
    posts we ingest — and at ``config.X_COST_PER_POST_USD`` per post, what they
    cost — so the replies/retweets policy can be tuned per account from real data
    (see ``ai_news.sources.x_stats.cost_report``). ``handle`` is denormalised so
    the report needs no join; ``count`` accumulates within a day across re-runs.
    """

    __tablename__ = "x_ingest_stats"
    __table_args__ = (
        UniqueConstraint("run_date", "source_id", "kind", name="uq_x_ingest_stats_day_source_kind"),
        Index("ix_x_ingest_stats_run_date", "run_date"),
        Index("ix_x_ingest_stats_handle", "handle"),
        {"schema": DB_SCHEMA},
    )

    run_date: Mapped[date] = mapped_column(Date, nullable=False)
    source_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.sources.id", ondelete="SET NULL"), nullable=True
    )
    handle: Mapped[str | None] = mapped_column(String(80), nullable=True)
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class LlmUsage(UUIDMixin, Base):
    """One row per Anthropic API response — the LLM cost ledger.

    Written by ``ClaudeProvider``'s two wire chokepoints (the synchronous
    ``messages.create`` inside ``_create_checked`` — which also catches
    pause_turn continuations, failover attempts, and tool-loop turns — and the
    Message Batches results loop), accumulated in memory and drained into the
    DB by ``ai_news.llm.usage.flush_llm_usage`` at the pipeline's commit
    points. ``stage`` is the feature label (scoring / assembly / revise /
    checkin / scout / tips / roundups / manifold / editorial_memo / research /
    author_notes).

    ``cost_usd`` is computed at record time from ``ai_news.llm.pricing`` (what
    we believed the call cost when it ran) — unless it has since been
    re-derived by ``scripts/reprice_llm_usage.py --apply`` after a price-table
    correction, in which case it is the cost under the corrected table and the
    record-time value survives only in that run's ``--csv`` dump. The raw
    token counts are kept so a corrected price table can re-derive totals.
    ``run_date`` is the editorial (Sydney) date, like every other edition-day
    column.
    """

    __tablename__ = "llm_usage"
    __table_args__ = (
        Index("ix_llm_usage_run_date", "run_date"),
        Index("ix_llm_usage_stage", "stage"),
        {"schema": DB_SCHEMA},
    )

    run_date: Mapped[date] = mapped_column(Date, nullable=False)
    stage: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(80), nullable=False)
    batch: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cache_read_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cache_write_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    web_search_requests: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Server-side web_fetch calls in the request (free — no per-request fee);
    # recorded so "does the editor actually read the articles?" is answerable
    # from the ledger instead of guessed (migration 0023).
    web_fetch_requests: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# Ingest-time clamp for ``Item.author`` (a Text column — no DB bound). Long
# enough for any real author list (~500 names), small enough to bound abuse.
ITEM_AUTHOR_MAX_LEN = 10_000


class Item(UUIDMixin, TimestampMixin, Base):
    """A single news item: ingested, scored, and possibly included in an issue."""

    __tablename__ = "items"
    __table_args__ = (
        UniqueConstraint("url", name="uq_items_url"),
        Index("ix_items_status", "status"),
        Index("ix_items_published_at", "published_at"),
        Index("ix_items_issue_id", "issue_id"),
        # The raw feed (email + /api/raw) windows on fetch time every day, so
        # keep it indexed as the table grows (~40k+ rows/year at current volume).
        Index("ix_items_fetched_at", "fetched_at"),
        {"schema": DB_SCHEMA},
    )

    source_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.sources.id", ondelete="SET NULL"), nullable=True
    )
    external_id: Mapped[str | None] = mapped_column(String(500), nullable=True)
    url: Mapped[str] = mapped_column(String(1000), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    # Unbounded (migration 0028 — was VARCHAR(300), which silently cut a long
    # arXiv author list to its first ~15 names before the author-notes step
    # could thank the rest). Ingest still clamps at ``ITEM_AUTHOR_MAX_LEN`` so a
    # hostile feed can't store megabytes in a byline.
    author: Mapped[str | None] = mapped_column(Text, nullable=True)
    # The organisation the item's AUTHOR(S) belong to, when the scorer could
    # tell from the title/summary (e.g. "UK AISI" for a paper, the lab behind
    # its own blog post). Model-derived (untrusted → escaped/fenced like every
    # third-party span); one input to the digest's attribution line
    # ("Author, Affiliation via Site" — see digest._fmt_source).
    author_affiliation: Mapped[str | None] = mapped_column(String(200), nullable=True)
    # A more specific publisher than the Source row, when one is known: the
    # individual lab behind a grouped web-search scout (e.g. "Alibaba Qwen"
    # under the single Chinese-labs scout) or the publication a model-added item
    # named (assembly/revise). When set, it doubles as the attribution line's
    # affiliation fallback and as effective_source_name (the LLM-facing name).
    source_label: Mapped[str | None] = mapped_column(String(200), nullable=True)
    # Cleaned text pulled from the source (used as scoring input).
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    published_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    # Relevance (set by the scoring step).
    relevance_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    relevance_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Categorisation contract for the trends layer. Stable shape:
    #   {"capability_area": str|None, "risk_type": str|None,
    #    "governance_area": str|None, "lab": str|None, "topic": str|None,
    #    "tags": [str, ...]}
    categories: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    # Reception / traction evidence for the LLM's importance judgement, never
    # rendered to readers. Schemaless (like categories — adding a key needs no
    # migration); known keys: hn_points, hn_comments (Hacker News), x_likes,
    # x_reposts (X public_metrics), lw_karma (LessWrong / Alignment Forum),
    # citations (Semantic Scholar, arXiv papers), manifold_bettors,
    # manifold_volume (market activity), corroborated_by (list of OTHER
    # source keys whose fetch returned this same URL — ingest's URL-dedup
    # records the duplicate instead of silently discarding the signal; a
    # second feed of one publication goes by the first row's key), x_name
    # (the X API's display name for the row's @handle author, cleaned; display
    # only — digest.x_author_name). Values
    # are numbers except corroborated_by and x_name; prompts whitelist + int-clamp them
    # (prompts._signals_line) so nothing here reaches the model unfenced as
    # text. NULL = no signals known.
    engagement: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    # LEGACY (The Lighter Side, dropped 2026-08-08): the scorer used to flag
    # fun-but-not-newsworthy items to close the digest with. Nothing sets or
    # reads it anymore; the column stays so old rows keep their history (no
    # destructive migration).
    lighter_side: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    # Set by the scorer: substantive SHORTFORM content — a notable tweet, quote,
    # or one-liner take from a researcher / lab / policymaker that carries real
    # signal but is too short or informal to stand as a news item. Eligible for
    # the "Quick Takes" section (the assembly editor picks up to a few); flagged
    # items stay candidates even below the news threshold. Kept OUT of the news
    # list, item_count, and trends.
    quick_take: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    # Editor's flag: "read the full piece rather than our summary" (the
    # reviewer's definition, retro 2026-11-06), independent of the item's
    # position. The assembly/revise editor sets it (and the reviewer can
    # ask for it via the review reply); most days it's False for every item,
    # occasionally a few are flagged. The digest renders a recommended headline
    # in **bold** (HTML email) or with a "[Recommended]" label (plain text +
    # archive). It does NOT imply the top story (position 0 is "the day's most
    # important"; recommended is "worth your time") — the two are orthogonal, so
    # the top story is bold only when it is also flagged recommended.
    recommended: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    # Set by the tips step: the maintainer submitted this item directly (an
    # email to the tips address — see ai_news.pipeline.tips). Tip items arrive
    # pre-scored at TIPS_ITEM_SCORE so the generic scorer can never bin them,
    # and the assembly prompt treats the flag as a strong inclusion default
    # (include unless there's a good reason not to). Survives on an item that
    # ALREADY existed from normal ingest when the maintainer tips its URL.
    maintainer_pick: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=ItemStatus.NEW
    )

    # Raw-feed watermark: when this item went out in the unfiltered raw-feed
    # broadcast (see ai_news.raw_feed), NULL if it never has. The idempotence
    # stamp — a re-run can only ever send unstamped items, and an item whose
    # scoring was retried a day late still ships in the next raw feed instead
    # of falling into a gap. Independent of digest/issue membership.
    raw_feed_sent_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Roundup-explosion watermark (see ai_news.pipeline.roundups): when this
    # item — an issue of a roundup newsletter (a Source whose config carries
    # {"roundup": true}) — was unpacked into its individual stories, NULL if
    # not yet. Stamped even when the unpack yields nothing ("considered"),
    # but left NULL on extraction *failure* so the next run retries while the
    # issue is still inside the candidate window. Extracted CHILD items are
    # stamped at birth (they carry the roundup source's id and would
    # otherwise be re-extracted as "issues" next run). Always NULL for items
    # from non-roundup sources.
    roundup_extracted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Issue membership (set by the assembly step).
    issue_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.issues.id", ondelete="SET NULL"), nullable=True
    )
    position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # The final one-line "why it matters" blurb shown in the digest.
    blurb: Mapped[str | None] = mapped_column(Text, nullable=True)
    # The blurb's inline supplementary links, pre-split at parse time exactly
    # like a check-in note's (migration 0025): ``[{"t": text, "u": url?}]``
    # runs that reconstruct ``blurb`` (which stays the canonical plain text —
    # prompts, retro export, and the text email's words all read it). NULL =
    # no inline links; renderers then just use ``blurb``. Spans always travel
    # with the text: any blurb rewrite replaces (or clears) them together.
    blurb_spans: Mapped[list | None] = mapped_column(JSON, nullable=True)

    # Eager-load by default: under async SQLAlchemy a lazy access outside the
    # loading greenlet raises MissingGreenlet. selectin keeps `.source` safe to
    # read anywhere (incl. detached, post-render).
    source: Mapped[Source | None] = relationship(lazy="selectin")
    issue: Mapped["Issue | None"] = relationship(back_populates="items")

    @property
    def effective_source_name(self) -> str:
        """The most specific source identifier for this item.

        ``source_label`` (the individual lab a grouped scout surfaced, or the
        publication a model-added item named) when set, else the feed-level
        ``source.name``, else ``""``. The single source of truth for "what
        published this" as LLM-facing context (scoring/assembly/revise); the
        reader-facing display label is composed separately by
        ``digest._fmt_source`` ("Author, Affiliation via Site"). Safe to read
        anywhere: ``source`` is ``selectin``-loaded.
        """
        return self.source_label or (self.source.name if self.source else "")


# The partial unique index's predicate (ux_issues_live_run_date). Migration 0035
# repeats it verbatim; keep the two in step.
LIVE_EDITION_PREDICATE = "status IN ('in_review', 'sent') AND run_date >= '2026-06-14'"


class Issue(UUIDMixin, TimestampMixin, Base):
    """A daily digest issue (the full sent-history; we keep everything)."""

    __tablename__ = "issues"
    __table_args__ = (
        Index("ix_issues_run_date", "run_date"),
        Index("ix_issues_status", "status"),
        # Unique among non-null tokens (both SQLite and Postgres allow multiple
        # NULLs under a unique index) — correlates inbound review replies.
        Index("ix_issues_review_token", "review_token", unique=True),
        # At most one live (IN_REVIEW or SENT) edition per run_date (ISSUE-9,
        # migration 0035): a second row for a day fails at its write instead
        # of reaching every subscriber as a second digest. The date bound is
        # production's archive floor; older rows are unseen early-MVP data.
        Index(
            "ux_issues_live_run_date", "run_date", unique=True,
            sqlite_where=text(LIVE_EDITION_PREDICATE),
            postgresql_where=text(LIVE_EDITION_PREDICATE),
        ),
        {"schema": DB_SCHEMA},
    )

    run_date: Mapped[date] = mapped_column(Date, nullable=False)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=IssueStatus.DRAFT
    )
    subject: Mapped[str | None] = mapped_column(Text, nullable=True)
    # LEGACY (2026-07-21): the opening paragraph was dropped from the product —
    # the subject line + blurbs carry the day. No longer written; kept so
    # already-sent editions still render their lede on the archive.
    intro: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Claude's Vibes — Claude's own first-person closing column, written by a
    # dedicated call (pipeline/vibes.py) once the rest of the edition is final,
    # so the writer reads the edition exactly as a reader will. Nullable (older
    # issues, a day the writer declined, or a quiet stub run). Canonical plain
    # text: paragraphs blank-line separated, stanza newlines kept.
    vibes: Mapped[str | None] = mapped_column(Text, nullable=True)
    # The column's inline links (0033): one list of ``{"t", "u"?}`` runs per
    # paragraph of ``vibes`` (``t`` keeps stanza newlines) — the blurb-spans
    # contract. None when the column carries no link; renderers then (and on
    # any spans/text disagreement) fall back to the plain text.
    vibes_spans: Mapped[list | None] = mapped_column(JSON, nullable=True)
    # LEGACY (The Lighter Side, dropped 2026-08-08): a display-only snapshot of
    # the one fun/charming pool item the assembly editor used to close the
    # digest with. JSON ``{"title", "url", "blurb", "source_name"}``. Nothing
    # writes it anymore; the renderers still read it so already-sent editions
    # keep their closing note on the archive (the ``Issue.intro`` precedent).
    lighter_side: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # "Quick Takes" — a display-only snapshot LIST of the shortform items the
    # assembly editor picked (from ``Item.quick_take``-flagged candidates):
    # ``[{"title", "url", "quote", "blurb", "source_name", "author",
    # "affiliation"}, ...]`` (plus ``"author_name"``, an X account's display
    # name, when we hold it); None/empty when none were flagged / picked.
    # Snapshotted (never linked Items) so the takes stay out
    # of the news list, item_count, trends, and the dedup lookback. ``quote``
    # is the item's own verbatim text (the tweet body / summary), NOT model
    # prose — the rendered card quotes it; ``blurb`` is the editor's optional
    # one-line framing note.
    quick_takes: Mapped[list | None] = mapped_column(JSON, nullable=True)
    # "In Case You Missed It" (migration 0030) — a display-only snapshot LIST
    # of OLDER pieces whose salience has risen since they were published (a
    # paper today's news cites, a tipped essay), a piece an edition already
    # ran only over a higher bar (2026-10-25; it used to be never-covered):
    # ``[{"title", "url", "blurb", "blurb_spans", "source_name",
    # "author", "affiliation", "published"}, ...]``; None on the (usual) day
    # nothing clears the bar. ``blurb`` is the editor's why-now note (plain
    # text; ``blurb_spans`` its inline-link runs, the blurb contract);
    # ``published`` is a short free-text date ("February 2026"). Snapshotted,
    # never linked Items — the entries stay out of the news list, item_count,
    # trends, and the dedup lookback; the attach step's covered check (a
    # repeat is kept and named to the reviewer) scans items + cards + these
    # entries across every SENT edition.
    icymi: Mapped[list | None] = mapped_column(JSON, nullable=True)
    # "Notable AI Releases" (migration 0032) — a display-only snapshot LIST of
    # the window's model/product releases, one standardised line each:
    # ``[{"name", "url", "thread_url", "aa_score", "cost", "kind", "note",
    # "source_name"}, ...]``; None when the edition lists none (hidden).
    # ``url`` is the announcement page the name links to, ``thread_url`` the
    # launch thread on X (or None), ``aa_score`` / ``cost`` short free-text
    # figures the editor READ ("AA Intelligence Index 68"; "$0.30 / $3 / $15
    # per MTok cached/in/out") or None, ``kind`` a short tag ("open weights",
    # "video"), ``note`` the one-clause why-notable. Snapshotted, never linked
    # Items — like the cards: out of the news list, item_count and trends; a
    # release listed by any SENT edition is never listed again
    # (``assemble.listed_release_keys``), while the same day's stories and
    # cards may cover it in depth.
    releases: Mapped[list | None] = mapped_column(JSON, nullable=True)
    # What this edition adds to releases PAST editions listed, shown under the
    # original line on /releases once this edition is visible, and nowhere
    # else (not the email, the web edition or any other surface): one dict per
    # release, {"name", "url"} the original line's own, "listed_on" the
    # run_date that listed it, "aa_score"/"cost"/"kind" the figures the editor
    # READ (or None), "note" what changed, "source_url" the page it was read
    # on. A sent edition's lines are never rewritten; this is how a past
    # release is brought up to date (``assemble._attach_release_updates``,
    # docs/editorial.md "Updates to a past release"). None when it adds none.
    release_updates: Mapped[list | None] = mapped_column(JSON, nullable=True)
    item_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    recipient_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    sent_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Human-review loop: the review-window anchor (stamped when the preview
    # EMAIL goes out — send_preview — so ingest/scoring/assembly latency doesn't
    # shrink the reviewer's window), plus an opaque token embedded in the
    # preview's subject so a reply can be matched back.
    review_sent_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    review_token: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # The preview email's text part exactly as it went to the reviewer
    # (migration 0024; reply token scrubbed). The reply is written against
    # THIS text, so the revise pass reads it back — resolving positional
    # references ("the second rejected story") and quoted-back lines without
    # guessing (fenced in the prompt; item ids still come from the pools).
    # None on editions sent before the column existed, or when no preview
    # email was rendered (no REVIEW_EMAIL configured). ``deferred``: this is
    # a 10-50KB blob and whole-Issue scans are common (trends reads every
    # SENT edition, the archive up to _MAX_ISSUES) — only apply_feedback
    # reads it, via an EXPLICIT column select, never attribute access on a
    # freshly-loaded row (async lazy loads raise MissingGreenlet).
    preview_email: Mapped[str | None] = mapped_column(
        Text, nullable=True, deferred=True
    )
    # The held latch: set when we've emailed the maintainer that the digest is
    # held. Two holds share it: a reviewer reply couldn't be applied (the reply
    # is still queued), or the stub fallback assembled the edition and nobody
    # replied to its preview (nothing is queued; review._hold_unreviewed_stub).
    # Guards against re-alerting on every scheduled
    # finalize while the issue stays IN_REVIEW; record_reply clears it so a fresh
    # reply gets a fresh alert.
    revise_alert_sent_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # The revise pass's reviewer-facing note (migration 0019) — what the editor
    # did with the reply and WHY a request was skipped or reshaped ("couldn't
    # retrieve the post", "already ran on <date>"). Also emailed to the
    # reviewer after the send (finalize's _send_revise_note); persisted so the
    # weekly retro (/admin/api/retro) can mine recurring blockers instead of
    # the note living only in one morning's inbox. None when no reply was
    # applied or the editor had nothing to flag.
    revise_note: Mapped[str | None] = mapped_column(Text, nullable=True)

    # The run's operational-anomaly ledger (migration 0022) — JSON list of
    # ``{"stage", "message", "count", "at"}`` drained from
    # ``ai_news/anomalies.py`` after assembly/check-ins (and again at
    # apply_feedback for finalize-time anomalies, e.g. a failed reply-link
    # fetch). Reviewer/editor-facing only: the preview email's OPERATIONAL
    # NOTES block and the revise prompt's trusted context — never rendered on
    # a subscriber or public surface. None when the run was clean.
    ops_notes: Mapped[list | None] = mapped_column(JSON, nullable=True)

    # Cross-day editorial memory (migration 0010). ``draft_snapshot`` captures
    # the assembled issue (subject/intro/ordered items+blurbs) BEFORE the revise
    # pass overwrites it in place, so a later edition can show "what we drafted →
    # the reply → what we published". ``editorial_memo`` is the distilled
    # standing-preferences memo that was active for this issue (stored per-issue
    # as an audit trail and so revise reuses the exact memo assembly used). Both
    # nullable: only captured from the day this shipped onward (no back-fill).
    draft_snapshot: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    editorial_memo: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Check-ins (migration 0015) — the retrospective "30 Days On" / "Six Months
    # On" sections: for each configured lookback that resolved to a past sent
    # edition, a short model-written "what has happened since" note. JSON list
    # of ``{"kind", "label", "target_issue_id", "target_run_date", "text",
    # "links": [{"title", "url"}]}``; None/[] → no sections (young archive, the
    # feature disabled, or the best-effort generation step failed). Set right
    # after assembly; the revise pass may edit or drop an entry on the
    # reviewer's ask, otherwise carried verbatim to send + the public archive.
    checkins: Mapped[list | None] = mapped_column(JSON, nullable=True)

    # Corrections made AFTER the edition was sent (migration 0036;
    # ``pipeline/corrections.py``). Append-only JSON list, one entry per
    # applied correction request:
    # ``{"at": <UTC ISO instant>, "date": <editorial ISO date>, "note": <the
    # one or two sentences readers see>, "request": <the maintainer's reply,
    # clamped>, "request_id": <the ReviewComment id>, "changes": [{"kind",
    # "op": "edited" | "removed", "field"?, "url"?, "thread_url"?, "title"?,
    # "before", "after"?}, ...]}``. Two readers. The public surfaces show
    # ``date`` + ``note`` and nothing else (``digest.issue_corrections``):
    # ``request`` and ``changes`` are the audit trail, the pre-correction
    # words included, and never leave the ops panel and the ack email. And
    # ``assemble.withdrawn_pages`` reads the ``removed`` changes, so a piece
    # a correction took down still counts as having run. None on an edition
    # never corrected.
    corrections: Mapped[list | None] = mapped_column(JSON, nullable=True)

    # "Funding and Fellowships" (migration 0042; docs/funding.md) — the
    # opportunities this edition lists, snapshotted from
    # ``funding_opportunities`` right after assembly
    # (``funding.select_for_edition`` → ``funding.snapshot``):
    # ``[{"opportunity_id", "why", "name", "funder", "kind", "note", "url",
    # "deadline", "rolling", "deadline_quote"}, ...]``, ``why`` being "new" or
    # "closing" and ``deadline`` an ISO date or "". Every surface reads the
    # snapshot, never the table, so a sent edition says what it said. None
    # when the edition lists none (no heading is drawn).
    funding: Mapped[list | None] = mapped_column(JSON, nullable=True)

    items: Mapped[list[Item]] = relationship(
        back_populates="issue", order_by="Item.position"
    )
    review_comments: Mapped[list["ReviewComment"]] = relationship(
        back_populates="issue", cascade="all, delete-orphan",
        order_by="ReviewComment.created_at",
    )


class ContactMessage(UUIDMixin, Base):
    """A 'contact the maintainer' message (web form, or later an email reply)."""

    __tablename__ = "contact_messages"
    __table_args__ = (
        Index("ix_contact_messages_created_at", "created_at"),
        {"schema": DB_SCHEMA},
    )

    email: Mapped[str | None] = mapped_column(String(320), nullable=True)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    kind: Mapped[str] = mapped_column(
        String(30), nullable=False, default=ContactKind.CONTACT
    )
    handled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class TipSubmission(UUIDMixin, Base):
    """A maintainer-forwarded news tip (an email to the tips address).

    Stored raw by the tips inbound webhook (``server/tips_routes.py``) after
    signature + sender-allowlist checks; the next daily run's tips step
    (``ai_news.pipeline.tips``) extracts the link(s), creates pre-scored
    ``maintainer_pick`` Items from them, and stamps ``consumed_at`` (the
    idempotence watermark — a re-run only ever processes unstamped rows).
    ``result`` records what the extraction produced, for traceability.
    """

    __tablename__ = "tip_submissions"
    __table_args__ = (
        Index("ix_tip_submissions_consumed_at", "consumed_at"),
        {"schema": DB_SCHEMA},
    )

    sender: Mapped[str | None] = mapped_column(String(320), nullable=True)
    subject: Mapped[str | None] = mapped_column(String(500), nullable=True)
    body: Mapped[str] = mapped_column(Text, nullable=False, default="")
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    consumed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # {"items": [{"item_id", "url"}, ...]} — what the tips step made of this.
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class ReviewComment(UUIDMixin, Base):
    """A maintainer's natural-language reply on one of the two review channels.

    ``kind="review"`` (the default) is a reply to the digest *preview*: stored by
    the inbound-email webhook and applied by the finalize step to the issue
    before it goes out. ``processed`` guards against applying the same comment
    twice across finalize retries.

    ``kind="retro"`` is a reply to the post-send editor's note — the maintainer
    reacting to the edition that actually shipped. It is stored against the same
    issue but never applied to it (see :class:`ReviewCommentKind`); its
    destination is the weekly retro export.

    ``kind="correction"`` is a reply beginning "Correction:" on a SENT edition,
    from either thread. ``processed`` there means "settled": applied, read and
    declined, or given up on after ``attempts`` editor calls.
    """

    __tablename__ = "review_comments"
    __table_args__ = (
        Index("ix_review_comments_issue_id", "issue_id"),
        # Unique among non-null Message-Ids (many NULLs allowed): a Mailgun
        # redelivery of the same reply is stored once (ISSUE-10, migration 0035).
        Index("ux_review_comments_message_id", "message_id", unique=True),
        {"schema": DB_SCHEMA},
    )

    issue_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.issues.id", ondelete="CASCADE"), nullable=False
    )
    sender: Mapped[str | None] = mapped_column(String(320), nullable=True)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    # Which inbound channel this came in on (ReviewCommentKind). A "retro"
    # comment is never applied to an edition — finalize only ever reads
    # unprocessed comments on an IN_REVIEW issue, and a retro reply lands on an
    # issue that has already SENT — it rides to the weekly retro export instead.
    kind: Mapped[str] = mapped_column(
        String(16), nullable=False, default=str(ReviewCommentKind.REVIEW),
        server_default=str(ReviewCommentKind.REVIEW),
    )
    processed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # The inbound mail's Message-Id header, when it carried one: the
    # idempotency key for Mailgun redeliveries (migration 0035).
    message_id: Mapped[str | None] = mapped_column(String(998), nullable=True)
    # Editor calls already claimed for this reply (migration 0036). Only a
    # ``kind="correction"`` reply uses it: ``corrections.apply_corrections``
    # counts and commits the attempt BEFORE the call, so a call that dies
    # with its process is still counted and a failing request stops at
    # ``corrections.MAX_ATTEMPTS`` instead of spending one call per tick.
    attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    issue: Mapped[Issue] = relationship(back_populates="review_comments")


class AuthorNote(UUIDMixin, Base):
    """A drafted "your article was featured" note to a story's author.

    Created PENDING by the post-send author-notes step (``pipeline/
    author_notes.py``) after address discovery; the batch is emailed to
    ``REVIEW_EMAIL`` carrying ``approval_token``, and only the notes the
    maintainer's reply approves flip to SENT (subject/body/body_html are
    stored exactly as they will send, so what the reviewer approved is what
    goes out). One note per (item, recipient) ever — a co-authored story
    drafts one note per author with a published address (2026-08-25), and
    an item that has ANY note is never re-proposed (the idempotence
    watermark); ``recipient_email`` (stored lowercased) and ``author_name``
    (folded by ``author_notes.author_key``) back the per-person cooldown.

    ``approval_reply`` is the maintainer's reply as the approval step read it
    (own text only, the quoted approval email cut off), stamped on every note
    of the batch whether or not it parsed — the reply is the one place the
    maintainer comments on the notes themselves ("link the article too"), so
    the weekly editorial retro reads it from ``/admin/api/retro``.

    ``address_source`` is the discovery model's few words on WHERE the address
    is published (shown in the approval email so the maintainer can sanity-
    check the recipient); ``delivery_note`` is stamped by the Mailgun events
    webhook when a sent note bounces or draws a complaint — the honest signal
    on whether discovery found a real, live address.
    """

    __tablename__ = "author_notes"
    __table_args__ = (
        UniqueConstraint(
            "item_id", "recipient_email", name="uq_author_notes_item_recipient"
        ),
        Index("ix_author_notes_status", "status"),
        Index("ix_author_notes_approval_token", "approval_token"),
        Index("ix_author_notes_recipient_email", "recipient_email"),
        {"schema": DB_SCHEMA},
    )

    issue_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.issues.id", ondelete="SET NULL"), nullable=True
    )
    item_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.items.id", ondelete="CASCADE"), nullable=False
    )
    # 1-based ordinal within the batch — the number the approval email shows
    # and the reply's "send 1 and 3" resolves against.
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    author_name: Mapped[str] = mapped_column(String(200), nullable=False, default="")
    recipient_email: Mapped[str] = mapped_column(String(320), nullable=False)
    address_source: Mapped[str] = mapped_column(String(300), nullable=False, default="")
    subject: Mapped[str] = mapped_column(Text, nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    # The hyperlinked HTML part (None on pre-0027 rows → text-only send).
    body_html: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=AuthorNoteStatus.PENDING
    )
    approval_token: Mapped[str] = mapped_column(String(64), nullable=False)
    approval_reply: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    decided_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    sent_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # "bounced: ..." / "complained: ..." from the Mailgun events webhook.
    delivery_note: Mapped[str | None] = mapped_column(String(300), nullable=True)

    # Read-only conveniences for the retro export, which eager-loads them
    # explicitly (selectinload); ``lazy="raise"`` keeps every other
    # AuthorNote query (expiry sweep, approval batch) free of the extra
    # round trips and turns an unloaded access into a clear error instead of
    # an async MissingGreenlet.
    item: Mapped[Item] = relationship(lazy="raise", viewonly=True)
    issue: Mapped[Issue | None] = relationship(lazy="raise", viewonly=True)


# --- Manifold market-swing monitor (component 11) ---------------------------


class ManifoldMarket(UUIDMixin, TimestampMixin, Base):
    """A Manifold prediction market we track for rapid odds swings.

    We track a curated/discovered set of AI-relevant markets. ``answers`` holds
    the per-answer ``{id, text}`` metadata for MULTIPLE_CHOICE markets (empty for
    binary); the moving probabilities live on :class:`ManifoldSnapshot`.
    """

    __tablename__ = "manifold_markets"
    __table_args__ = (
        UniqueConstraint("manifold_id", name="uq_manifold_markets_manifold_id"),
        Index("ix_manifold_markets_tracked", "tracked"),
        Index("ix_manifold_markets_featured", "featured"),
        {"schema": DB_SCHEMA},
    )

    # Manifold's own contract id (stable across question edits).
    manifold_id: Mapped[str] = mapped_column(String(60), nullable=False)
    slug: Mapped[str | None] = mapped_column(String(300), nullable=True)
    url: Mapped[str] = mapped_column(String(1000), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    outcome_type: Mapped[str] = mapped_column(
        String(40), nullable=False, default=ManifoldOutcome.BINARY
    )
    # MULTIPLE_CHOICE: [{"id": str, "text": str}, ...]; binary: [].
    answers: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    group_slugs: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    volume: Mapped[float | None] = mapped_column(Float, nullable=True)
    unique_bettor_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    close_time: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    is_resolved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    resolution: Mapped[str | None] = mapped_column(String(40), nullable=True)
    # Whether the daily poll still refreshes this market.
    tracked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    # One of the most active tracked markets. Its one reader was the public
    # "Prediction markets" card, removed 2026-11-15; the ops panel still counts it.
    featured: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    last_polled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_swing_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    snapshots: Mapped[list["ManifoldSnapshot"]] = relationship(
        back_populates="market", cascade="all, delete-orphan",
        order_by="ManifoldSnapshot.run_date",
    )
    swings: Mapped[list["ManifoldSwing"]] = relationship(
        back_populates="market", cascade="all, delete-orphan",
        order_by="ManifoldSwing.run_date",
    )


class ManifoldSnapshot(UUIDMixin, Base):
    """One day's odds reading for a tracked market.

    One row per (market, run_date) — a same-day re-poll updates it in place.
    ``probability`` carries the YES odds for binary markets; ``answer_probs`` is
    the ``{answer_id: probability}`` map for MULTIPLE_CHOICE markets;
    ``expected_value`` carries the aggregate estimate for numeric markets (NUMBER/
    MULTI_NUMERIC/DATE), whose swing is a relative move in that value.
    """

    __tablename__ = "manifold_snapshots"
    __table_args__ = (
        UniqueConstraint("market_id", "run_date", name="uq_manifold_snapshots_market_run"),
        Index("ix_manifold_snapshots_market_id", "market_id"),
        Index("ix_manifold_snapshots_run_date", "run_date"),
        {"schema": DB_SCHEMA},
    )

    market_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.manifold_markets.id", ondelete="CASCADE"), nullable=False
    )
    run_date: Mapped[date] = mapped_column(Date, nullable=False)
    captured_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    answer_probs: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    # Numeric markets only: the expected value over the range buckets.
    expected_value: Mapped[float | None] = mapped_column(Float, nullable=True)

    market: Mapped[ManifoldMarket] = relationship(back_populates="snapshots")


class ManifoldSwing(UUIDMixin, Base):
    """A detected rapid move in a market's odds — the early-warning signal.

    A binary swing has ``answer_id``/``answer_text`` null; a MULTIPLE_CHOICE
    swing names the answer that moved. ``reason`` + ``sources`` are filled by the
    explain step (best-effort; may stay empty). ``item_id`` links to the digest
    item the swing produced, if any.
    """

    __tablename__ = "manifold_swings"
    __table_args__ = (
        UniqueConstraint(
            "market_id", "run_date", "answer_id", name="uq_manifold_swings_market_run_answer"
        ),
        Index("ix_manifold_swings_market_id", "market_id"),
        Index("ix_manifold_swings_run_date", "run_date"),
        {"schema": DB_SCHEMA},
    )

    market_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.manifold_markets.id", ondelete="CASCADE"), nullable=False
    )
    run_date: Mapped[date] = mapped_column(Date, nullable=False)
    answer_id: Mapped[str | None] = mapped_column(String(60), nullable=True)
    answer_text: Mapped[str | None] = mapped_column(String(500), nullable=True)
    # "probability" (binary/MC, prob_before/after are 0–1), "numeric" (NUMBER/DATE,
    # prob_before/after carry the expected VALUE, so delta is a value diff not points),
    # "milestone" (first crossing into a confidence band), or "entrant" (a new MC
    # answer arriving — prob_before is 0.0 by construction, not a real prior).
    kind: Mapped[str] = mapped_column(String(20), nullable=False, default="probability")
    prob_before: Mapped[float] = mapped_column(Float, nullable=False)
    prob_after: Mapped[float] = mapped_column(Float, nullable=False)
    # Signed (prob_after - prob_before); the magnitude is abs(delta). For numeric
    # swings this is a value difference (e.g. years), NOT a probability — read `kind`.
    delta: Mapped[float] = mapped_column(Float, nullable=False)
    window_days: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    # [{"title": str, "url": str}, ...] — the corroborating sources for the reason.
    sources: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    item_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.items.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    market: Mapped[ManifoldMarket] = relationship(back_populates="swings")


class McpEventSubscription(UUIDMixin, Base):
    """One MCP Events subscription (migration 0034): a client — ChatGPT, for
    a user who asked to be told — wants a signed webhook at ``callback_url``
    each time an edition is published (``ai_news/mcp_events.py`` owns the
    lifecycle; ``ai_news/webhooks.py`` the delivery).

    The MCP endpoint is unauthenticated, so the subscription's identity is
    ``subscription_key``: a hash of the event name, the canonical filter
    arguments and the callback URL (OpenAI: "derive a deterministic
    subscription ID ... from the callback URL, event name, and arguments") —
    a repeated or refreshing subscribe updates this row instead of adding one.

    ``delivered_through`` is the per-subscription watermark: the ``sent_at``
    of the newest edition it has been told about (or that was skipped). It
    starts at the subscription's creation, so only editions published after
    subscribing are delivered. Rows are deleted at expiry, on unsubscribe, on
    a 410 from the callback, and after ``MCP_EVENTS_MAX_FAILED_EDITIONS``
    editions in a row could not be delivered. No personal data: the callback
    URL and secret are the subscribing client's, and nothing about the user
    behind it reaches us.
    """

    __tablename__ = "mcp_event_subscriptions"
    __table_args__ = (
        Index("ix_mcp_event_subscriptions_key", "subscription_key", unique=True),
        Index("ix_mcp_event_subscriptions_expires_at", "expires_at"),
        Index("ix_mcp_event_subscriptions_callback_site", "callback_site"),
        {"schema": DB_SCHEMA},
    )

    subscription_key: Mapped[str] = mapped_column(String(80), nullable=False)
    event_name: Mapped[str] = mapped_column(String(64), nullable=False)
    # The subscription's filter arguments, canonical (sorted keys, blanks
    # dropped) — e.g. {} or {"topic": "export controls"}.
    arguments: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    callback_url: Mapped[str] = mapped_column(Text, nullable=False)
    # The callback host's site (``webhooks.callback_site``, ~the registrable
    # domain): capacity is capped and deliveries are laned per site.
    callback_site: Mapped[str] = mapped_column(String(255), nullable=False)
    # The client's Standard Webhooks signing secret (``whsec_...``). A refresh
    # may rotate it; the old one keeps co-signing until
    # ``secret_rotated_at`` + ``mcp_events.SECRET_ROTATION_S``.
    secret: Mapped[str] = mapped_column(Text, nullable=False)
    previous_secret: Mapped[str | None] = mapped_column(Text, nullable=True)
    secret_rotated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    refreshed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # When the callback last echoed our verification challenge.
    verified_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    delivered_through: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # Failed attempts at the pending edition, and when to try it again.
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    next_attempt_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Editions in a row given up on (reset by any successful delivery).
    failed_editions: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    last_delivered_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class AudioEpisodeStatus(enum.StrEnum):
    BUILDING = "building"  # a tick has claimed it (attempt counted, committed)
    READY = "ready"        # the current build finished; the audio is served
    FAILED = "failed"      # the last attempt failed; retried until the cap (build.owed)


class AudioEpisode(UUIDMixin, TimestampMixin, Base):
    """One edition's podcast episode (migration 0037; ``ai_news/audio``).

    At most one row per issue. Two things live on it, and they are separate
    on purpose:

    - **The build** (``status``, ``attempts``, ``last_attempt_at``, ``error``):
      the work of the audio tick. An attempt is claimed and committed BEFORE
      anything is bought, so a crash costs one attempt, never a second
      render. ``error`` is our own composed text.
    - **What is published** (``audio_file`` and everything after it): set
      together when a build finishes, and left alone while a later build (a
      rebuild after a correction) is in flight or failing, so listeners keep
      the last good audio. ``audio_file IS NOT NULL`` is "this edition has an
      episode"; ``status`` never is.

    ``corrections_seen`` is how many of the edition's corrections the
    published audio includes: a sent edition changes only through a
    correction, so a higher count on the issue is the one signal that the
    audio is stale (``builds`` counts finished builds and caps the rebuilds).
    ``corrections_claimed`` is the count the current attempts were made for:
    a correction newer than that gets a fresh set of attempts, so one
    correction's failed rebuild never blocks the next one's.
    ``script`` keeps the spoken script that was rendered, as the record of
    what a listener heard. No personal data.
    """

    __tablename__ = "audio_episodes"
    __table_args__ = (
        Index("ux_audio_episodes_issue_id", "issue_id", unique=True),
        Index("ix_audio_episodes_audio_file", "audio_file"),
        {"schema": DB_SCHEMA},
    )

    issue_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.issues.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default=AudioEpisodeStatus.BUILDING
    )
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_attempt_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    builds: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    corrections_seen: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    corrections_claimed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    audio_file: Mapped[str | None] = mapped_column(String(120), nullable=True)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chapters: Mapped[list | None] = mapped_column(JSON, nullable=True)
    notes_html: Mapped[str | None] = mapped_column(Text, nullable=True)
    script: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    published_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    issue: Mapped[Issue] = relationship(lazy="raise", viewonly=True)


class CommentAuthor(UUIDMixin, TimestampMixin, Base):
    """A subscriber who has commented (migration 0038; ``ai_news/comments.py``).

    Created with the first comment, never by opening a link, and deleted with
    the last one (unless blocked, so the block holds). One per subscriber row;
    the display name is what the page shows, and ``name_key`` (its case-,
    space-, punctuation- and look-alike-folded form) is unique, so nobody can
    take a name another reader holds. ``blocked_at`` stops the author posting.
    The subscriber link is the only personal data here, and it cascades: a
    deleted subscriber takes their name and comments with them.
    """

    __tablename__ = "comment_authors"
    __table_args__ = (
        Index("ux_comment_authors_subscriber_id", "subscriber_id", unique=True),
        Index("ux_comment_authors_name_key", "name_key", unique=True),
        {"schema": DB_SCHEMA},
    )

    subscriber_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.subscribers.id", ondelete="CASCADE"), nullable=False
    )
    display_name: Mapped[str] = mapped_column(String(40), nullable=False)
    name_key: Mapped[str] = mapped_column(String(80), nullable=False)
    blocked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class CommentNotice(UUIDMixin, Base):
    """One email to the maintainer about reader comments (migration 0043;
    ``ai_news/comment_mail.py``, docs/subscribers.md "Mail to the
    maintainer").

    Claimed (``outcome`` "sending", committed, with its comments'
    ``notice_id``) BEFORE the Mailgun call, so a crash or a lost answer
    leaves a record and never a second email. ``kind``: "comment" (one
    comment, on the site or held for him), "batch" (several, past the hourly
    cap), "hidden" (the morning count when no other email went) or
    "backfill" (the comments from before 0043, never mailed). ``quoted``
    counts the comments the email quotes, ``counted`` the ones it only
    counts (spam, hidden on the panel). ``outcome``: "sending" (a claim
    whose answer never came: final, never re-sent), "sent", "logged" (no
    email goes from this environment), "unsure" (it may have gone: never
    re-sent) or "failed" (Mailgun certainly never took it; its comments were
    put back for the next pass). Every row but a backfill counts against the
    hourly cap, whatever its outcome."""

    __tablename__ = "comment_notices"
    __table_args__ = (
        Index("ix_comment_notices_created_at", "created_at"),
        {"schema": DB_SCHEMA},
    )

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    quoted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    counted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    outcome: Mapped[str] = mapped_column(String(16), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Comment(UUIDMixin, Base):
    """One reader comment on one edition (migration 0038).

    Plain text, shown on the edition's page oldest first. ``item_id`` is the
    optional story it is about (SET NULL: the comment outlives a detached
    story). ``hidden_at`` is the maintainer's reversible hide; an author's
    own delete, and the maintainer's delete, remove the row. ``created_at`` is
    set in Python, not by the server default, so the rate limits compare like
    with like on SQLite too.
    """

    __tablename__ = "comments"
    __table_args__ = (
        Index("ix_comments_issue_created", "issue_id", "created_at"),
        Index("ix_comments_author_created", "author_id", "created_at"),
        Index("ix_comments_created_at", "created_at"),
        # A subscriber's comment has an author row; a guest's has only the
        # name they typed (migration 0040). Exactly one of the two.
        CheckConstraint("(author_id IS NULL) <> (guest_name IS NULL)",
                        name="ck_comments_author_or_guest"),
        {"schema": DB_SCHEMA},
    )

    issue_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.issues.id", ondelete="CASCADE"), nullable=False
    )
    # NULL for a guest's comment (a non-subscriber's), which has no author
    # row, so no edit, delete or block; ``guest_name`` is then the name they
    # typed, checked like any name and never a subscriber's (migration 0040).
    author_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.comment_authors.id", ondelete="CASCADE"), nullable=True
    )
    guest_name: Mapped[str | None] = mapped_column(String(80), nullable=True)
    item_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.items.id", ondelete="SET NULL"), nullable=True
    )
    body: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    hidden_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # The spam check's answer (migration 0039; comments.check_spam): NULL until
    # it has run, then "clean", "spam" (and hidden), "unclear" (an answer that
    # wasn't a plain yes or no: left standing), "failed" (no answer: left
    # standing), "unchecked" (the check is off) or "skipped" (the maintainer).
    # A guest's comment is held (hidden_at) from the post and shows only on
    # "clean": every other verdict leaves it held.
    spam_verdict: Mapped[str | None] = mapped_column(String(16), nullable=True)
    spam_checked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # The email to the maintainer that accounted for this comment (migration
    # 0043; ai_news/comment_mail.py): NULL until one claims it, which it does
    # before sending; a send Mailgun refused puts it back to NULL.
    notice_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.comment_notices.id", ondelete="SET NULL",
                   name="fk_comments_notice_id"), nullable=True
    )
    author: Mapped[CommentAuthor | None] = relationship(lazy="selectin", viewonly=True)

    @property
    def display_name(self) -> str:
        """The name the page shows: the author's, or the guest's own."""
        if self.author is not None:
            return self.author.display_name
        return self.guest_name or "A reader"


class FundingOpportunity(UUIDMixin, TimestampMixin, Base):
    """One funding or fellowship opportunity ROUND (migration 0042;
    ``ai_news/funding.py``, docs/funding.md).

    Created and changed only by a read of the organiser's own page that
    passed ``funding.validate_read`` (``funding.record_read``). ``url`` is
    where our fetch ended, never a model-supplied address; ``deadline`` is set
    only with ``deadline_quote``, the sentence of the page in which our code
    found that day, month and year written out, or the end of that month or
    year (``funding.deadline_sentence``),
    or, on a rolling row with no date, the sentence found for its rolling
    quote. A row's state (open / closed / dismissed) is derived by
    ``funding.state``: nothing writes "closed" because a date passed.

    ``announced_issue_id`` / ``reminded_issue_id`` are written only at a SENT
    stamp, and only when NULL (``funding.mark_listed``). ``deadline_history``
    holds the earlier ``{deadline, quote, seen_at}`` when a read moved the
    date. Several rows may share a ``url_key``: one open round at most, and
    the closed rounds before it.
    """

    __tablename__ = "funding_opportunities"
    __table_args__ = (
        Index("ix_funding_opportunities_url_key", "url_key"),
        Index("ix_funding_opportunities_announced", "announced_issue_id"),
        {"schema": DB_SCHEMA},
    )

    url: Mapped[str] = mapped_column(String(2048), nullable=False)
    url_key: Mapped[str] = mapped_column(String(2048), nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    funder: Mapped[str] = mapped_column(Text, nullable=False)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    deadline: Mapped[date | None] = mapped_column(Date, nullable=True)
    deadline_quote: Mapped[str | None] = mapped_column(Text, nullable=True)
    rolling: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # When a read of its own page last confirmed it open.
    last_read_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # When we last tried to read its own page, whatever came of it (the fetch
    # failed, the model call failed, a read): the routine recheck counts from
    # here, so a page whose reads keep failing is not tried every run.
    last_attempt_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Consecutive failed reads of its own page since the last confirmation (a
    # failed model call is ours, not the page's, and is not counted).
    read_failures: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    announced_issue_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.issues.id", ondelete="SET NULL"), nullable=True
    )
    reminded_issue_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.issues.id", ondelete="SET NULL"), nullable=True
    )
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # page_closed | page_gone | stale (funding.CLOSED_REASONS)
    closed_reason: Mapped[str | None] = mapped_column(String(16), nullable=True)
    dismissed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    deadline_history: Mapped[list | None] = mapped_column(JSON, nullable=True)
    # What one award is worth, how long it runs and where, as our code read
    # them from the page (migration 0044; ``funding.find_facts``): "$20k–$200k",
    # "Up to 3 months", "London, remote". NULL: the page gave none we could read.
    size: Mapped[str | None] = mapped_column(Text, nullable=True)
    length: Mapped[str | None] = mapped_column(Text, nullable=True)
    place: Mapped[str | None] = mapped_column(Text, nullable=True)
    # {fact: [the page's sentences it was read from]}; {} when a read looked
    # and found none. NULL only until a read has looked (``funding.facts_due``).
    fact_quotes: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class FundingLead(UUIDMixin, Base):
    """A URL that might describe an opportunity, and what reading it found
    (migration 0042; ``ai_news/funding.py``). The seen-set: a URL whose
    ``url_key`` is here is not read again, except as ``funding.lead_is_due``
    says (an unreadable one up to 3 attempts, then one fresh try each time it
    turns up again ``FUNDING_RECHECK_DAYS`` on; a closed or unclear one after
    ``FUNDING_LEAD_RETRY_DAYS``; a ``pending`` one, found but not yet read)."""

    __tablename__ = "funding_leads"
    __table_args__ = (
        Index("ux_funding_leads_url_key", "url_key", unique=True),
        {"schema": DB_SCHEMA},
    )

    url_key: Mapped[str] = mapped_column(String(2048), nullable=False)
    url: Mapped[str] = mapped_column(String(2048), nullable=False)
    # ingest | scout | reviewer (funding.LEAD_SOURCES)
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    # funding.LEAD_OUTCOMES
    outcome: Mapped[str] = mapped_column(String(20), nullable=False)
    opportunity_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(f"{DB_SCHEMA}.funding_opportunities.id", ondelete="SET NULL"),
        nullable=True,
    )
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    read_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


# Convenience: the canonical empty categories shape.
EMPTY_CATEGORIES: dict = {
    "capability_area": None,
    "risk_type": None,
    "governance_area": None,
    "lab": None,
    "topic": None,
    "tags": [],
}
