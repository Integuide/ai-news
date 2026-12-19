"""Daily run orchestration — wires the stages together.

This is what the cron job calls. Each stage commits before the next begins, so
a failure late in the run keeps the earlier work (ingested/scored items) in the
DB. Sending is optional (the preview-vs-send split lives at the cron level).
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config, run_state
from ai_news.anomalies import drain_anomalies, merge_notes, note_anomaly
from ai_news.db import get_engine, session_scope
from ai_news.digest import DuplicateEditionError, live_edition
from ai_news.llm import get_provider
from ai_news.llm.provider import LLMProvider
from ai_news.llm.usage import flush_llm_usage
from ai_news.models import Issue
from ai_news.pipeline.assemble import assemble_issue
from ai_news.pipeline.ingest import ingest
from ai_news.pipeline.score import score_new_items
from ai_news.sources.seed import ensure_sources_seeded
from integuide.privacy import mask_email

logger = logging.getLogger(__name__)


# --- The pipeline lock -------------------------------------------------------
#
# Nothing used to serialise pipeline runs across processes (2026-11-07 audit,
# ITEM-3 / ISSUE-8): a manual or ops-panel run beside the 06:30 preview ran a
# second ingest (aborting on uq_items_url), a second raw-feed send, a second
# assembly placing the same stories — and that assembly's husk reclaim
# deleted the preview's own ASSEMBLED issue mid check-ins. One Postgres
# advisory lock now covers every ``run_daily`` (held on its own connection
# for the whole run, so the stage commits don't drop it, and released by the
# server if the process dies) and every revise pass, whose item placement and
# test-run reclaim are the other writers of the same rows (``try_lock_pipeline``,
# transaction-scoped). Not the finalize flock: the 10:00 primary must never
# queue behind an overrunning preview.
_PIPELINE_LOCK = {"ns": 0x41494E50, "key": 1}  # "AINP"; the send lock is "AINF"
_PIPELINE_LOCK_POLL_S = 30


class PipelineBusyError(RuntimeError):
    """Another pipeline run, or a review revise, holds the pipeline lock."""


@asynccontextmanager
async def pipeline_lock(*, wait_s: float = 0):
    """Hold the pipeline lock for the body; wait up to ``wait_s`` for it.

    ``wait_s=0`` (manual and panel runs) fails fast with PipelineBusyError; the
    scheduled preview waits, so a test run started just before 06:30 delays
    the morning instead of cancelling it. SQLite (the suite) has no advisory
    locks: a no-op there.
    """
    engine = get_engine()
    if engine.dialect.name != "postgresql":
        yield
        return
    acquire = text("SELECT pg_try_advisory_lock(:ns, :key)")
    async with engine.connect() as conn:
        deadline = time.monotonic() + wait_s
        waiting = False
        while True:
            got = (await conn.execute(acquire, _PIPELINE_LOCK)).scalar_one()
            # A session-level lock outlives its transaction: end it, so this
            # connection never sits "idle in transaction" for the whole run.
            await conn.commit()
            if got:
                break
            if time.monotonic() >= deadline:
                raise PipelineBusyError(
                    "another pipeline run (a scheduled, manual or ops-panel run) "
                    "or a review revise is in progress — try again when it ends"
                )
            if not waiting:
                waiting = True
                logger.warning(
                    "Another pipeline run holds the pipeline lock; waiting up to %d min",
                    wait_s // 60,
                )
                run_state.stage("waiting for another pipeline run")
            await asyncio.sleep(_PIPELINE_LOCK_POLL_S)
        if waiting:
            logger.info("Pipeline lock acquired; starting the run")
        try:
            yield
        finally:
            try:
                await conn.execute(text("SELECT pg_advisory_unlock(:ns, :key)"), _PIPELINE_LOCK)
                await conn.commit()
            except Exception:
                # Closing the connection releases the lock server-side; never
                # hand a pooled connection back still holding it.
                logger.exception("Pipeline lock release failed; dropping its connection")
                await conn.invalidate()


async def try_lock_pipeline(session: AsyncSession) -> bool:
    """Take the pipeline lock for the rest of ``session``'s transaction, or say
    a pipeline run holds it. Never blocks. SQLite: always True."""
    conn = await session.connection()
    if conn.dialect.name != "postgresql":
        return True
    got = (
        await session.execute(text("SELECT pg_try_advisory_xact_lock(:ns, :key)"), _PIPELINE_LOCK)
    ).scalar_one()
    return bool(got)


def discard_stale_anomalies(why: str) -> None:
    """Log and drop the anomaly notes this process holds, so they can't land
    on the next edition drained here.

    The ledger is process-global. In the web process it is shared by panel
    runs, panel sends and webhooks (an approval reader's failover), which
    never drain it, so their notes rode the next panel run's edition or died
    at a restart (2026-11-07 audit, OPS-4).
    """
    stale = drain_anomalies()
    if stale:
        logger.warning(
            "discarding %d operational anomaly note(s) %s: %s", len(stale), why,
            "; ".join(f"{n.get('stage')}: {n.get('message')}" for n in stale),
        )


@dataclass
class RunSummary:
    issue_id: str | None
    run_date: str
    ingested: int
    scored_kept: int
    issue_item_count: int
    subject: str | None
    sent_to: int
    status: str | None = None
    manifold: dict | None = None  # ManifoldRunSummary.as_dict(), if the step ran
    raw_feed: dict | None = None  # {"items", "sent_to"}, if the raw-feed step ran
    tips: dict | None = None  # {"submissions", "items"}, if the tips step ran
    roundups: dict | None = None  # {"roundups", "items", "corroborated"}, if the step ran

    def as_dict(self) -> dict:
        return self.__dict__.copy()


async def run_daily(
    session: AsyncSession | None = None,
    *,
    provider: LLMProvider | None = None,
    send: bool = False,
    dry_run: bool = False,
    preview: bool = False,
    run_date: date | None = None,
    recipient_override: str | None = None,
    mark_sent: bool = True,
    subject_prefix: str = "",
    lock_wait_s: float = 0,
) -> RunSummary:
    """Run ingest → score → assemble, then send / preview / nothing.

    - ``preview=True`` emails the issue to the maintainer and marks it
      IN_REVIEW (step 1 of the human-review loop); finalize sends it later.
    - ``send`` / ``dry_run`` send straight to subscribers (no review).
    Pass a ``session`` to run inside an existing transaction (tests); otherwise
    a fresh session is opened and committed between stages. ``recipient_override``
    / ``mark_sent`` / ``subject_prefix`` are forwarded to :func:`send_issue` for
    the ops-panel "send a test to me" flow. The whole run holds the pipeline
    lock (``pipeline_lock``), waiting up to ``lock_wait_s`` for it.
    """
    kwargs = dict(
        provider=provider, send=send, dry_run=dry_run, preview=preview,
        run_date=run_date, recipient_override=recipient_override,
        mark_sent=mark_sent, subject_prefix=subject_prefix,
    )
    async with pipeline_lock(wait_s=lock_wait_s):
        if session is not None:
            return await _run_with_session(session, **kwargs)
        async with session_scope() as own_session:
            return await _run_with_session(own_session, commit_between=True, **kwargs)


async def _run_with_session(
    session: AsyncSession,
    *,
    provider: LLMProvider | None,
    send: bool,
    dry_run: bool,
    preview: bool,
    run_date: date | None,
    recipient_override: str | None = None,
    mark_sent: bool = True,
    subject_prefix: str = "",
    commit_between: bool = False,
) -> RunSummary:
    provider = provider or get_provider()
    provider.reset_run_state()  # e.g. a Luna breaker trip from an earlier panel run (LLM-9)
    # This run's notes only: whatever the process recorded since its last
    # drain belongs to no edition this run makes.
    discard_stale_anomalies("recorded before this run")
    failed = False
    try:
        return await _run_stages(
            session, provider=provider, send=send, dry_run=dry_run,
            preview=preview, run_date=run_date,
            recipient_override=recipient_override, mark_sent=mark_sent,
            subject_prefix=subject_prefix, commit_between=commit_between,
        )
    except BaseException:
        failed = True
        raise
    finally:
        # LLM cost ledger: drain everything the provider recorded this run
        # (scoring, scouts, assembly, check-ins, …) into llm_usage for the
        # /admin Costs dashboard. In a ``finally`` on purpose: the run's own
        # designed raises (a 0/N DigestDeliveryError, a failed stage) are
        # exactly the mornings worth auditing, and the spend already happened.
        # On the failure path we roll back first — the failed stage's partial
        # writes must keep their normal fate (session_scope would discard
        # them), and the ledger lives in provider memory, so it survives the
        # rollback and lands in a clean transaction. Best-effort end to end:
        # a ledger failure must never mask or abort the run.
        try:
            if failed and commit_between:
                await session.rollback()
            if await flush_llm_usage(session, provider) and commit_between:
                await session.commit()
        except BaseException:
            # BaseException on purpose: if the run task is being CANCELLED,
            # the awaits above re-raise CancelledError — on the failure path,
            # swallowing it here lets the ORIGINAL cancellation keep
            # propagating from the try block instead of being replaced. (On
            # the success path a cancel delivered during the flush is
            # swallowed and the summary returns normally — the run's work is
            # already done, so we accept dropping the cancellation rather
            # than losing the ledger. Today nothing cancels a run task
            # mid-flight anyway.)
            logger.exception("LLM usage flush at end of run failed")
        # Anomaly-ledger belt: a run that raised before its drain points would
        # leave notes in the process-global ledger — attached to the NEXT
        # run's issue (real in the ops-panel process, which calls run_daily
        # in-process). No issue to attach to from here, so log and discard;
        # the crash itself already alerts via heartbeat/OnFailure.
        discard_stale_anomalies("from an aborted run")


async def _run_stages(
    session: AsyncSession,
    *,
    provider: LLMProvider,
    send: bool,
    dry_run: bool,
    preview: bool,
    run_date: date | None,
    recipient_override: str | None = None,
    mark_sent: bool = True,
    subject_prefix: str = "",
    commit_between: bool = False,
) -> RunSummary:
    async def _maybe_commit():
        if commit_between:
            # The cost ledger rides every stage commit (2026-11-07 audit,
            # OPS-6): it lives in provider memory until flushed, so a run
            # killed mid-way (OOM, a unit timeout, a deploy restart) used to
            # lose the whole morning's recorded spend, not just the last
            # stage's. Swapped out synchronously, so no row lands twice.
            await flush_llm_usage(session, provider)
            await session.commit()

    # The edition date is the editorial-timezone calendar day (see
    # assemble_issue); computed once so the check below and the assembly agree.
    run_date = run_date or config.editorial_today()
    # A "real" scheduled editorial run — not a dry-run, not the ops-panel
    # "send a test to me". Gates the raw-feed broadcast below AND assembly's
    # already-covered retirement (a throwaway run's issue is reclaimed
    # tomorrow, so its dedup judgement must not permanently alter the pool).
    scheduled_run = (send or preview) and not dry_run and not recipient_override

    # One live edition per day (ux_issues_live_run_date). A scheduled run for
    # a day that already has one can produce nothing usable, so it stops
    # BEFORE any stage (2026-11-07 audit): a re-fired or duplicate --preview
    # used to run a full Opus assembly, retire candidates for good and leave a
    # husk holding the day's leftovers out of the live review (ISSUE-3); a
    # --send went on to broadcast a second digest (ISSUE-7). The preview stops
    # quietly — a Persistent=true re-fire is routine — and --send loudly.
    if scheduled_run:
        live = await live_edition(session, run_date)
        if live is not None:
            if send:
                raise DuplicateEditionError(
                    f"An edition for {run_date} is already {live.status} (issue "
                    f"{live.id}) — --send refuses a second digest for the day"
                )
            logger.warning(
                "An edition for %s is already %s (issue %s) — skipping this "
                "preview run: no assembly, no second review", run_date,
                live.status, live.id,
            )
            return RunSummary(
                issue_id=None, run_date=run_date.isoformat(), ingested=0,
                scored_kept=0, issue_item_count=0, subject=None, sent_to=0,
                status=f"skipped: an edition for {run_date} is already {live.status}",
            )

    # Stage markers for the ops panel. A no-op unless this process published a
    # run record (scripts/run_daily.py does; an in-process panel run doesn't —
    # RunManager already tracks that one), so it can never overwrite another
    # run's record. Never raises. See ai_news/run_state.py.
    run_state.stage("seeding sources")
    await ensure_sources_seeded(session)
    await _maybe_commit()

    # Manifold market-swing monitor: poll odds, detect swings, and emit pre-scored
    # swing items *before* ingest so they join the day's candidate pool. Guarded —
    # the prediction-market feature must never be able to abort the news run.
    manifold_summary = None
    if config.manifold_enabled():
        run_state.stage("prediction markets")
        from ai_news.manifold import track_manifold

        # Run the monitor inside a SAVEPOINT: a failure rolls back only its own
        # writes (and recovers the session from a poisoned flush), never earlier
        # work in this transaction — which matters when a caller passes its own
        # session. The market monitor must never be able to abort the news run.
        try:
            async with session.begin_nested():
                manifold_summary = (await track_manifold(session, provider=provider)).as_dict()
            await _maybe_commit()
        except Exception:
            logger.exception("Manifold tracking step failed; continuing the run")
            note_anomaly("pipeline", "the Manifold market-swing step failed — no market items today")

    # LW/AF karma refresh + reconsideration: re-read forum karma for items
    # still inside the candidate window (reception arrives over days, not at
    # ingest time) and send scorer-dropped posts whose karma has since blown
    # up back to NEW — the scoring stage below re-judges them with the fresh
    # signals. Before ingest on purpose: today's new items get their first
    # enrichment just after ingest, so the two sets never overlap. SAVEPOINT-
    # guarded like Manifold: a refresh failure must never abort the news run.
    if config.ENGAGEMENT_ENRICH_ENABLED:
        run_state.stage("karma refresh")
        try:
            async with session.begin_nested():
                from ai_news.enrich import refresh_recent_karma

                await refresh_recent_karma(session)
            await _maybe_commit()
        except Exception:
            logger.exception("Karma refresh step failed; continuing the run")
            note_anomaly("pipeline", "the LW/AF karma refresh failed — forum signals may be stale today")

    run_state.stage("ingest")
    new_items = await ingest(session)
    await _maybe_commit()

    # Engagement enrichment: best-effort platform signals (LW/AF karma, arXiv
    # citations) for the items ingest just created — before scoring, so the
    # scorer sees them. enrich_items never raises and only mutates
    # Item.engagement; host-matched, so a run with no LW/arXiv items costs no
    # network.
    if new_items and config.ENGAGEMENT_ENRICH_ENABLED:
        from ai_news.enrich import enrich_items

        await enrich_items(new_items)
        await _maybe_commit()

    # Roundup explosion: unpack freshly-ingested newsletter roundup issues
    # (Transformer Weekly, Import AI, Good Ancestors) into their individual
    # stories as ordinary NEW candidates — before scoring, so today's scorer
    # judges them alongside everything ingest found. The roundup issue itself
    # stays a candidate too. SAVEPOINT-guarded like Manifold/tips: this
    # enrichment must never be able to abort the news run.
    roundup_summary = None
    try:
        async with session.begin_nested():
            run_state.stage("roundup explosion")
            from ai_news.pipeline.roundups import explode_roundups

            roundup_summary = await explode_roundups(session, provider)
        await _maybe_commit()
    except Exception:
        logger.exception("Roundup-explosion step failed; continuing the run")
        note_anomaly("pipeline", "the roundup-explosion step failed — newsletter roundups were not unpacked")

    # Maintainer tips: turn pending forwarded links into pre-scored
    # maintainer_pick candidates. Between ingest and scoring on purpose — a
    # tipped URL that ingest just fetched gets boosted (flag + score floor)
    # before the scorer sees it, and a tip-created item is born SCORED so the
    # scorer never judges it. SAVEPOINT-guarded like Manifold: the tips
    # channel must never be able to abort the news run.
    tips_summary = None
    try:
        async with session.begin_nested():
            run_state.stage("maintainer tips")
            from ai_news.pipeline.tips import process_tips

            tips_summary = await process_tips(session, provider)
        await _maybe_commit()
    except Exception:
        logger.exception("Tips step failed; continuing the run")
        note_anomaly("pipeline", "the tips step failed — forwarded tips were not processed today")

    # An X post's pictures, before the scorer judges the post: a model looks
    # at each attached image once and the scorer and editors read what it
    # saw (pipeline/media.py). Best effort and time-boxed; a failure here
    # costs the pictures, never the run.
    try:
        async with session.begin_nested():
            run_state.stage("reading post images")
            from ai_news.pipeline.media import media_candidates, read_post_media

            await read_post_media(provider, await media_candidates(session))
        await _maybe_commit()
    except Exception:
        logger.exception("Image reading failed; continuing the run")
        note_anomaly("media", "the image-reading step failed — X posts' pictures went "
                              "unseen today, and the editor was told so")

    run_state.stage("scoring")
    kept = await score_new_items(session, provider)
    await _maybe_commit()

    # Raw feed: broadcast every scored AI-related item to the separate "raw"
    # list, right off the scoring pass (no assembly/review — there's nothing to
    # curate). Real scheduled runs only: never a dry-run, and never the
    # ops-panel "send a test to me" (recipient_override) — a maintainer test
    # must not broadcast to raw-list subscribers. Guarded like the Manifold
    # step: a raw-feed failure must never abort the digest run, and the
    # SAVEPOINT rolls back its own writes (the idempotence stamps) so a failed
    # send retries cleanly next run.
    raw_summary = None
    if scheduled_run:
        # Reconfirmation sweep (ai_news/reconfirm.py): unsubscribe anyone asked
        # to reconfirm who let the deadline the email named pass without
        # clicking. First in the block, so neither the raw feed below nor this
        # morning's digest goes to them. SAVEPOINTed and guarded like the raw
        # feed: a failure rolls back its own writes, retries tomorrow, and
        # never touches the run.
        from ai_news.reconfirm import expire_reconfirmations

        try:
            async with session.begin_nested():
                lapsed = await expire_reconfirmations(session)
            await _maybe_commit()
            if lapsed:
                logger.info("Reconfirmation sweep: %d unsubscribed", lapsed)
        except Exception:
            logger.exception("Reconfirmation sweep failed; continuing the run")

        run_state.stage("raw feed")
        from ai_news.raw_feed import send_raw_feed

        from ai_news.restore_hold import RestoreHoldError

        try:
            async with session.begin_nested():
                raw_summary = await send_raw_feed(session)
            await _maybe_commit()
        except RestoreHoldError:
            raise  # after a restore the run stops here and exits non-zero
        except Exception:
            logger.exception("Raw-feed send failed; continuing the run")
            note_anomaly("pipeline", "the raw-feed broadcast failed — it retries next run")

        # Signup-anomaly tripwire (ai_news/signup_risk.py): a
        # list-bombing wave can run for days unnoticed, so this alerts the
        # maintainer on day one when 24h signups outrun the trailing average.
        # Read-only + a best-effort email; never allowed to touch the run.
        from ai_news.signup_risk import check_signup_anomaly

        try:
            note = await check_signup_anomaly(session)
            if note:
                logger.warning("Signup anomaly: %s", note)
        except Exception:
            logger.exception("Signup-anomaly check failed; continuing the run")

    # Funding and Fellowships (docs/funding.md): read today's leads and the
    # due rechecks, so the edition assembled next can list what they found.
    # SAVEPOINT-guarded like every optional step: a failure rolls back its own
    # writes, the edition lists what earlier runs read, and the reviewer sees
    # the note.
    if config.FUNDING_ENABLED:
        run_state.stage("funding")
        try:
            async with session.begin_nested():
                from ai_news.pipeline.funding import run_funding_step

                await run_funding_step(
                    session, provider, run_date=run_date, scheduled_run=scheduled_run)
            await _maybe_commit()
        except Exception:
            logger.exception("Funding step failed; continuing the run")
            note_anomaly(
                "funding",
                "the funding step failed — no opportunity pages were read today",
            )

    run_state.stage("assembly")
    issue: Issue = await assemble_issue(
        session, provider, run_date=run_date, retire_covered=scheduled_run
    )
    await _maybe_commit()

    # The edition's funding lines: a pure read of the table, snapshotted onto
    # the issue so every surface shows what this edition said (NULL = none).
    if config.FUNDING_ENABLED:
        try:
            async with session.begin_nested():
                from ai_news.pipeline.funding import snapshot_for_issue

                await snapshot_for_issue(session, issue)
            await _maybe_commit()
        except Exception:
            logger.exception("Funding snapshot failed; the edition lists no funding lines")
            note_anomaly(
                "funding",
                "the funding lines could not be added to today's edition",
            )

    # Check-ins: the retrospective "30 Days On" / "Six Months On" sections,
    # written after assembly (the writer sees today's chosen stories) and
    # before preview/send (the reviewer must see them). SAVEPOINT-guarded like
    # Manifold and the raw feed — a check-in failure (or a poisoned flush from
    # one) must never abort or hold the digest; the sections are simply absent.
    if config.CHECKIN_ENABLED and issue.item_count:
        run_state.stage("check-ins")
        from ai_news.pipeline.checkin import generate_checkins

        try:
            async with session.begin_nested():
                await generate_checkins(session, issue, provider)
            await _maybe_commit()
        except Exception:
            logger.exception("Check-in step failed; continuing without check-ins")
            note_anomaly("pipeline", "the check-in step failed — today's edition has no retrospective sections")

    # Claude's Vibes: the closing column, written last so its writer reads the
    # finished edition — check-ins included — exactly as a reader will, and
    # before preview/send so the reviewer sees it. SAVEPOINT-guarded like the
    # check-ins: a failure only omits the column.
    if config.VIBES_ENABLED and issue.item_count:
        run_state.stage("vibes")
        from ai_news.pipeline.vibes import generate_vibes

        try:
            async with session.begin_nested():
                await generate_vibes(session, issue, provider)
            await _maybe_commit()
        except Exception:
            logger.exception("Claude's Vibes step failed; continuing without the column")
            note_anomaly("pipeline", "the Claude's Vibes step failed — today's edition has no column")

    # Operational anomalies: drain everything the run's failure paths recorded
    # (X API errors, fetch failures, batch fallbacks, …) onto the issue, so the
    # preview email's OPERATIONAL NOTES block and the revise pass see them.
    # Always drained — even on a dry-run/test run whose issue is a reclaimed
    # husk — so one run's noise never leaks into the next run's ledger.
    # Anything noted after this point (send-path failures) rides along at the
    # next drain, timestamped.
    ops_notes = drain_anomalies()
    if ops_notes:
        issue.ops_notes = merge_notes(issue.ops_notes, ops_notes)
        await _maybe_commit()

    sent_to = 0
    if preview and dry_run:
        # A dry-run preview is a manual check: it must not email the reviewer,
        # stamp review_sent_at, or flip the issue IN_REVIEW — just report what
        # the scheduled run would have previewed.
        logger.info(
            "[dry-run] would send review preview for issue %s (%s, %d item(s))",
            issue.id, issue.run_date, issue.item_count,
        )
    elif preview:
        # Step 1 of the review loop: preview to the maintainer instead of
        # sending. The day was checked for a live edition before the run;
        # send_preview checks again at its write (the unique index backs it),
        # raising DuplicateEditionError — before emailing — if one appeared.
        if issue.item_count > 0:
            run_state.stage("review preview email")
            from ai_news.pipeline.review import send_preview

            # send_preview anchors the review window at email-send time (now),
            # so however long ingest/scoring/assembly just took, the reviewer
            # still gets the full window; the 5-min finalize catch-up ticks
            # cover a deadline that lands past the 10:00 primary firing (and
            # send within minutes of a recorded reply's grace elapsing).
            await send_preview(session, issue)
            await _maybe_commit()
        else:
            # An empty issue isn't worth reviewing — leave it ASSEMBLED — but a
            # 0-item morning almost always means ingest/scoring broke, not a
            # quiet news day, and finalize will then vacuously "succeed". Tell
            # the reviewer instead of going silent: it's the only human-visible
            # signal on the no-digest path.
            logger.warning(
                "No items for %s — skipping preview, nothing to send; alerting reviewer",
                issue.run_date,
            )
            await _alert_empty_preview(issue, ingested=len(new_items), scored=len(kept))
    elif send or dry_run:
        from ai_news.digest import send_issue

        sent_to = await send_issue(
            session, issue, dry_run=dry_run,
            recipient_override=recipient_override, mark_sent=mark_sent,
            subject_prefix=subject_prefix,
        )
        await _maybe_commit()

        # Author thank-you notes: only after a real broadcast (never a
        # dry-run or the ops-panel "send a test to me") — the notes claim the
        # edition is in subscribers' inboxes. The production path (preview →
        # finalize) runs the same step inside finalize_issue; this covers a
        # direct --send. SAVEPOINT-guarded like every optional step.
        if sent_to > 0 and scheduled_run and mark_sent and config.author_notes_enabled():
            try:
                async with session.begin_nested():
                    from ai_news.pipeline.author_notes import propose_author_notes

                    await propose_author_notes(session, issue, provider)
                await _maybe_commit()
            except Exception:
                logger.exception("Author-notes step failed; continuing the run")
                note_anomaly(
                    "pipeline",
                    "the author-notes step failed — no thank-you drafts today",
                )

    if preview and scheduled_run:
        # A stopped audio timer can't say so itself, so the daily run looks, in
        # its own session. Best-effort like every optional step: never the
        # preview's problem.
        try:
            from ai_news.audio import alerts

            await alerts.timer_looks_dead()
        except Exception:
            logger.exception("The audio timer check failed; continuing the run")

    # Second sweep: anomalies noted during the preview/send step itself (a
    # failed preview email, a partial broadcast, a mid-send X note). Scheduled
    # runs are one process per invocation, so "wait for the next drain" would
    # discard them with the process.
    late_notes = drain_anomalies()
    if late_notes:
        issue.ops_notes = merge_notes(issue.ops_notes, late_notes)
        await _maybe_commit()

    return RunSummary(
        issue_id=str(issue.id),
        run_date=issue.run_date.isoformat(),
        ingested=len(new_items),
        scored_kept=len(kept),
        issue_item_count=issue.item_count,
        subject=issue.subject,
        sent_to=sent_to,
        status=str(issue.status),
        manifold=manifold_summary,
        raw_feed=raw_summary,
        tips=tips_summary,
        roundups=roundup_summary,
    )


async def _alert_empty_preview(issue: Issue, *, ingested: int, scored: int) -> None:
    """Email the reviewer that the scheduled preview assembled nothing.

    Best-effort (a failed alert is logged, never raised): the run itself
    succeeded, so this must not flip the heartbeat — it's a human heads-up
    that today's digest won't go out and the pipeline likely needs a look.
    """
    from integuide.email import MailgunClient

    if not config.REVIEW_EMAIL:
        logger.warning(
            "0-item preview for %s and no REVIEW_EMAIL configured — nobody alerted",
            issue.run_date,
        )
        return
    subject = f"[AI News review] No digest today — {issue.run_date} assembled 0 items"
    body = (
        f"The scheduled preview run for {issue.run_date} assembled 0 items, so no "
        "preview was sent and finalize will have nothing to send — subscribers get "
        "no digest today.\n\n"
        f"This morning's run: {ingested} item(s) ingested, {scored} passed scoring.\n\n"
        "A zero-item day usually means an ingest or scoring problem (dead feeds, "
        "API outage), not a quiet news day. Check the admin panel (/admin) or "
        "`ainews-logs daily`, then re-run if it was transient:\n"
        "    python scripts/run_daily.py --preview"
    )
    from ai_news.monitoring import send_checked

    if await send_checked(
        MailgunClient(), to=config.REVIEW_EMAIL, subject=subject, text=body,
        what=f"0-item-preview alert for {issue.run_date}",
        reply_to=config.REVIEW_EMAIL,
    ):
        logger.info("Alerted reviewer (%s): 0-item preview for %s",
                    mask_email(config.REVIEW_EMAIL), issue.run_date)
