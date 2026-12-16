"""Check-in stage — the retrospective "30 Days On" / "Six Months On" sections.

Runs right after assembly (so the preview email carries the sections and the
writer can see today's chosen stories) and BEFORE preview/send. For each
configured lookback (``config.CHECKIN_LOOKBACKS``) that resolves to a past sent
edition within tolerance, a dedicated provider call — web_search plus the
client-side archive tools — writes a short "what has happened since" note,
stored on ``Issue.checkins`` with a link back to that edition's public archive
page.

Best-effort at every level: the provider call never raises (an empty result
just omits that section), and the ``run_daily`` call-site wraps this whole
stage in a SAVEPOINT — a check-in failure can never hold the digest.
"""

from __future__ import annotations

import logging
import time
from datetime import timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config
from ai_news.archive_tools import (
    archive_toolkit,
    nearest_sent_issue,
    render_edition_block,
    render_ingested_followups_block,
    render_recent_checkins_block,
)
from ai_news.llm.provider import CheckinInput, LLMProvider
from ai_news.models import Issue

logger = logging.getLogger(__name__)


async def generate_checkins(
    session: AsyncSession, issue: Issue, provider: LLMProvider
) -> int:
    """Write the issue's check-in sections onto ``issue.checkins``.

    Returns how many sections were written. Skips cleanly (0) when the feature
    is off, the issue is empty, or no lookback resolves to a sent edition — the
    archive is simply too young for that section yet (Six Months On stays
    silent until ~6 months of history exist).
    """
    if not config.CHECKIN_ENABLED or not config.CHECKIN_LOOKBACKS:
        return 0
    if not issue.item_count:
        return 0  # an empty edition doesn't send; nothing to check in under

    # Today's edition, rendered once for every lookback's prompt (the writer
    # must not duplicate today's links, and may reference today's coverage).
    # Today's quote cards stay IN this block — they are links the writer could
    # duplicate in a follow-up note, which is exactly what the block exists to
    # prevent — unlike the target block below, which opts out.
    from ai_news.digest import _ordered_items

    today_items = await _ordered_items(session, issue)
    today_block = render_edition_block(issue, items=today_items, include_checkins=False)

    toolkit = archive_toolkit(session)
    # What the last week's check-in sections already retraced — rendered once
    # for every lookback's prompt, so the writer's topic-cooldown rule is
    # checkable from the prompt instead of costing a get_edition call per day.
    recent_checkins_block = await render_recent_checkins_block(
        session, before=issue.run_date, days=config.CHECKIN_RECENT_DAYS,
        exclude_issue_ids={issue.id},
    )
    checkins: list[dict] = []
    for days, label in config.CHECKIN_LOOKBACKS:
        target_date = issue.run_date - timedelta(days=days)
        target = await nearest_sent_issue(
            session,
            target_date,
            tolerance_days=config.CHECKIN_TOLERANCE_DAYS,
            # The section links readers to the edition's public archive page,
            # so a target hidden by the archive floor is treated as nonexistent.
            min_run_date=config.ARCHIVE_MIN_RUN_DATE,
        )
        if target is None or target.run_date >= issue.run_date:
            logger.info(
                "Check-in %s: no sent edition within ±%dd of %s — skipping",
                label, config.CHECKIN_TOLERANCE_DAYS, target_date,
            )
            continue
        target_items = sorted(
            target.items, key=lambda x: x.position if x.position is not None else 0
        )
        kind = f"{days}d"
        # What our own feeds brought in since that edition that looks like a
        # follow-up to each of its stories (run or not) — so the writer never
        # has to rediscover by web search what we already hold. Today's
        # edition is excluded (it's in today_block already, and its links
        # must not be duplicated).
        # Timed: one unindexed title-LIKE scan of `items` per story, on the
        # pre-preview critical path — so a regression shows in the journal
        # before it shows in the 06:30 preview's arrival time.
        t0 = time.monotonic()
        followups_block = await render_ingested_followups_block(
            session, target, target_items,
            per_story=config.CHECKIN_FOLLOWUPS_PER_STORY,
            exclude_issue_ids={issue.id},
        )
        logger.info(
            "Check-in %s: ingested follow-ups block for %d stories in %.1fs (%d chars)",
            kind, len(target_items), time.monotonic() - t0, len(followups_block or ""),
        )
        data = CheckinInput(
            kind=kind,
            label=label,
            days_ago=(issue.run_date - target.run_date).days,
            target_run_date=target.run_date.isoformat(),
            target_edition_block=render_edition_block(
                target, items=target_items, include_checkins=False,
                # No cards here: they are not in target_items, so a card the
                # writer tried to check in on would only be dropped by the
                # id-validated parser — the check-in duty is the stories.
                include_quick_takes=False, include_ids=True
            ),
            today_edition_block=today_block,
            ingested_followups_block=followups_block,
            recent_checkins_block=recent_checkins_block,
            # The writer's per-story updates reference these ids; the parsed
            # result snapshots each story's title/url from THIS list (our own
            # DB rows), never from model text.
            target_items=[
                {"id": str(it.id), "title": it.title, "url": it.url}
                for it in target_items
            ],
        )
        result = await provider.write_checkin(data, toolkit=toolkit)
        if not result.items:
            logger.info("Check-in %s (%s): writer returned nothing — omitting",
                        label, target.run_date)
            continue
        entry = {
            "kind": kind,
            "label": label,
            "target_issue_id": str(target.id),
            "target_run_date": target.run_date.isoformat(),
            # One entry per story of the target edition, in printed order:
            # {"title", "url", "update", "spans", "links"} (title/url are our
            # snapshot; update is the writer's short note, with its
            # inline follow-up links pre-split into "spans" and mirrored into
            # "links" for the surfaces that can't embed one), plus
            # "significant": False on stories the writer judged quiet —
            # renderers collapse those to a linked headline under a "No
            # significant updates" sub-heading (the update stays stored for
            # the reviewer + retro). Older editions carry the legacy
            # single-blob shape ("text" + edition-level "links") instead —
            # renderers support both.
            "items": result.items,
        }
        # The writer's internal per-item grade of the PAST edition's selection
        # (did each story matter in hindsight?). Stored for the weekly retro's
        # calibration mining — renderers read only text/links, so it never
        # reaches readers, and apply_checkin_patches copies unknown keys so a
        # reviewer's text patch can't drop it.
        if result.hindsight:
            entry["hindsight"] = result.hindsight
        checkins.append(entry)
        logger.info("Check-in %s: wrote %d story update(s), %d link(s) (target %s)",
                    label, len(result.items),
                    sum(len(i.get("links") or []) for i in result.items),
                    target.run_date)

    issue.checkins = checkins or None
    await session.flush()
    return len(checkins)


def _inline_urls(ci: dict) -> set[str]:
    """The urls a stored story note carries INSIDE its prose (see
    ``provider._split_inline_links``). Empty for a linkless or legacy note."""
    return {
        sp["u"] for sp in ci.get("spans") or []
        if isinstance(sp, dict) and isinstance(sp.get("u"), str)
    }


def _apply_story_flag(ni: dict, pi: dict, base: dict, kind) -> None:
    """Apply a patch entry's explicit ``significant`` opinion onto one story.

    Stored-shape convention (``digest._checkin_significant``): only an
    explicit False is kept; True means no key. Shared by the replacement and
    flag-only-merge paths so the no-note refusal can't drift between them."""
    if not pi["significant"]:
        ni["significant"] = False
    elif pi.get("update") or (base.get("update") or "").strip():
        ni.pop("significant", None)
    else:
        # Un-hiding a story with NO note would delete it instead
        # (_checkin_items keeps an update-less story only while it is
        # explicitly quiet) — the exact opposite of "surface it". Keep it
        # quiet, loudly; surfacing needs prose, so the fix is a patch that
        # supplies an update.
        logger.warning(
            "revise checkins patch [%s]: cannot surface %r — "
            "no stored note to show; kept as headline-only "
            "(supply an update to surface it)",
            kind,
            (base.get("title") or base.get("url") or "")[:120],
        )


def apply_checkin_patches(current: list | None, patches: list[dict]) -> list | None:
    """Apply the revise pass's check-in patches (pure; returns a NEW list).

    Patch semantics mirror the tri-state recommended flag: only the kinds a
    patch names change, and every unmentioned check-in is preserved verbatim.
    ``drop: true`` removes that section. For per-story entries, ``items`` is a
    replacement list — each patch item names a stored story by its original
    ``url`` (validated in ``_parse_revise_checkins``), carries over the stored
    title/url snapshot, and replaces ``update``/``links`` only where the patch
    supplies them, so a reviewer can drop or rewrite one story without
    re-typing the rest. Legacy blob entries patch via ``text``/``links``.
    Returning fresh dicts matters: ``Issue.checkins`` is a JSON column, and
    in-place mutation wouldn't be change-tracked.

    One carve-out from replacement semantics: a patch whose entries ALL carry
    only ``url`` + ``significant`` — and at least one actually carries the
    flag — is a **flag-only merge**: the flags are applied onto the stored
    list in stored order and every unnamed story is preserved. "Tuck story 3
    away" is the likeliest reviewer ask this flag invites, and a model
    executing it routinely lists only the story it changed; under replacement
    semantics that valid-looking patch would silently delete the rest of the
    section from the digest that then sends. A bare url-only keep-list stays
    a replacement (the documented drop-by-omission idiom carries no flag to
    merge), and so does any patch carrying ``update``/``links`` — omitting a
    story there still drops it — but a shrinking replacement logs a WARNING
    with the count, mirroring the already-covered retirement's half-the-pool
    tripwire.
    """
    if not current:
        return current
    by_kind = {p.get("kind"): p for p in patches if isinstance(p, dict)}
    out: list[dict] = []
    for c in current:
        if not isinstance(c, dict):
            continue
        patch = by_kind.get(c.get("kind"))
        if patch is None:
            out.append(dict(c))
            continue
        if patch.get("drop"):
            continue
        nc = dict(c)
        if patch.get("items"):
            stored_list = [
                ci for ci in c.get("items") or [] if isinstance(ci, dict)
            ]
            if (
                all(set(pi) <= {"url", "significant"} for pi in patch["items"])
                and any("significant" in pi for pi in patch["items"])
            ):
                # Flag-only merge (see docstring): a purely presentational
                # patch is structurally incapable of deleting stories. A
                # bare url-only list stays a REPLACEMENT — that shape is the
                # documented drop-by-omission idiom, and it carries no flag
                # opinion to merge.
                flags = {
                    pi.get("url"): pi for pi in patch["items"]
                    if "significant" in pi
                }
                if len(patch["items"]) < len(stored_list):
                    # The divergence from replacement semantics must be
                    # legible: an omitted story here is KEPT, not dropped.
                    logger.info(
                        "revise checkins patch [%s]: flag-only merge named "
                        "%d of %d stories — unnamed stories kept verbatim",
                        c.get("kind"), len(patch["items"]), len(stored_list),
                    )
                merged = []
                for base in stored_list:
                    ni = dict(base)
                    pi = flags.get(base.get("url"))
                    if pi is not None:
                        _apply_story_flag(ni, pi, base, c.get("kind"))
                    merged.append(ni)
                if merged:
                    nc["items"] = merged
                if patch.get("text"):
                    nc["text"] = patch["text"]
                if "links" in patch:
                    nc["links"] = patch["links"]
                out.append(nc)
                continue
            # Applied in the PATCH's order, deliberately: the writer restores
            # the old edition's printed order (_parse_checkin_items), but a
            # reviewer's explicit replacement may reorder the section.
            stored = {ci.get("url"): ci for ci in stored_list}
            merged = []
            for pi in patch["items"]:
                base = stored.get(pi.get("url"))
                if base is None:
                    continue
                ni = dict(base)
                if pi.get("update"):
                    # The note's inline-link spans belong to that exact text —
                    # replacing one without the other would render the old
                    # note's links over the new words. The patch always carries
                    # both (_parse_revise_checkins); an empty list clears them.
                    was_inline = _inline_urls(base)
                    ni["update"] = pi["update"]
                    ni["spans"] = pi.get("spans") or []
                    if "links" not in pi and was_inline:
                        # The rewrite dropped the markup and named no links of
                        # its own. An ex-inline link's TITLE is a fragment of
                        # the sentence just deleted, so trailing it under the
                        # new note reads as nonsense — keep only the links that
                        # were already out-of-line (they have real titles).
                        ni["links"] = [
                            lk for lk in ni.get("links") or []
                            if isinstance(lk, dict) and lk.get("url") not in was_inline
                        ]
                if "links" in pi:
                    ni["links"] = pi["links"]
                    if "update" not in pi:
                        # A links-only patch: a url the reviewer just removed
                        # must stop being a live href in the prose too.
                        keep = {lk.get("url") for lk in pi["links"]
                                if isinstance(lk, dict)}
                        ni["spans"] = [
                            sp if sp.get("u") in keep else
                            {k: v for k, v in sp.items() if k != "u"}
                            for sp in ni.get("spans") or [] if isinstance(sp, dict)
                        ]
                if "significant" in pi:
                    _apply_story_flag(ni, pi, base, c.get("kind"))
                elif pi.get("update") and pi["update"] != base.get("update"):
                    # A REWRITTEN note with no explicit flag un-hides the
                    # story: the editor wrote new prose to be read, and
                    # leaving it collapsed in the quiet list would make the
                    # reviewer's requested rewrite silently invisible. Gated
                    # on the text actually changing — the patch is a whole-
                    # list replacement, and a model executing a one-story
                    # edit routinely echoes every other story's note
                    # verbatim (both sides are post-_split_inline_links
                    # plain text, so an echo compares equal).
                    ni.pop("significant", None)
                merged.append(ni)
            if merged:  # zero survivors = no-op, never a silent wipe
                if len(merged) < len(stored_list):
                    # Dropping by omission is legitimate replacement
                    # semantics, but it's also what a model executing a
                    # one-story edit produces by accident — make the shrink
                    # legible in /check-logs (the already-covered
                    # retirement's tripwire stance).
                    logger.warning(
                        "revise checkins patch [%s]: replacement kept %d of "
                        "%d stored stories — %d dropped by omission",
                        c.get("kind"), len(merged), len(stored_list),
                        len(stored_list) - len(merged),
                    )
                nc["items"] = merged
        if patch.get("text"):
            nc["text"] = patch["text"]
        if "links" in patch:
            nc["links"] = patch["links"]
        out.append(nc)
    return out or None
