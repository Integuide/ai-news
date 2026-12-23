"""The audio edition's public surface: the podcast feed and the files it names.

    /podcast                        the page for people: the newest episode, how to follow
    /podcast.xml                    the RSS feed (newest AUDIO_FEED_EPISODES)
    /audio/<run date>[-rN].mp3      an episode (Range and HEAD, for podcast apps)
    /audio/chapters/<issue id>.json its Podcasting 2.0 chapters
    /audio/cover.jpg                the show's cover

Every read goes through the archive's visibility rule
(``ai_news.visibility``): an edition hidden from the archive has no episode
here either. Episodes are built elsewhere (``ai_news/audio/build.py``, its own
timer); this module only serves what ``audio_episodes`` says is published.
With no episode yet the feed is valid and empty.

The feed and the files are reachable whether or not ``config.AUDIO_PUBLIC``
is on: off only means no page links them, ``/podcast`` is not there, and the
feed asks directories not to list it (docs/audio.md, "Cutover").
"""

from __future__ import annotations

import hashlib
import re
import uuid
from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import config
from ai_news.audio import assemble, feed
from ai_news.audio.build import episodes_dir
from ai_news.db import get_session
from ai_news.features import register_feature
from ai_news.models import AudioEpisode, Issue
from ai_news.visibility import visible_conditions
from server import archive_routes, templates

router = APIRouter()

_FEED_CACHE = "public, max-age=300"
# An episode's bytes never change under one name: a rebuild gets a new name.
_AUDIO_CACHE = "public, max-age=31536000, immutable"
_AUDIO_NAME_RE = re.compile(r"(\d{4}-\d{2}-\d{2})(?:-r\d+)?\.mp3", re.ASCII)


def _published():
    """Episodes with audio, for visible editions, joined to their edition."""
    return (
        select(AudioEpisode, Issue)
        .join(Issue, AudioEpisode.issue_id == Issue.id)
        .where(*visible_conditions(), AudioEpisode.audio_file.is_not(None))
    )


def _about() -> str:
    """What the audio edition is: the feed's description."""
    return f"{archive_routes._FEED_SUBTITLE} {feed.SYNTHETIC_NOTE}"


async def episode_for_issue(session: AsyncSession, issue_id) -> AudioEpisode | None:
    """The edition's published episode, for a page that shows a player."""
    row = (await session.execute(
        _published().where(Issue.id == issue_id)
    )).first()
    return row[0] if row else None


def _feed_canonical() -> dict[str, str]:
    """Tells a search engine that the page for people stands for the feed.

    Google keeps a feed with enclosures in its web results, where it drops
    other feeds, in case the show has no page. Ours has one. 2026-12-04:
    ``/podcast.xml`` drew 70 impressions in a week at position 4.7 against 1
    for ``/podcast``, and a click on the feed shows XML. A canonical is a
    signal Google may decline, and it is the one that asks nothing of a
    podcast directory: ``X-Robots-Tag: noindex`` is the certain way out of
    web results, and was also Google's stated way out of its podcast
    listings, so it is the maintainer's to choose (docs/audio.md, "The feed in
    search results"). Only once the page exists."""
    if not config.AUDIO_PUBLIC:
        return {}
    return {"Link": f'<{config.APP_BASE_URL}{templates.LISTEN_PATH}>; rel="canonical"'}


@router.api_route(feed.FEED_PATH, methods=["GET", "HEAD"], include_in_schema=False)
async def podcast_feed(
    request: Request, session: AsyncSession = Depends(get_session, scope="function"),
):
    rows = (await session.execute(
        _published().order_by(Issue.sent_at.desc()).limit(config.AUDIO_FEED_EPISODES)
    )).all()
    xml = archive_routes._XML_INVALID_RE.sub("", feed.build(
        [(ep, issue) for ep, issue in rows],
        description=_about(),
        public=config.AUDIO_PUBLIC,
    ))
    # Of what is served, so a change to the template reaches an app that polls.
    etag = f'"{hashlib.sha1(xml.encode()).hexdigest()[:20]}"'
    headers = {"Cache-Control": _FEED_CACHE, "ETag": etag, **_feed_canonical()}
    if archive_routes._not_modified(request, etag, None):
        return Response(status_code=304, headers=headers)
    return Response(xml, media_type="application/rss+xml", headers=headers)


@router.api_route(templates.LISTEN_PATH, methods=["GET", "HEAD"], response_class=HTMLResponse,
                  include_in_schema=False)
async def podcast_page(session: AsyncSession = Depends(get_session, scope="function")):
    if not config.AUDIO_PUBLIC:
        return HTMLResponse(templates.not_found_page(), status_code=404)
    row = (await session.execute(_published().order_by(Issue.sent_at.desc()).limit(1))).first()
    episode = None
    if row:
        ep, issue = row
        episode = {
            "url": feed.audio_url(ep.audio_file), "minutes": round((ep.duration_s or 0) / 60) or None,
            "title": ep.title or feed.SHOW_TITLE, "date": issue.run_date, "href": f"/archive/{issue.id}",
        }
    return HTMLResponse(templates.page_shell(
        "Podcast · Integuide AI News",
        templates.render_podcast_page(
            about=_about(), feed_url=f"{config.APP_BASE_URL}{feed.FEED_PATH}", episode=episode),
        description=_about(),
        active="podcast",
        canonical=f"{config.APP_BASE_URL}{templates.LISTEN_PATH}",
    ), headers={"Cache-Control": _FEED_CACHE})


@router.api_route(feed.COVER_PATH, methods=["GET", "HEAD"], include_in_schema=False)
async def podcast_cover():
    return FileResponse(assemble.COVER, media_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=86400"})


@router.api_route("/audio/chapters/{issue_id}.json", methods=["GET", "HEAD"], include_in_schema=False)
async def episode_chapters(
    issue_id: str, session: AsyncSession = Depends(get_session, scope="function"),
):
    try:
        key = uuid.UUID(issue_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="No such episode.")
    ep = await episode_for_issue(session, key)
    if ep is None:
        raise HTTPException(status_code=404, detail="No such episode.")
    return JSONResponse(assemble.chapters_payload(ep.chapters or []),
                        media_type="application/json+chapters",
                        headers={"Cache-Control": _FEED_CACHE})


@router.api_route("/audio/{name}", methods=["GET", "HEAD"], include_in_schema=False)
async def episode_audio(
    name: str, session: AsyncSession = Depends(get_session, scope="function"),
):
    """The MP3 by the name the feed gave it. The name is looked up, never
    joined to a path as typed: only a file a published episode names is read."""
    m = _AUDIO_NAME_RE.fullmatch(name)
    try:
        day = date.fromisoformat(m.group(1)) if m else None
    except ValueError:  # the shape of a date, not a date ("2026-13-45")
        day = None
    if day is None:
        raise HTTPException(status_code=404, detail="No such episode.")
    row = (await session.execute(
        _published().where(AudioEpisode.audio_file == name)
    )).first()
    if row is None:
        # A name an earlier build of the same edition had (an app that still
        # holds the old enclosure after a correction's rebuild): send it on.
        current = (await session.execute(
            _published().where(Issue.run_date == day)
        )).first()
        if current is None:
            raise HTTPException(status_code=404, detail="No such episode.")
        return RedirectResponse(f"/audio/{current[0].audio_file}", status_code=302)
    path = episodes_dir() / row[0].audio_file
    if not path.is_file():
        raise HTTPException(status_code=404, detail="No such episode.")
    return FileResponse(path, media_type="audio/mpeg", headers={"Cache-Control": _AUDIO_CACHE})


register_feature("audio", router)
