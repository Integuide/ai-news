"""The podcast feed: RSS 2.0 with the ``itunes:`` and Podcasting 2.0 tags.

An episode's GUID is its edition's id, the same id the reader's podcast used
(it took the Atom entry id from ``/feed.xml``, ``urn:uuid:<issue id>``, minus
the prefix). That is what lets his feed hand its listeners to this one with
``<itunes:new-feed-url>`` and no episode arriving twice: never change it.

``public=False`` (``config.AUDIO_PUBLIC`` off) adds ``itunes:block`` and
``podcast:locked``, which ask directories not to list or import the feed while
the maintainer is still comparing it with the reader's.
"""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import format_datetime
from xml.sax.saxutils import escape, quoteattr

from ai_news import config

FEED_PATH = "/podcast.xml"
# The page for people (server/audio_routes.py): the site, the edition pages and
# the email's footer link to it.
LISTEN_PATH = "/podcast"
COVER_PATH = "/audio/cover.jpg"
SHOW_TITLE = "Integuide AI News"
# Where a directory writes to check who owns the show (Spotify sends its code
# here), and public like the rest of the feed: the contact address /privacy
# gives. The maintainer's choice, 2026-11-22.
OWNER_EMAIL = "admin@integuide.com"
# The site's own feed line (archive_routes._FEED_SUBTITLE, the maintainer's
# copy) is passed in by the route; this sentence is the one thing the audio
# adds to it. Public copy: his to reword.
SYNTHETIC_NOTE = "Read aloud by synthetic voices; Integuide AI News is assembled and edited by AI."


def audio_url(name: str) -> str:
    return f"{config.APP_BASE_URL}/audio/{name}"


def chapters_url(issue_id) -> str:
    return f"{config.APP_BASE_URL}/audio/chapters/{issue_id}.json"


def _cdata(s: str) -> str:
    return "<![CDATA[" + s.replace("]]>", "]]]]><![CDATA[>") + "]]>"


def _rfc2822(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return format_datetime(dt)


def build(episodes: list, *, description: str, public: bool) -> str:
    """``episodes``: ``(AudioEpisode, Issue)`` pairs, newest first, each with
    its audio published."""
    base = config.APP_BASE_URL
    cover = base + COVER_PATH
    # Left out before the first episode: a date that moved would make the feed
    # new to every poll.
    updated = max((ep.published_at for ep, _ in episodes if ep.published_at), default=None)
    built = f"    <lastBuildDate>{_rfc2822(updated)}</lastBuildDate>\n" if updated else ""
    items = []
    for ep, issue in episodes:
        notes = ep.notes_html or ""
        items.append(f"""    <item>
      <title>{escape(ep.title or SHOW_TITLE)}</title>
      <guid isPermaLink="false">{escape(str(issue.id))}</guid>
      <pubDate>{_rfc2822(issue.sent_at or ep.published_at)}</pubDate>
      <link>{escape(f"{base}/archive/{issue.id}")}</link>
      <description>{_cdata(notes)}</description>
      <content:encoded>{_cdata(notes)}</content:encoded>
      <enclosure url={quoteattr(audio_url(ep.audio_file))} length="{int(ep.size_bytes or 0)}" type="audio/mpeg"/>
      <itunes:duration>{round(ep.duration_s or 0)}</itunes:duration>
      <itunes:episodeType>full</itunes:episodeType>
      <itunes:explicit>false</itunes:explicit>
      <podcast:chapters url={quoteattr(chapters_url(issue.id))} type="application/json+chapters"/>
    </item>""")
    private = "" if public else (
        "    <itunes:block>Yes</itunes:block>\n    <podcast:locked>yes</podcast:locked>\n"
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"
  xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"
  xmlns:podcast="https://podcastindex.org/namespace/1.0"
  xmlns:content="http://purl.org/rss/1.0/modules/content/"
  xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>{escape(SHOW_TITLE)}</title>
    <link>{escape(base)}/</link>
    <atom:link href={quoteattr(base + FEED_PATH)} rel="self" type="application/rss+xml"/>
    <description>{escape(description)}</description>
    <language>en</language>
{built}    <itunes:author>{escape(SHOW_TITLE)}</itunes:author>
    <itunes:owner><itunes:name>{escape(SHOW_TITLE)}</itunes:name><itunes:email>{escape(OWNER_EMAIL)}</itunes:email></itunes:owner>
    <itunes:summary>{escape(description)}</itunes:summary>
    <itunes:image href={quoteattr(cover)}/>
    <image><url>{escape(cover)}</url><title>{escape(SHOW_TITLE)}</title><link>{escape(base)}/</link></image>
    <itunes:category text="Technology"/>
    <itunes:category text="News"><itunes:category text="Tech News"/></itunes:category>
    <itunes:explicit>false</itunes:explicit>
    <itunes:type>episodic</itunes:type>
{private}{chr(10).join(items)}
  </channel>
</rss>
"""
