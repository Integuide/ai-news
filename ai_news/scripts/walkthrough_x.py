#!/usr/bin/env python
"""Walkthrough of the X / Twitter adapter (component 3, X half).

Runs the REAL adapter code over a crafted timeline payload so you can read, end
to end, exactly what the system does with a specific account's posts — the
artifact to review before trusting a daily run:

  PART 1  config knobs + the per-post cost model (why we exclude replies)
  PART 2  parse a sample API response → the RawItems ingest will persist
  PART 3  since-filtering + the per-account cap (the scoping levers)
  PART 4  a back-of-envelope monthly cost for the seeded account set
  PART 4b the single-status lookup's X-native content: an X Article's body,
          the quoted post, and the one-shot 400 fallback (crafted payloads)
  PART 5  OPTIONAL live pass: resolve one handle + read its real timeline, gated
  PART 6  OPTIONAL live pass: look up one real status URL — the check that the
          live API returns the Article body and the quoted post, gated

Offline + deterministic by default: a canned payload stands in for the X API —
no network, no token. Set X_API_BEARER_TOKEN and WALKTHROUGH_LIVE=1 for PART 5;
add WALKTHROUGH_X_STATUS=<status url> for PART 6 (about $0.01 a run).

Run:  python scripts/walkthrough_x.py
      WALKTHROUGH_LIVE=1 python scripts/walkthrough_x.py   # + one real X read
      WALKTHROUGH_LIVE=1 WALKTHROUGH_X_STATUS=https://x.com/<h>/status/<id> \
          python scripts/walkthrough_x.py                  # + one real lookup
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_news import config  # noqa: E402
from ai_news.sources.base import filter_since  # noqa: E402
from ai_news.sources import x as x_source  # noqa: E402
from ai_news.sources.x import XAdapter, parse_tweets  # noqa: E402
from ai_news.sources.x_seed import X_ACCOUNTS, X_ACCOUNTS_DISABLED  # noqa: E402

SAMPLE = {
    "data": [
        {"id": "1800000000000000003", "text": "We're releasing a new dangerous-capability "
         "eval today — measurable cyber uplift, with the mitigations we shipped.",
         "created_at": "2026-06-07T14:00:00.000Z", "lang": "en"},
        {"id": "1800000000000000002", "text": "Good question — the agentic-coding numbers "
         "mainly reflect long-horizon task completion, not raw speed.",
         "created_at": "2026-06-07T09:30:00.000Z",
         "referenced_tweets": [{"type": "replied_to", "id": "1799000000000000000"}]},
        {"id": "1800000000000000001", "text": "Worth reading in full →",
         "created_at": "2026-06-04T22:00:00.000Z",
         "referenced_tweets": [{"type": "quoted", "id": "1798000000000000000"}]},
    ],
    "meta": {"result_count": 3},
}


def hr(title: str) -> None:
    print("\n" + "═" * 78 + f"\n {title}\n" + "═" * 78)


def part1() -> None:
    hr("PART 1 — config knobs & the per-post cost model")
    print(f"  X_API_BASE              {config.X_API_BASE}")
    print(f"  X_DEFAULT_EXCLUDE       {config.X_DEFAULT_EXCLUDE!r}   (replies dominate volume)")
    print(f"  X_MAX_TWEETS_PER_ACCOUNT {config.X_MAX_TWEETS_PER_ACCOUNT}   (per-account/run cap)")
    print(f"  token configured        {bool(config.X_API_BEARER_TOKEN)}")
    print(
        "\n  Billing is per post *returned* (~$0.005 official). Cost scales with total\n"
        "  posts+replies pulled, NOT #accounts or poll frequency. So the levers are:\n"
        "   (1) exclude replies/retweets (default on)   (2) trim prolific accounts."
    )


def part2() -> None:
    hr("PART 2 — parse a sample timeline → RawItems (the ingest input)")
    items = parse_tweets(SAMPLE, "ESYudkowsky")
    for it in items:
        print(f"\n  • {it.published_at:%Y-%m-%d %H:%M}  [{it.kind}]  id={it.external_id}")
        print(f"    url:   {it.url}")
        print(f"    title: {it.title}")
    print("\n  Each post is tagged original/reply/quote/retweet — ingest tallies these per\n"
          "  account into x_ingest_stats; see `setup_x_sources.py --costs` for the $ report.")


def part3() -> None:
    hr("PART 3 — since-filter + per-account cap (scoping)")
    items = parse_tweets(SAMPLE, "ESYudkowsky")
    since = datetime(2026, 6, 6, tzinfo=timezone.utc)
    kept = filter_since(items, since)
    print(f"  parsed {len(items)} tweets; since={since:%Y-%m-%d} → kept {len(kept)} "
          f"(dropped {len(items) - len(kept)} older than the cursor)")
    print(f"  kept ids: {[i.external_id for i in kept]}")
    print(f"\n  On a daily run, since = yesterday's cursor, so each account yields only\n"
          f"  its last ~24h of posts; the per-account cap ({config.X_MAX_TWEETS_PER_ACCOUNT}) bounds a busy day.")


def part4() -> None:
    hr("PART 4 — back-of-envelope monthly cost for the seeded set")
    enabled = len(X_ACCOUNTS)
    print(f"  seeded accounts: {enabled} enabled + {len(X_ACCOUNTS_DISABLED)} disabled (adversarial)")
    for label, per_day in [("light (originals only)", 3), ("typical", 8), ("chatty", 20)]:
        per_month = enabled * per_day * 30
        official = per_month * 0.005
        third = per_month * 0.00015
        print(f"  {label:<24} ~{per_day:>2}/acct/day → {per_month:>6,} posts/mo  "
              f"official ${official:>6.2f}  (twitterapi.io ${third:.2f})")
    print("\n  Excluding replies (the default) is what keeps 'chatty' accounts cheap.")


# A quote-post (quoting a lab's announcement) and an X Article's own post, as
# GET /2/tweets returns them with tweet.fields=…,article and
# expansions=author_id,referenced_tweets.id,referenced_tweets.id.author_id.
# The ``article`` shape is the reported one; the live API is unverified (PART 6).
LOOKUP_SAMPLE = {
    "data": [
        {"id": "1900000000000000001", "author_id": "1", "conversation_id": "1900000000000000001",
         "text": "This is the release that matters this month — read the eval section. https://t.co/q",
         "referenced_tweets": [{"type": "quoted", "id": "1899999999999999999"}],
         "public_metrics": {"like_count": 840, "retweet_count": 120, "reply_count": 40}},
        {"id": "1900000000000000002", "author_id": "3", "conversation_id": "1900000000000000002",
         "text": "https://t.co/article",
         "article": {"title": "Why agent sandboxes leak",
                     "preview_text": "Every sandbox we tested leaked…",
                     "plain_text": "Every sandbox we tested leaked in the same way: the "
                                   "agent was allowed to read its own logs &amp; config.",
                     "cover_media": "3_190000"}},
    ],
    "includes": {
        "users": [
            {"id": "1", "username": "commentator", "name": "A Commentator"},
            {"id": "2", "username": "examplelab", "name": "Example Lab"},
            {"id": "3", "username": "joe_essays", "name": "Joe"},
        ],
        "tweets": [
            {"id": "1899999999999999999", "author_id": "2",
             "text": "Introducing Model Z: open weights, and a 40-page safety card &lt;link&gt;"},
        ],
    },
}


async def part4b() -> None:
    hr("PART 4b — status lookup: the X-native content behind a post")
    print("  The tips step, the review reply's X links and the verbatim repair look")
    print("  posts up one by one. Since 2026-10-03 the lookup also asks for the")
    print(f"    tweet.fields = {x_source._LOOKUP_TWEET_FIELDS}")
    print(f"    expansions   = {x_source._LOOKUP_EXPANSIONS}")
    print("  so an X Article's body and the QUOTED post come back too.\n")
    seen: list[dict] = []
    fail_first = {"on": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/tweets/search/recent"):
            return httpx.Response(200, json={"data": []})
        params = dict(request.url.params)
        seen.append(params)
        if fail_first["on"] and "article" in params["tweet.fields"].split(","):
            return httpx.Response(400, json={"title": "Invalid Request",
                                             "detail": "The `article` query parameter value is not one of …"})
        return httpx.Response(200, json=LOOKUP_SAMPLE)

    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    x_source.httpx.AsyncClient = lambda *a, **k: real_client(*a, **{**k, "transport": transport})
    token = config.X_API_BEARER_TOKEN
    config.X_API_BEARER_TOKEN = token or "walkthrough-offline"
    x_logger = logging.getLogger("ai_news.sources.x")
    x_level = x_logger.level
    try:
        urls = ["https://x.com/commentator/status/1900000000000000001",
                "https://x.com/joe_essays/status/1900000000000000002"]
        out = await x_source.fetch_statuses(urls)
        for url in urls:
            ctx = out[url]
            print(f"  ● {url}")
            print(f"    headline     : {ctx.headline}")
            print(f"    own_text()   : {ctx.own_text()!r}")
            print("      (what an Item summary + a Quick-Take card carry — the Article is the")
            print("       author's own words; a QUOTED post never is)")
            print(f"    quoted       : {ctx.quoted.author + ' ' + ctx.quoted.url if ctx.quoted else '—'}")
            print("    render() — the tips prompt's block:")
            for line in ctx.render().splitlines():
                print(f"      | {line}")
            print()
        print("  The 400 fallback — X's OpenAPI spec now says post.fields / referenced_posts,")
        print("  so an unaccepted name must never cost us the post itself:")
        seen.clear()
        fail_first["on"] = True
        x_logger.setLevel(logging.ERROR)  # keep the trace tidy (restored below)
        out = await x_source.fetch_statuses(urls[:1])
        for i, params in enumerate(seen, 1):
            print(f"    request {i}: tweet.fields={params['tweet.fields']}")
            print(f"               expansions={params['expansions']}")
        print(f"    post resolved anyway? {bool(out)}  (text: {out[urls[0]].text[:50]!r}…)")
    finally:
        x_source.httpx.AsyncClient = real_client
        config.X_API_BEARER_TOKEN = token
        # PART 6's live check reads this logger's INFO lines.
        x_logger.setLevel(x_level)


async def part6_live_status() -> None:
    hr("PART 6 — LIVE: one real status lookup (Article body? quoted post?)")
    url = os.getenv("WALKTHROUGH_X_STATUS", "").strip()
    if not (os.getenv("WALKTHROUGH_LIVE") and config.X_API_BEARER_TOKEN and url):
        print("  skipped (set WALKTHROUGH_LIVE=1, X_API_BEARER_TOKEN and "
              "WALKTHROUGH_X_STATUS=<status url> to run).")
        return
    logging.basicConfig(level=logging.INFO, format="  log: %(message)s")
    ctx = (await x_source.fetch_statuses([url], include_threads=False)).get(url)
    if ctx is None:
        print("  NOT RESOLVED — see the log lines above (token, credits, or a bad URL).")
        return
    print(f"  author        : {ctx.author}")
    print(f"  article title : {ctx.article_title or '—'}")
    print(f"  article body  : {len(ctx.article_text)} chars"
          + (f" — {ctx.article_text[:120]!r}…" if ctx.article_text else ""))
    print(f"  quoted post   : {(ctx.quoted.author or '?') + ' ' + ctx.quoted.url if ctx.quoted else '—'}")
    print("  render():")
    for line in ctx.render().splitlines():
        print(f"    | {line}")
    print("\n  Read the log lines: 'publishes an X Article' = the body arrived;")
    print("  'carries an article field with no title' = a different shape (keys listed);")
    print("  'refused the Article field / quoted-post expansion' = the 400 fallback ran.")


async def part5_live() -> None:
    hr("PART 5 — LIVE: resolve + read one real timeline")
    if os.getenv("WALKTHROUGH_X_STATUS"):
        print("  skipped (WALKTHROUGH_X_STATUS is set — PART 6 is the paid read this run).")
        return
    if not (os.getenv("WALKTHROUGH_LIVE") and config.X_API_BEARER_TOKEN):
        print("  skipped (set WALKTHROUGH_LIVE=1 and X_API_BEARER_TOKEN to run).")
        return
    handle = os.getenv("WALKTHROUGH_X_HANDLE", "OfficialLoganK")

    class S:
        key = f"x_{handle.lower()}"
        config = {"handle": handle}

    since = datetime.now(timezone.utc) - timedelta(days=2)
    items = await XAdapter().fetch_new(S(), since)
    print(f"  @{handle}: {len(items)} posts in the last 2 days")
    for it in items[:5]:
        print(f"   • {it.published_at:%Y-%m-%d %H:%M}  {it.title[:80]}")


async def main() -> None:
    part1()
    part2()
    part3()
    part4()
    await part4b()
    await part5_live()
    await part6_live_status()
    print()


if __name__ == "__main__":
    asyncio.run(main())
