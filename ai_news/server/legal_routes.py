"""Privacy policy + terms of use — the `legal` feature.

Required by both AI-assistant directories the MCP server is listed in (the
OpenAI plugin portal and Claude's connectors directory each ask for a privacy
policy URL and terms URL), and owed anyway: the site has collected subscriber
addresses since June 2026 with only a footer line about them
(OBSERVABILITY.md, "A /privacy page before public analytics").

Plain server-rendered pages in the site shell. Every factual claim here
describes code in this repo — keep it true when the code changes: what a
subscriber row holds (``models.Subscriber`` / ``SubscriberEvent``), the
in-memory-only anti-spam IP handling (``signup_risk``, ``routes._RateLimiter``),
the 14-day nginx log rotation (repo-root ``docs/production-monitoring.md``
§ 2b; uvicorn's own access log is off, ``server/main.py``, so requests don't
also land in journald), the application log's year in journald and its
shortened addresses and IPs (repo-root ``deploy/journald/integuide.conf``,
``integuide.privacy.mask_email`` / ``mask_ip``; error text from another
system is logged as received, e.g. the exception in ``digest``'s "Send
failed" line; ``integuide.email.client`` masks the Mailgun replies it logs), what a bounce, complaint or expired-delivery event stores, and that an
expired delivery suppresses only after ``DELIVERY_EXPIRED_SUPPRESS_DAYS``
days in ``DELIVERY_EXPIRED_WINDOW_DAYS``
(``review_routes._apply_delivery_event``: labels held to ``_label``'s shape,
the ``_smtp_status`` codes, never the server's sentence) and that it lives
and dies with the subscriber row (``SubscriberEvent.subscriber_id``,
``ondelete="CASCADE"``), what an MCP Events
subscription stores
(``McpEventSubscription``) and that its callback URL never reaches the
application log (``webhooks.post_signed`` drops httpx's request line for its
own requests), and what a thank-you note to a featured author
stores and who finds the address (``models.AuthorNote``,
``pipeline/author_notes.py``), including the stamp a bounce, an expired
delivery or a spam report leaves on it (``AuthorNote.delivery_note``,
``review_routes._stamp_author_note_delivery``), and what a reader's
comment stores, who sees it, how its link is kept out of the request logs and
what happens to it when the subscriber leaves or is deleted
(``models.CommentAuthor`` / ``Comment``, ``ai_news/comments.py``: the token
rides in the URL fragment and in POST bodies only; both tables cascade from
the subscriber row), the copy of each comment emailed to the maintainer,
which deleting the comment leaves in his mailbox (``comment_mail.py``: one
the spam check calls spam, or one hidden on the panel first, is only
counted), who hosts that mailbox (Google, for ``CONTACT``, for
production's ``MAINTAINER_EMAIL`` and for its ``CONTACT_EMAIL``, where
contact-form messages go: DNS and production settings, outside this repo;
checked 2026-12-16, the contact address's domain 2026-12-19), and how long a deleted record stays in the
offline backup (repo-root ``scripts/prod_backup.py``: the whole database, encrypted,
``DEFAULT_KEEP`` sets on the maintainer's drive and laptop; the monthly
cadence is the runbook's, ``docs/offline-backup.md``, not a timer).
The weekly ``/check-legal`` run (mono-root ``integuide-check-legal.yml``)
reads each week's merged changes against these pages and fixes whichever
side went wrong.

Routes:
- ``GET /privacy``
- ``GET /terms``
"""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from ai_news import config
from ai_news.features import register_feature
from server import templates

router = APIRouter()

# Each page's "Last updated" line; bump a page's own date with any change of
# substance to it (one shared date made /privacy claim the terms' changes).
PRIVACY_UPDATED = "23 December 2026"
TERMS_UPDATED = "27 November 2026"
CONTACT = "admin@integuide.com"

_CONTACT_LINK = f'<a href="mailto:{CONTACT}">{CONTACT}</a>'
_CC0_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
_CC0_LINK = f'<a href="{_CC0_URL}"{templates._ext(_CC0_URL)}>CC0 1.0</a>'

PRIVACY_HTML = f"""
<article class="card legal">
<h1>Privacy policy</h1>
<p class="muted">Last updated {PRIVACY_UPDATED}</p>

<p>Integuide AI News (news.integuide.com) is run by Integuide in Sydney,
Australia. This page explains what personal information the site, the daily
email and our AI-assistant integrations collect, why, who else handles it, how
long we keep it, and what you can do about it. Questions or requests:
{_CONTACT_LINK}.</p>

<h2>The short version</h2>
<ul>
<li>If you subscribe, we keep your email address so we can send you the
digest. We never sell it or share it with anyone except the service that
delivers our email.</li>
<li>If you comment on an edition, the name you choose and what you write are
shown on that edition's page. Your email address isn't.</li>
<li>The site sets no cookies unless you open the comment link in your email,
which sets one to keep you signed in to comment. It runs no analytics or
advertising scripts.</li>
<li>Reading the site, the archive, the RSS feed, listening to the podcast or
using our ChatGPT plugin or Claude connector doesn't require an account, and we
don't build a profile of you.</li>
</ul>

<h2>What we collect and why</h2>

<h3>Subscribing</h3>
<p>When you subscribe to the daily digest or the raw feed we store your email
address, which list you joined, whether your subscription is active, and the
dates you subscribed, confirmed or unsubscribed. If a mail server refuses an
email to you (a permanent bounce) or an email is reported as spam, we record
that and stop sending to the address. If an email fails only because the
receiving server kept putting it off, we record that too and keep sending,
unless it goes on happening for most of a week. With each of these records
we keep our email service's short labels for what happened (such as
"permanent" and "bounce") and, for a failed delivery, its status code; we
don't keep the mail server's message. If you arrived through a
link carrying campaign tags (for example <code>utm_source</code>) or a
referring page, we record that tag so we know which channels bring readers.
We use this only to send you the email you asked for, to honour
unsubscribes, and to count how the list grows and shrinks.</p>

<h3>Messages you send us</h3>
<p>If you use the contact form or reply to an email, we receive what you write
and the address you send it from, and use it to read and answer you.</p>

<h3>Comments</h3>
<p>Subscribers can comment on an edition through the link in that edition's
email. When you comment we store the name you choose, what you write, which
edition it's on (and which story, if you pick one), when you posted it, and
which subscription posted it. We use the last of these so that only you can
delete your comments, to keep each name to one reader, and to limit how often
one subscription can post. Your name and your comments are shown to everyone
on the edition's page; your email address is never shown. We don't store your
IP address with a comment. When you post, the comment's text (not your name
or email address) is sent to a small AI model, who checks it for obvious
spam; a comment they flag is hidden until we look at it. The link in your
email carries a code that
identifies your subscription. Your browser sends it to us only inside the
comment form, never as part of a web address, so it doesn't appear in our
server logs. Opening that link also sets one cookie in your browser, so you
stay signed in to comment on any edition. It holds a code for your
subscription and nothing else, lasts about a year, and stops working if you
unsubscribe. "Not you?" beside the comment form removes it, as does clearing
your browser's cookies.</p>
<p>Readers who aren't subscribers can comment too, with a name and nothing
else. We store the name, what you write, which edition it's on and when you
posted it, marked as from someone who isn't a subscriber. The spam check is
sent your comment and the name you chose. Such a comment is shown only once
the spam check has passed it or we have, and you can't edit or delete it
afterwards, since nothing shows it's yours: ask us and we'll remove it. To
limit how often one connection can post, our server counts posts by IP
address in its memory, never on disk and never with the comment; the count
is gone when the server restarts.</p>

<h3>Thank-you notes to authors</h3>
<p>When an edition features someone's article or paper, we may send its
authors a short email to say so. To find an author's address, an AI
model (Anthropic's Claude) searches the web for a contact address the author
has published. A person approves every note before it is sent. We store the
author's name, the address, where we found it, which piece the note was about
and the note itself, so we don't send anyone a second note about the same
piece, or notes too close together. If a note can't be delivered or is
reported as spam, we record that too. The note says it's automated and doesn't
add anyone to a mailing list. If you'd rather not hear from us again, reply to
it and tell us.</p>

<h3>Server logs</h3>
<p>Like most websites, our web server logs each request: the IP address, the
page or API address requested (which includes any archive search terms), the
time, the referring page and the browser's user-agent string. We use these
logs to keep the service running and secure, to stop abuse, and to produce
aggregate traffic counts. They are deleted automatically after 14 days.</p>
<p>The application also keeps its own operational log, for up to a year, so
we can work out what happened when something goes wrong. It records events
such as a sign-up, an unsubscribe, a delivery or a bounce. When the
application writes an email address to this log it shortens it to its first
character and its domain (<code>j***@example.com</code>), and when it writes
a network address, such as the source of a blocked spam attempt, it keeps
the network and not the full IP address. An error message passed on from
another system, such as our email service, is logged as we received it, and
could occasionally contain a full address.</p>

<h3>Spam and abuse protection</h3>
<p>To stop automated sign-ups and form spam, the site briefly checks the
network address a request comes from (for example, against public lists of
anonymising relays and against recent spam from the same network). These
checks run in memory and are not written to our database.</p>

<h3>The ChatGPT plugin and Claude connector</h3>
<p>Our AI-assistant integration (an MCP server at
<code>news.integuide.com/mcp</code>) lets ChatGPT, Claude and similar
assistants search and read the public archive. It needs no account and never
asks for personal information. When the assistant calls it, we receive only
what that request needs, such as a search phrase or a date, and use it to
answer; we don't store those requests beyond the server logs described
above. We don't receive your conversation, your name or your account
details.</p>
<p>If you ask ChatGPT to tell you when a new edition is published, ChatGPT
registers a notification with us. We store the web address ChatGPT asks us to
notify, the signing key it provides, any topic you chose, and when the
subscription expires. It contains nothing that identifies you, and it is
deleted when it expires, when ChatGPT cancels it, or when it stops working.
Your use of ChatGPT or Claude is covered by OpenAI's or Anthropic's own
privacy policies.</p>

<h2>Who else handles your information</h2>
<ul>
<li><strong>Mailgun</strong> delivers our email, so it processes subscribers'
and featured authors' addresses and the emails we send.</li>
<li><strong>DigitalOcean</strong> hosts our servers and database.</li>
<li><strong>Google</strong> hosts our mailbox, so it handles the messages you
send us and the emails our site sends us.</li>
<li><strong>Anthropic</strong> runs the AI model who looks up featured
authors' published contact addresses and reads the notes we approve, so they
handle the authors' names and addresses and the pieces the authors wrote.
Anthropic's AI model also helps us read and moderate comments, so they see
commenters' names and comments, never their email addresses.</li>
<li><strong>OpenRouter</strong> routes each new comment's text to the small
AI model who checks it for spam (OpenAI's GPT-6 Luna), so OpenRouter and the
company hosting that model are sent the comment's text (and, for a reader who
isn't a subscriber, the name they chose), but not who wrote it.</li>
<li><strong>ElevenLabs</strong> turns each edition into the speech of our
podcast, so it is sent the edition's text, including the posts we quote and
their authors' names. It is sent nothing about subscribers or listeners.
Afterwards, <strong>OpenRouter</strong> and <strong>Google</strong> are sent
the finished episode and its script, so that Google's AI model can listen for
mistakes in the reading.</li>
</ul>
<p>We don't sell personal information or share it with advertisers. We would
disclose it only if the law required us to.</p>

<h2>How long we keep it</h2>
<ul>
<li>Subscriber records: while you're subscribed. After you unsubscribe we keep
the address marked as unsubscribed, so we never email you again by mistake.
The record of each change (a sign-up, an unsubscribe, a failed delivery or
a spam report) is kept with it. Ask us and we'll delete all of it.</li>
<li>Messages: as long as needed to deal with them.</li>
<li>Thank-you notes to authors: kept, so we never send a second note about the
same piece. Ask us and we'll delete yours.</li>
<li>Comments: until you delete them or we remove them (a comment from a
reader who isn't a subscriber, until we remove it). If you unsubscribe,
your comments stay up, and you can still delete them with the link in the
email of the edition you commented on. If you ask us to delete your
subscriber record, your name and your comments are deleted with it. A comment
we hide stays stored, out of view, until it's deleted. When your last comment
goes, so does your name, unless we've stopped that subscription commenting.
We also email ourselves a copy of each new comment, with the name on it,
unless the spam check flags it. Deleting the comment doesn't delete that
email, which stays in our mailbox until we delete it there.</li>
<li>Server logs: 14 days for the request logs; up to a year for the
application's own log, where we shorten addresses as described above.</li>
<li>Edition notifications: until they expire (at most 30 days unless
renewed) or are cancelled.</li>
<li>Backups: about once a month we make an encrypted copy of our database and
keep it ourselves, off our servers, so the service can be rebuilt if it is
lost. We keep the twelve most recent copies. Anything deleted since a copy
was made, including a record we deleted at your request, stays in that copy
until it is replaced, which takes about a year.</li>
</ul>

<h2>Your choices and rights</h2>
<p>Every email has an unsubscribe link that works in one step, and you can
delete any comment you posted as a subscriber from the edition's page. You can
also ask
us to show you, correct or delete the information we hold about you by
emailing {_CONTACT_LINK}. We'll respond within 30 days. If you're unhappy
with our answer you can complain to your local data-protection regulator (in
Australia, the Office of the Australian Information Commissioner).</p>

<h2>Children</h2>
<p>The service is for a general audience and isn't directed at children under
13. We don't knowingly collect their information.</p>

<h2>Changes</h2>
<p>If we change this policy we'll update this page and its date. Significant
changes will be announced in the digest.</p>
</article>
"""

TERMS_HTML = f"""
<article class="card legal">
<h1>Terms of use</h1>
<p class="muted">Last updated {TERMS_UPDATED}</p>

<p>These terms cover Integuide AI News: the website at news.integuide.com, the
daily emails, the RSS feed, the podcast, the public JSON API and the MCP server
used by our ChatGPT plugin and Claude connector (together, "the service"). The service is
run by Integuide. By using it you agree to these terms. Our
<a href="/privacy">privacy policy</a> explains how we handle personal
information.</p>

<h2>What the service is</h2>
<p>A free daily digest of AI news and an archive of past editions. The
summaries, headlines and commentary are written with the help of AI models,
and each edition is sent to a person for review before the daily email goes
out. They can still contain
mistakes, so check the linked sources before relying on anything. The service
is information, not professional, financial, legal or investment advice.</p>

<h2>Using the service</h2>
<ul>
<li>You may read, share, quote, copy and republish the digest, including
whole editions, in any form and without asking us (see "Our content"
below). A link back to the edition is appreciated but not required.</li>
<li>You may use the RSS feed, the JSON API and the MCP server, including
through AI assistants, provided you don't overload them. We rate-limit
requests and may block traffic that degrades the service for others.</li>
<li>Don't use the service to break the law, to send spam, to subscribe
addresses that aren't yours, or to interfere with its security.</li>
</ul>

<h2>Comments</h2>
<p>Subscribers can comment on editions, and so can readers who aren't
subscribers. Keep comments civil and on topic.
Don't post spam or advertising, anything unlawful, anything you don't have the
right to share, or anyone's personal information, and don't pretend to be
someone else. You're responsible for what you post. We may hide or delete any
comment, and stop a subscription from commenting. Your comments stay yours; by
posting one you let us show it on the site and keep it as our
<a href="/privacy">privacy policy</a> describes. Comments are readers' views,
not ours.</p>

<h2>Third-party content</h2>
<p>Editions link to and quote articles, papers and posts by other people. That
material belongs to its authors, and we aren't responsible for third-party
sites. We quote it, including whole posts in Quick Takes, for news
reporting and commentary, and the podcast reads those quotes aloud in a
synthetic voice, each introduced with its author's name. If
you believe something we've published infringes your rights, email
{_CONTACT_LINK} and we'll look at it promptly.</p>

<h2>Our content</h2>
<p>The digest's own text (its selection, headlines, summaries and
commentary) is dedicated to the public domain under {_CC0_LINK}. Anyone may
copy, republish, adapt and redistribute it, in whole or in part,
commercially or not, without asking or crediting us: in another newsletter,
on a website, as a podcast, in a dataset. The dedication covers only what's
ours. Words we quote from other people stay theirs, including the posts
reproduced in Quick Takes (see "Third-party content" above), and so do
readers' comments.</p>

<h2>No warranty</h2>
<p>The service is provided free and "as is". We don't promise it will be
accurate, complete, uninterrupted or available at any particular time, and we
may change, pause or stop any part of it. To the extent the law allows, we
are not liable for any loss arising from your use of the service or reliance
on its content. Nothing in these terms excludes rights you have under the
Australian Consumer Law that can't be excluded.</p>

<h2>Changes and contact</h2>
<p>We may update these terms; the current version is always on this page. These
terms are governed by the laws of New South Wales, Australia. Questions:
{_CONTACT_LINK}.</p>
</article>
"""


def _page(title: str, body: str, path: str, description: str) -> HTMLResponse:
    return HTMLResponse(
        templates.page_shell(
            f"{title} · Integuide AI News",
            body,
            description=description,
            canonical=f"{config.APP_BASE_URL}{path}",
        )
    )


@router.get("/privacy", response_class=HTMLResponse)
async def privacy():
    return _page("Privacy policy", PRIVACY_HTML, "/privacy",
                 "What personal information Integuide AI News collects, why, and your choices.")


@router.get("/terms", response_class=HTMLResponse)
async def terms():
    return _page("Terms of use", TERMS_HTML, "/terms",
                 "The terms for using the Integuide AI News site, emails, feed, API and MCP server.")


register_feature("legal", router)
