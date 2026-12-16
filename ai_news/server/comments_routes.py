"""Reader comments on an edition's page — the `comments` feature.

The rules (who may post, the signed link, names, limits) live in
``ai_news/comments.py``; the section's HTML in ``templates.render_comments``.
These routes only carry them. A subscriber's post, view or delete speaks
either through the reader's token (``k`` in the POST body, taken from the
email link's ``#discuss=`` fragment by the page's script, so no token ever
appears in a request line or a log) or, with no token, through the reader
cookie the link sets (``_set_cookie``; HttpOnly, SameSite=Lax), which needs
its CSRF field and, when the browser sends one, this site's Origin (``_who``).

- ``POST /archive/{id}/comments/view`` — the section for the token's (or
  the cookie's) reader (their form, their delete buttons); a token that could
  post also sets the cookie (``comments.cookie_worthy``). Read-only: no row is created or
  stamped, so a mail scanner that runs the page's script changes nothing.
- ``POST /archive/{id}/comments`` — post one comment. Success: 303 to the
  page with the token back in the fragment (a ``Location`` header, which
  nginx doesn't log) so the script reopens the form; a cookie post needs no
  token there, so its 303 carries only the new comment's anchor. A refusal re-renders the
  page with the reader's words still in the box (status 400, or 429 for the
  per-address limiter), never a redirect that loses them.
- A body over ``MAX_FORM_BYTES`` is refused before anything parses it, with
  a short 413 page (429 once the address is over its limit: every such post
  counts against it).
- ``POST /archive/{id}/comments/guest`` — a comment from a reader with no
  subscription link: a name and the words, no token, no cookie. It is posted
  held, and 303s to ``#comment-held`` (a note CSS reveals); the spam check
  shows it on a plain "no". A refusal re-renders as above.
- ``GET /comments/signout`` — "Not you?": the reader cookie goes; 303 to
  the signup form.
- ``GET /archive/{id}/comments`` — a reload or a copied address after a
  refused post: 303 to the edition's ``#comments``.
- ``POST /archive/{id}/comments/{comment_id}/delete`` — the author deletes
  their own comment (the row goes); 303 back the same way.

The feature also runs the comment-mail sweep (``ai_news/comment_mail.py``) in
the web process, every ``COMMENT_NOTIFY_SWEEP_S``.

Only visible editions take comments (``archive_routes._find_edition``).
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import comment_mail
from ai_news import comments as reader_comments
from ai_news import config
from ai_news.db import get_session
from ai_news.digest import _ordered_items
from ai_news.features import register_feature
from server import templates
from server.archive_routes import _find_edition, _not_found, edition_page
from server.routes import _client_ip, _RateLimiter

logger = logging.getLogger(__name__)

router = APIRouter()

# Per address, across all three routes: the per-author caps in
# ai_news/comments.py bound what a subscriber posts; this bounds how hard one
# address can knock (token guesses, view floods). In-memory, per worker (one
# worker runs, CLAUDE.md).
_limiter = _RateLimiter(max_hits=60, window_s=600)
_SLOW_DOWN = "Too many requests from your connection. Wait a few minutes, then try again."
# Guest posts, per address (an IPv6 /64: _guest_key):
# config.COMMENT_GUEST_PER_ADDRESS_MAX an hour. Only a post that lands counts
# (a refused name doesn't use one up).
_guest_limiter = _RateLimiter(max_hits=config.COMMENT_GUEST_PER_ADDRESS_MAX, window_s=3600)
_FOREIGN = "Please post from the edition\u2019s own page."
_GUEST_SLOW_DOWN = ("That's the limit for comments from one connection for now. "
                    "Try again in an hour, or subscribe and comment from your email's link.")
_TOO_LARGE = (f"That was too long to post. Comments can be up to "
              f"{config.COMMENT_MAX_CHARS:,} characters.")

_DATE_RE = re.compile(r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")

# "same-origin", not "no-referrer": under the Fetch spec a form POST from
# a no-referrer page sends "Origin: null", which the cookie and guest Origin
# checks refuse. Production's nginx appends strict-origin-when-cross-origin,
# and the last valid value wins, so there the app's value never applied (and
# the bug was staging and dev only); either policy sends our Origin on our
# own posts and no secret in a Referer (the token rides in the fragment).
_NO_STORE = {"Cache-Control": "no-store", "X-Robots-Tag": "noindex",
             "Referrer-Policy": "same-origin"}


def _oversize(request: Request, issue) -> HTMLResponse:
    """A body over ``MAX_FORM_BYTES``, refused unread: counted against the
    per-address limiter like any post (so a run of them is still limited),
    and answered with a short page, not a re-rendered edition."""
    limited = not _limiter.allow(_client_ip(request))
    message = _SLOW_DOWN if limited else _TOO_LARGE
    body = (
        f'<div class="card"><p class="comment-error" role="alert">{templates._esc(message)}</p>'
        f'<p><a href="/archive/{issue.id}#comments">Back to the edition</a></p></div>'
    )
    return HTMLResponse(templates.page_shell(message, body, active="archive"),
                        status_code=429 if limited else 413, headers=_NO_STORE)


def _back(issue, token: str, comment=None) -> RedirectResponse:
    """303 back to the edition. A link viewer's token rides back in the
    fragment; a cookie viewer needs none (the page reads the cookie)."""
    anchor = comment.id.hex[:12] if comment is not None else None
    if token:
        frag = f"{reader_comments.FRAGMENT_KEY}={token}" + (f"&c={anchor}" if anchor else "")
    else:
        frag = f"c-{anchor}" if anchor else "comments"
    return RedirectResponse(f"/archive/{issue.id}#{frag}", status_code=303,
                            headers={"Cache-Control": "no-store"})


def _cookie_attrs() -> dict:
    """One set of attributes for setting AND deleting the reader cookie:
    browsers ignore a ``__Host-`` header without Secure, so a delete without
    them would leave the reader signed in."""
    return {"httponly": True, "samesite": "lax", "path": "/",
            "secure": config.APP_BASE_URL.startswith("https://")}


def _set_cookie(response, viewer, request: Request) -> None:
    """The email link's reader stays signed in (comments.cookie_worthy) —
    never from a request another site made: a foreign page posting its own
    token must not swap a reader's sign-in for the attacker's."""
    origin = request.headers.get("origin")
    if origin is not None and origin != _site_origin():
        return
    if reader_comments.cookie_worthy(viewer):
        response.set_cookie(
            reader_comments.cookie_name(), reader_comments.make_cookie(viewer.subscriber),
            max_age=reader_comments.COOKIE_MAX_AGE_S, **_cookie_attrs(),
        )


def _guest_key(ip: str) -> str:
    """The guest limit's key: an IPv6 address counts as its /64 (one
    household or host gets a whole /64, so per address it would be no
    limit), an IPv4 address as itself."""
    import ipaddress

    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return ip
    if addr.version == 4:
        return str(addr)
    if addr.ipv4_mapped is not None:
        return str(addr.ipv4_mapped)
    return str(ipaddress.ip_network(f"{addr}/64", strict=False))


def _site_origin() -> str:
    from urllib.parse import urlsplit

    u = urlsplit(config.APP_BASE_URL)
    return f"{u.scheme}://{u.netloc}"


async def _who(session, request: Request, issue, form: dict):
    """The viewer a post or delete speaks for: the emailed link's token when
    the form carries one, else the reader cookie, which must come with its
    CSRF field and, when the browser sends one, this site's Origin."""
    if form["k"]:
        return await reader_comments.resolve_viewer(session, issue, form["k"])
    cookie = request.cookies.get(reader_comments.cookie_name())
    origin = request.headers.get("origin")
    if origin is not None and origin != _site_origin():
        return None
    viewer = await reader_comments.resolve_cookie_viewer(session, cookie)
    return viewer if reader_comments.csrf_matches(viewer, form["csrf"]) else None


# A comment form is a token, a name, a story id and at most 2,000 characters
# (up to 4 bytes each, URL-encoded): 64 KB is generous. A larger body is
# refused before anything parses it; nginx would pass up to 5 MB.
MAX_FORM_BYTES = max(64 * 1024, 12 * config.COMMENT_MAX_CHARS + 4096)


class FormTooLarge(Exception):
    pass


async def _form(request: Request) -> dict:
    declared = request.headers.get("content-length")
    if declared is None or not declared.isdigit() or int(declared) > MAX_FORM_BYTES:
        raise FormTooLarge
    form = await request.form()
    return {k: (form.get(k) or "") if isinstance(form.get(k), str) else ""
            for k in ("k", "csrf", "body", "name", "about")}


@router.post("/archive/{issue_id}/comments/view", response_class=HTMLResponse,
             include_in_schema=False)
async def comments_view(
    issue_id: str, request: Request,
    session: AsyncSession = Depends(get_session, scope="function"),
):
    issue = await _find_edition(session, issue_id)
    if issue is None:
        return HTMLResponse("", status_code=404, headers=_NO_STORE)
    if not _limiter.allow(_client_ip(request)):
        return HTMLResponse("", status_code=429, headers=_NO_STORE)
    try:
        form = await _form(request)
    except FormTooLarge:
        return HTMLResponse("", status_code=413, headers=_NO_STORE)
    viewer = await reader_comments.resolve_viewer(session, issue, form["k"])
    if viewer is None:
        viewer = await reader_comments.resolve_cookie_viewer(
            session, request.cookies.get(reader_comments.cookie_name()))
    items = await _ordered_items(session, issue)
    html = templates.render_comments(
        issue, items, await reader_comments.visible_comments(session, issue.id, viewer=viewer),
        viewer=viewer, state=None if viewer else {"link_failed": True},
        maintainer_ids=await reader_comments.maintainer_author_ids(session),
    )
    response = HTMLResponse(html, headers=_NO_STORE)
    _set_cookie(response, viewer, request)
    return response


@router.get("/comments/signout", include_in_schema=False)
async def comments_signout():
    """"Not you?": the reader cookie goes, and the reader lands on the
    signup form. A GET on purpose: signing someone out is all a forged one
    could do."""
    response = RedirectResponse("/#subscribe", status_code=303,
                                headers={"Cache-Control": "no-store"})
    response.delete_cookie(reader_comments.cookie_name(), **_cookie_attrs())
    return response


@router.get("/archive/{issue_id}/comments", include_in_schema=False)
@router.get("/archive/{issue_id}/comments/guest", include_in_schema=False)
async def comments_get(issue_id: str):
    """A reload or a copied address after a refused post lands here: send it
    to the edition's comments. Only a UUID or a ``YYYY-MM-DD`` date (the
    archive's citable form) is echoed into the Location."""
    try:
        target = f"/archive/{uuid.UUID(issue_id)}#comments"
    except ValueError:
        target = f"/archive/{issue_id}#comments" if _DATE_RE.match(issue_id) else "/archive"
    return RedirectResponse(target, status_code=303)


@router.post("/archive/{issue_id}/comments", response_class=HTMLResponse,
             include_in_schema=False)
async def comments_post(
    issue_id: str, request: Request, background: BackgroundTasks,
    session: AsyncSession = Depends(get_session, scope="function"),
):
    issue = await _find_edition(session, issue_id)
    if issue is None:
        return _not_found()
    try:
        form = await _form(request)
    except FormTooLarge:
        return _oversize(request, issue)
    state = {"body": form["body"], "name": form["name"], "about": form["about"]}
    viewer = await _who(session, request, issue, form)
    if not _limiter.allow(_client_ip(request)):
        # After the viewer is read, so a reader behind a busy shared address
        # gets their own form back, with their words, name.
        return await edition_page(session, issue, viewer=viewer,
                                  state={**state, "error": _SLOW_DOWN}, status_code=429)
    if viewer is None:
        failed = "link_failed" if form["k"] else "signin_failed"
        return await edition_page(session, issue, state={**state, failed: True}, status_code=400)
    try:
        comment = await reader_comments.post_comment(
            session, issue, viewer, body=form["body"], name=form["name"],
            about=form["about"], items=await _ordered_items(session, issue),
        )
    except reader_comments.CommentRefused as exc:
        # A refusal has written nothing outside post_comment's savepoint, and
        # that savepoint rolled itself back (expiring a new author): read the
        # viewer again before the page renders their name.
        viewer = await _who(session, request, issue, form)
        return await edition_page(session, issue, viewer=viewer,
                                  state={**state, "error": str(exc)}, status_code=400)
    new = getattr(comment, "just_posted", False)  # False for a double tap's repeat
    if new and reader_comments.is_maintainer(viewer.subscriber):
        comment.spam_verdict = "skipped"
    await session.commit()
    if new and comment.spam_verdict is None:
        background.add_task(reader_comments.check_spam, comment.id)
    response = _back(issue, viewer.token, comment)
    _set_cookie(response, viewer, request)
    return response


@router.post("/archive/{issue_id}/comments/guest", response_class=HTMLResponse,
             include_in_schema=False)
async def comments_post_guest(
    issue_id: str, request: Request, background: BackgroundTasks,
    session: AsyncSession = Depends(get_session, scope="function"),
):
    issue = await _find_edition(session, issue_id)
    if issue is None:
        return _not_found()
    try:
        form = await _form(request)
    except FormTooLarge:
        return _oversize(request, issue)
    state = {"body": form["body"], "name": form["name"]}
    ip = _client_ip(request)
    origin = request.headers.get("origin")
    if origin is not None and origin != _site_origin():
        # Another site's page posting through a visitor's browser.
        return await edition_page(session, issue, state={**state, "error": _FOREIGN},
                                  status_code=403)
    if not _limiter.allow(ip):
        return await edition_page(session, issue, state={**state, "error": _SLOW_DOWN},
                                  status_code=429)
    try:
        comment = await reader_comments.post_guest_comment(
            session, issue, body=form["body"], name=form["name"])
    except reader_comments.CommentRefused as exc:
        # Nothing was written (the savepoint rolled back). Commit to end the
        # transaction, and with it the guest advisory lock, before the page
        # renders; a commit, not a rollback, which would expire ``issue``.
        await session.commit()
        return await edition_page(session, issue, state={**state, "error": str(exc)},
                                  status_code=400)
    new = getattr(comment, "just_posted", False)  # False for a double tap's repeat
    if new and not _guest_limiter.allow(_guest_key(ip)):
        # Checked only once a post would land, so a refused one uses nothing
        # up. Over the limit, the flushed row goes and the transaction (and
        # the lock) ends before the page renders.
        await session.delete(comment)
        await session.commit()
        return await edition_page(session, issue, state={**state, "error": _GUEST_SLOW_DOWN},
                                  status_code=429)
    await session.commit()
    if new:
        background.add_task(reader_comments.check_spam, comment.id)
    return RedirectResponse(f"/archive/{issue.id}#comment-held", status_code=303,
                            headers={"Cache-Control": "no-store"})


@router.post("/archive/{issue_id}/comments/{comment_id}/delete", response_class=HTMLResponse,
             include_in_schema=False)
async def comments_delete(
    issue_id: str, comment_id: str, request: Request,
    session: AsyncSession = Depends(get_session, scope="function"),
):
    issue = await _find_edition(session, issue_id)
    if issue is None:
        return _not_found()
    try:
        form = await _form(request)
    except FormTooLarge:
        return _oversize(request, issue)
    if not _limiter.allow(_client_ip(request)):
        return await edition_page(session, issue, state={"error": _SLOW_DOWN}, status_code=429)
    viewer = await _who(session, request, issue, form)
    if viewer is None:
        failed = "link_failed" if form["k"] else "signin_failed"
        return await edition_page(session, issue, state={failed: True}, status_code=400)
    if await reader_comments.delete_own(session, viewer, issue, comment_id):
        await session.commit()
    return _back(issue, viewer.token)


class _Sweep:
    """The comment-mail sweep (``comment_mail.run_sweeper``), one per app start."""

    task: asyncio.Task | None = None
    stop: asyncio.Event | None = None


async def _startup(app) -> None:
    if config.COMMENT_NOTIFY_SWEEP_S > 0:
        _Sweep.stop = asyncio.Event()
        _Sweep.task = asyncio.create_task(comment_mail.run_sweeper(_Sweep.stop))


async def _shutdown(app) -> None:
    task, stop = _Sweep.task, _Sweep.stop
    _Sweep.task = _Sweep.stop = None
    if task is None:
        return
    stop.set()
    try:
        # A send in flight finishes; past this it is cancelled, and only that
        # one email is left "sending" (comment_mail claims one at a time).
        await asyncio.wait_for(task, timeout=15)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        task.cancel()
    except Exception:  # noqa: BLE001 — the loop had died already; shutdown goes on
        logger.exception("The comment-mail sweep had stopped with an error")


register_feature("comments", router, on_startup=_startup, on_shutdown=_shutdown)
