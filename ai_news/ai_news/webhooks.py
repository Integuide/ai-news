"""Outbound signed webhooks — the delivery half of MCP Events.

ChatGPT subscribes to our ``edition.published`` event with a callback URL and
a signing secret (``ai_news/mcp_events.py``); this module is how we POST to
that URL. Two jobs, both dictated by OpenAI's MCP Events guide
(developers.openai.com/plugins, "MCP Events"):

- **Sign every request with Standard Webhooks** (standardwebhooks.com): the
  secret is ``whsec_<base64 key>`` and the signature is
  ``v1,<base64 HMAC-SHA256(key, "<id>.<timestamp>.<body>")>``, sent with the
  ``webhook-id`` / ``webhook-timestamp`` / ``webhook-signature`` headers. The
  body is serialised ONCE and those exact bytes are signed and sent.
- **Treat the callback URL as hostile.** Anyone can subscribe (the MCP
  endpoint is public and unauthenticated), so a callback URL is a
  third-party-chosen destination for a POST from our server. ``post_signed``
  therefore: requires
  https on the default port with no userinfo; resolves the host and refuses
  it unless EVERY address is globally routable; connects to a validated
  address itself, IPv4 first, the next one only if a connect fails (Host header + TLS SNI/cert check keep the original name,
  so DNS rebinding between check and connect can't redirect the POST); never
  follows a redirect or an environment proxy; reads at most
  ``RESPONSE_MAX_BYTES`` back; and gives up after ``TOTAL_TIMEOUT_S``, the
  lookup included.
  The pipeline's fetch of a third-party-chosen page
  (``itemops._PinnedTransport``) uses the same address rule and the same
  pinning; only the URL rules differ (a page may be plain http, on any port,
  carry a user:password part, or be a public IP address).
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import hashlib
import hmac
import ipaddress
import json
import logging
import socket
import time
import zlib
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

SECRET_PREFIX = "whsec_"
# OpenAI: "Require a whsec_ signing secret whose base64 value decodes to 24–64 bytes."
SECRET_MIN_BYTES = 24
SECRET_MAX_BYTES = 64
# OpenAI: "a complete request body no larger than 256 KiB".
BODY_MAX_BYTES = 256 * 1024
CALLBACK_URL_MAX_CHARS = 2048
RESPONSE_MAX_BYTES = 16 * 1024
TIMEOUT_S = 10.0
# A wall-clock bound on one POST, DNS lookup to last byte read. httpx's timeout
# is per operation, so a receiver trickling a byte every few seconds would
# never trip it and could hold a delivery (and the pass waiting on it) for
# hours.
TOTAL_TIMEOUT_S = 20.0
USER_AGENT = "InteguideAINews-Webhooks/1.0 (+https://news.integuide.com)"


class CallbackRefused(ValueError):
    """The callback URL failed validation; ``reason`` is a short machine tag
    (it becomes the JSON-RPC error's ``data.reason``)."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def decode_secret(secret: str) -> bytes:
    """The HMAC key inside a ``whsec_`` secret. Raises ``ValueError`` on any
    other shape — a subscription with an unusable secret is refused up front,
    never discovered at the first delivery."""
    if not isinstance(secret, str) or not secret.startswith(SECRET_PREFIX):
        raise ValueError("signing secret must start with whsec_")
    try:
        key = base64.b64decode(secret[len(SECRET_PREFIX):], validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("signing secret is not valid base64") from exc
    if not SECRET_MIN_BYTES <= len(key) <= SECRET_MAX_BYTES:
        raise ValueError(f"signing key must be {SECRET_MIN_BYTES}-{SECRET_MAX_BYTES} bytes")
    return key


def sign(secret: str | list[str], msg_id: str, timestamp: int, body: bytes) -> str:
    """The ``webhook-signature`` header value for one request. Several
    secrets (a rotation window) give space-separated signatures, one per key,
    as Standard Webhooks specifies."""
    signed = msg_id.encode("utf-8") + b"." + str(timestamp).encode("ascii") + b"." + body
    out = []
    for s in [secret] if isinstance(secret, str) else secret:
        digest = hmac.new(decode_secret(s), signed, hashlib.sha256).digest()
        out.append("v1," + base64.b64encode(digest).decode("ascii"))
    return " ".join(out)


def serialize(payload: dict) -> bytes:
    """The exact bytes we sign and send (compact, UTF-8, key order kept)."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


# --- callback URL guard -------------------------------------------------------


def check_callback_url(url: str) -> tuple[str, str]:
    """Static checks on a callback URL → ``(hostname, path_and_query)``.

    https only, default port only (an explicit ``:443`` is fine), no userinfo,
    no fragment-only trickery. DNS is checked separately (``resolve_public``),
    at connection time."""
    if not isinstance(url, str) or not url or len(url) > CALLBACK_URL_MAX_CHARS:
        raise CallbackRefused("invalid_url", "callback URL is missing or too long")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise CallbackRefused("invalid_url", "callback URL does not parse") from exc
    if parts.scheme != "https":
        raise CallbackRefused("insecure_url", "callback URL must use https")
    if parts.username is not None or parts.password is not None:
        raise CallbackRefused("invalid_url", "callback URL must not carry credentials")
    if port not in (None, 443):
        raise CallbackRefused("invalid_url", "callback URL must use the default https port")
    host = (parts.hostname or "").rstrip(".").lower()
    try:
        # An internationalised name in its ASCII (punycode) form: that is what
        # DNS, the Host header and TLS SNI all carry.
        host = host.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise CallbackRefused("invalid_url", "callback host is not a valid hostname") from exc
    if not host or host == "localhost" or host.endswith(".localhost"):
        raise CallbackRefused("blocked_address", "callback host is not public")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        # A receiver with a real certificate has a name; and an address is
        # no unit to cap by (an IPv6 /64 alone is 2^64 "different" hosts).
        raise CallbackRefused("invalid_url", "callback URL must name a host, not an IP address")
    target = parts.path or "/"
    if parts.query:
        target += "?" + parts.query
    return host, target


# Second-level labels under a two-letter country TLD that are public
# suffixes in practice (example.co.uk, example.com.au): the site is then the
# last THREE labels. A heuristic, not the Public Suffix List — enough to stop
# free subdomains of one domain counting as different sites.
_SECOND_LEVEL = frozenset({"co", "com", "net", "org", "gov", "edu", "ac", "or", "ne", "go", "id"})


def callback_site(host: str) -> str:
    """The registrable domain a callback host belongs to, roughly
    (``a.b.receiver.example.com`` → ``example.com``). Capacity and delivery
    concurrency are shared per site, so subdomains of one domain don't
    multiply anyone's allowance."""
    labels = host.lower().rstrip(".").split(".")
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in _SECOND_LEVEL:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


async def _getaddrinfo(host: str) -> list[str]:
    """Every address ``host`` resolves to (tests replace this)."""
    infos = await asyncio.get_running_loop().getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


# IPv6 ranges that embed an IPv4 address ``ipaddress`` would otherwise call
# global: IPv4-compatible (::a.b.c.d), IPv4-translated (::ffff:0:a.b.c.d) and
# NAT64 (64:ff9b::/96, 64:ff9b:1::/48). Nothing legitimate calls back from
# them, and the embedded address is unchecked — refuse outright.
_EMBEDDED_V4 = tuple(ipaddress.ip_network(n) for n in (
    "::/96", "::ffff:0:0:0/96", "64:ff9b::/96", "64:ff9b:1::/48",
))


def _is_public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif any(ip in net for net in _EMBEDDED_V4):
            return False
        elif ip.is_site_local:  # fec0::/10, deprecated but still routed inside some networks
            return False
    return ip.is_global and not ip.is_multicast


async def resolve_public(host: str) -> str:
    """Resolve ``host`` and return one address to connect to — only when
    EVERY address it resolves to is globally routable (a name that maps to
    both a public and a private address is refused, not filtered: picking the
    public one would still hand the attacker a rebinding coin-flip)."""
    return (await resolve_public_all(host))[0]


async def resolve_public_all(host: str) -> list[str]:
    """Every address ``host`` resolves to, IPv4 first, under the same rule as
    ``resolve_public`` — the order ``post_signed`` tries them in, so a name
    with a dead A record and a working AAAA still gets its POST."""
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if not _is_public(literal):
            raise CallbackRefused("blocked_address", "callback address is not public")
        return [str(literal)]
    try:
        resolved = await asyncio.wait_for(_getaddrinfo(host), timeout=TIMEOUT_S)
    except (OSError, asyncio.TimeoutError) as exc:
        raise CallbackRefused("dns_failure", "callback host does not resolve") from exc
    addrs = []
    for raw in resolved:
        ip = ipaddress.ip_address(raw.split("%", 1)[0])
        if not _is_public(ip):
            raise CallbackRefused("blocked_address", "callback host resolves to a non-public address")
        addrs.append(ip)
    if not addrs:
        raise CallbackRefused("dns_failure", "callback host does not resolve")
    # Prefer IPv4: the droplet's IPv6 egress isn't guaranteed.
    addrs.sort(key=lambda a: a.version)
    return list(dict.fromkeys(str(a) for a in addrs))


# --- reading what another server answers --------------------------------------


async def read_capped(response: httpx.Response, cap: int) -> bytes:
    """At most ``cap`` bytes of a streamed ``response``'s body, uncompressed.

    httpx's ``aiter_bytes`` uncompresses each chunk whole before a caller can
    count it, and a compressed chunk can hold a thousand times its size, or far
    more when it is compressed twice. So a compressed body is opened here, only
    as far as ``cap``, and what arrives is counted too: a body can go on after
    its compressed part has ended, or open to nothing. gzip and deflate are
    read, one layer of them; two raise ``ValueError``. A name we don't read is
    passed over, so ask for no others in ``Accept-Encoding``."""
    header = response.headers.get("content-encoding", "")
    packed = [c for c in map(str.strip, header.lower().split(",")) if c in ("gzip", "x-gzip", "deflate")]
    if len(packed) > 1:
        raise ValueError("the body is compressed more than once")
    opener = zlib.decompressobj(zlib.MAX_WBITS | 32) if packed else None  # either header
    body, arrived = bytearray(), 0
    # Raw whenever an encoding is named: httpx opens the ones it knows.
    async for chunk in response.aiter_raw() if header else response.aiter_bytes():
        arrived += len(chunk)
        try:
            body += opener.decompress(chunk, cap - len(body)) if opener else chunk
        except zlib.error as exc:
            raise ValueError("the body is not what its encoding says") from exc
        if len(body) >= cap or arrived >= 2 * cap or (opener and opener.eof):
            break
    return bytes(body[:cap])


# --- delivery -----------------------------------------------------------------


@dataclass(frozen=True)
class DeliveryResult:
    status: int | None   # HTTP status, None when no response came back
    body: bytes          # at most RESPONSE_MAX_BYTES of it
    error: str = ""      # short tag when status is None ("timeout", "connect", ...)

    @property
    def ok(self) -> bool:
        return self.status is not None and 200 <= self.status < 300


# --- httpx's own request line -----------------------------------------------------
#
# httpx logs every request at INFO with its full URL, and the web process logs
# at INFO into a journal kept for a year (repo-root deploy/journald). For a
# delivery that line held the callback's path and query and the receiver's
# full IP address:
#
#   HTTP Request: POST https://203.0.113.7/v1/events/…/hook?sub=… "HTTP/1.1 200 OK"
#
# /privacy says the address ChatGPT gives us is deleted when the notification
# expires or is cancelled, and that the application log never holds a full IP
# address. Our own lines keep to that (a hash of the subscription in
# mcp_events, the host name below); the library's line did not (/check-legal,
# 2026-11-20). So httpx's request line is dropped while ``post_signed`` is
# sending, and only then: every other httpx line in the journal (Mailgun
# sends, the Tor list) is untouched. The dispatcher's "delivered N, failed N"
# line and the failure lines here are the record of a delivery.
_delivering: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "webhook_delivering", default=False
)


class _DropDeliveryRequestLine(logging.Filter):
    """Drops httpx's INFO (and DEBUG) records logged inside ``post_signed``.
    A warning or an error still passes."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (_delivering.get() and record.levelno <= logging.INFO)


def _keep_callback_urls_out_of_the_log() -> None:
    """Put one ``_DropDeliveryRequestLine`` on the ``httpx`` logger
    (idempotent). On import, so no delivery can be made before it is on."""
    target = logging.getLogger("httpx")
    if not any(isinstance(f, _DropDeliveryRequestLine) for f in target.filters):
        target.addFilter(_DropDeliveryRequestLine())


_keep_callback_urls_out_of_the_log()


def _pinned_url(url: str, address: str) -> httpx.URL:
    """``url`` with a checked address in place of the name: the same path and
    query bytes.

    ``check_callback_url`` parses with ``urlsplit``, and httpx is stricter (a
    control character, a lone surrogate, a host its IDNA rules refuse). What
    httpx won't build is a refusal like any other, and ``from None`` leaves
    its message out: an error escaping ``post_signed`` is logged with its
    traceback (the dispatcher's "delivery raised" line, the MCP SDK's handler
    on a subscribe), and what a library quotes in a message is its choice,
    not ours."""
    try:
        return httpx.URL(url).copy_with(host=address)
    except (httpx.InvalidURL, ValueError):
        raise CallbackRefused("invalid_url", "callback URL does not parse") from None


# Injectable for tests: the transport the pinned client is built on.
_transport_factory = None


def set_transport_factory(factory) -> None:
    """Tests: route every delivery through ``factory()`` (an httpx transport)
    instead of the network. ``None`` restores the real one."""
    global _transport_factory
    _transport_factory = factory


async def post_signed(
    url: str,
    payload: dict,
    *,
    secret: str | list[str],
    msg_id: str,
    extra_headers: dict[str, str] | None = None,
) -> DeliveryResult:
    """POST ``payload`` to ``url``, Standard-Webhooks-signed, through the
    callback guard. Raises ``CallbackRefused`` when the URL fails the guard;
    a network failure or non-2xx comes back as a ``DeliveryResult``."""
    host, _ = check_callback_url(url)
    body = serialize(payload)
    if len(body) > BODY_MAX_BYTES:
        raise ValueError("webhook body exceeds 256 KiB")
    transport = _transport_factory() if _transport_factory else None
    # From here to the ``finally``, httpx's request line (the callback URL on
    # a pinned IP) is dropped: see _DropDeliveryRequestLine.
    sending = _delivering.set(True)
    try:
        # The resolution is inside the wall clock too: outside it, a slow
        # resolver (up to TIMEOUT_S) stretched the "20 s overall" bound to
        # ~30 s for a challenge the subscriber's request waits on, and for
        # every delivery in a pass (2026-11-07 audit, OPS-9). A refusal or a
        # resolver timeout still raises CallbackRefused from in here.
        async with asyncio.timeout(TOTAL_TIMEOUT_S):
            addresses = await resolve_public_all(host)
            # Built before anything is sent: a URL httpx refuses is refused here.
            targets = [_pinned_url(url, address) for address in addresses]
            timestamp = int(time.time())
            headers = {
                "Host": host,
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
                "Accept-Encoding": "identity",
                "webhook-id": msg_id,
                "webhook-timestamp": str(timestamp),
                "webhook-signature": sign(secret, msg_id, timestamp, body),
                **(extra_headers or {}),
            }
            async with httpx.AsyncClient(
                # trust_env=False: an HTTPS_PROXY in the environment would
                # turn the pinned connection into a CONNECT through the proxy,
                # which resolves the name itself — undoing the address check.
                transport=transport, timeout=TIMEOUT_S, follow_redirects=False,
                trust_env=False,
            ) as client:
                for i, target in enumerate(targets):
                    request = client.build_request(
                        "POST", target, content=body,
                        headers=headers, extensions={"sni_hostname": host},
                    )
                    try:
                        response = await client.send(request, stream=True)
                        break
                    except (httpx.ConnectError, httpx.ConnectTimeout):
                        # Nothing reached the receiver: the next checked address
                        # (still inside the one wall-clock bound) may answer.
                        if i == len(targets) - 1:
                            raise
                try:
                    try:
                        answer = await read_capped(response, RESPONSE_MAX_BYTES)
                    except ValueError:  # unreadable: the status still stands
                        answer = b""
                    return DeliveryResult(response.status_code, answer)
                finally:
                    await response.aclose()
    except (httpx.TimeoutException, TimeoutError):
        return DeliveryResult(None, b"", "timeout")
    except httpx.HTTPError as exc:
        logger.info("Webhook POST to %s failed: %s", host, type(exc).__name__)
        return DeliveryResult(None, b"", "connect")
    finally:
        _delivering.reset(sending)
