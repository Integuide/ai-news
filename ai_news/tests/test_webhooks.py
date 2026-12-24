"""Outbound signed webhooks (ai_news/webhooks.py): Standard Webhooks signing
and the hostile-callback guard every MCP Events POST goes through."""

import base64
import hashlib
import hmac
import json
import tracemalloc
import zlib

import httpx
import pytest

from ai_news import webhooks

SECRET = "whsec_" + base64.b64encode(b"k" * 32).decode()


def _verify(secret: str, msg_id: str, ts: str, body: bytes, header: str) -> bool:
    """An independent Standard Webhooks verifier (the receiver's side)."""
    key = base64.b64decode(secret.removeprefix("whsec_"))
    want = base64.b64encode(
        hmac.new(key, f"{msg_id}.{ts}.".encode() + body, hashlib.sha256).digest()
    ).decode()
    return any(sig == f"v1,{want}" for sig in header.split(" "))


# --- signing --------------------------------------------------------------------


def test_sign_matches_the_standard_webhooks_reference_vector():
    # The svix / standard-webhooks libraries' own test vector.
    sig = webhooks.sign(
        "whsec_MfKQ9r8GKYqrTwjUPD8ILPZIo2LaLaSw", "msg_p5jXN8AQM9LWM0D4loKWxJek",
        1614265330, b'{"test": 2432232314}',
    )
    assert sig == "v1,g0hM9SsE+OTPJTGt/tmIKtSyZlE3uFJELVlNIOLJ1OE="


def test_sign_with_a_rotation_pair_gives_one_signature_per_key():
    other = "whsec_" + base64.b64encode(b"o" * 32).decode()
    header = webhooks.sign([SECRET, other], "evt_1", 1700000000, b"{}")
    parts = header.split(" ")
    assert len(parts) == 2
    assert _verify(SECRET, "evt_1", "1700000000", b"{}", parts[0])
    assert _verify(other, "evt_1", "1700000000", b"{}", parts[1])


@pytest.mark.parametrize("secret", [
    "abc",                                                    # no prefix
    "whsec_not base64!",                                      # not base64
    "whsec_" + base64.b64encode(b"x" * 16).decode(),          # key too short
    "whsec_" + base64.b64encode(b"x" * 65).decode(),          # key too long
    None,
])
def test_decode_secret_refuses_unusable_secrets(secret):
    with pytest.raises(ValueError):
        webhooks.decode_secret(secret)


def test_decode_secret_accepts_the_spec_range():
    for n in (24, 64):
        assert len(webhooks.decode_secret("whsec_" + base64.b64encode(b"x" * n).decode())) == n


# --- the callback guard -------------------------------------------------------------


@pytest.mark.parametrize("url,reason", [
    ("http://hooks.example.com/cb", "insecure_url"),
    ("https://hooks.example.com:8443/cb", "invalid_url"),
    ("https://user:pw@hooks.example.com/cb", "invalid_url"),
    ("https://localhost/cb", "blocked_address"),
    ("https://app.localhost/cb", "blocked_address"),
    ("", "invalid_url"),
    ("https://hooks.example.com/" + "a" * 3000, "invalid_url"),
    ("ftp://hooks.example.com/cb", "insecure_url"),
    ("https://93.184.216.34/cb", "invalid_url"),       # an address, not a name
    ("https://[2606:4700::1]/cb", "invalid_url"),
])
def test_check_callback_url_refusals(url, reason):
    with pytest.raises(webhooks.CallbackRefused) as exc:
        webhooks.check_callback_url(url)
    assert exc.value.reason == reason


def test_check_callback_url_keeps_path_and_query():
    assert webhooks.check_callback_url("https://Hooks.Example.com:443/a/b?x=1") == (
        "hooks.example.com", "/a/b?x=1",
    )


@pytest.mark.parametrize("ip", [
    "127.0.0.1", "10.1.2.3", "172.16.0.5", "192.168.1.1", "169.254.169.254",
    "100.64.0.1", "0.0.0.0", "::1", "fd00::1", "::ffff:127.0.0.1", "224.0.0.1",
    # IPv6 forms that embed an IPv4 address ipaddress calls global:
    "::127.0.0.1", "::ffff:0:7f00:1", "64:ff9b::7f00:1", "64:ff9b:1::a00:1",
    # The deprecated IPv6 site-local range, which ipaddress also calls global:
    "fec0::1",
])
async def test_resolve_public_refuses_non_public_literals(ip):
    with pytest.raises(webhooks.CallbackRefused) as exc:
        await webhooks.resolve_public(ip)
    assert exc.value.reason == "blocked_address"


async def test_resolve_public_refuses_a_name_with_any_private_address(public_dns):
    # Picking the public one would leave a rebinding coin-flip: refuse outright.
    public_dns["mixed.example.com"] = ["93.184.216.34", "10.0.0.7"]
    with pytest.raises(webhooks.CallbackRefused) as exc:
        await webhooks.resolve_public("mixed.example.com")
    assert exc.value.reason == "blocked_address"


async def test_resolve_public_prefers_ipv4(public_dns):
    public_dns["dual.example.com"] = ["2606:4700::6810:84e5", "93.184.216.34"]
    assert await webhooks.resolve_public("dual.example.com") == "93.184.216.34"


async def test_resolve_public_all_lists_every_address_ipv4_first(public_dns):
    public_dns["dual.example.com"] = ["2606:4700::6810:84e5", "93.184.216.34", "93.184.216.34"]
    assert await webhooks.resolve_public_all("dual.example.com") == [
        "93.184.216.34", "2606:4700::6810:84e5",
    ]


async def test_resolve_public_reports_dns_failure(monkeypatch):
    async def boom(host):
        raise OSError("no such host")

    monkeypatch.setattr(webhooks, "_getaddrinfo", boom)
    with pytest.raises(webhooks.CallbackRefused) as exc:
        await webhooks.resolve_public("nowhere.example.com")
    assert exc.value.reason == "dns_failure"


# --- delivery ---------------------------------------------------------------------------


async def test_post_signed_connects_to_the_checked_address_under_the_real_name(public_dns, webhook_capture):
    result = await webhooks.post_signed(
        "https://hooks.example.com/cb/123?t=9", {"hello": "wörld"},
        secret=SECRET, msg_id="evt_abc", extra_headers={"X-MCP-Subscription-Id": "sub_1"},
    )
    assert result.ok and result.status == 200
    req = webhook_capture.requests[0]
    # The socket goes to the address we validated, never re-resolved…
    assert req.url.host == "93.184.216.34"
    assert req.url.path == "/cb/123" and req.url.query == b"t=9"
    # …while HTTP and TLS still see the subscriber's hostname.
    assert req.headers["host"] == "hooks.example.com"
    assert req.extensions["sni_hostname"] == "hooks.example.com"
    assert req.headers["webhook-id"] == "evt_abc"
    assert req.headers["x-mcp-subscription-id"] == "sub_1"
    # The exact bytes sent are the bytes signed.
    assert _verify(SECRET, "evt_abc", req.headers["webhook-timestamp"], req.content,
                   req.headers["webhook-signature"])
    assert json.loads(req.content) == {"hello": "wörld"}


async def test_an_ipv6_only_receiver_is_pinned_the_same_way(public_dns, webhook_capture):
    public_dns["v6.example.com"] = ["2606:4700::6810:84e5"]
    result = await webhooks.post_signed("https://v6.example.com/cb?t=9", {}, secret=SECRET, msg_id="m")
    assert result.ok
    req = webhook_capture.requests[0]
    assert req.url.host == "2606:4700::6810:84e5"
    assert req.url.raw_path == b"/cb?t=9"
    assert req.headers["host"] == "v6.example.com"
    assert req.extensions["sni_hostname"] == "v6.example.com"


async def test_a_dead_address_falls_through_to_the_next_checked_one(public_dns, webhook_capture):
    public_dns["dual.example.com"] = ["2606:4700::6810:84e5", "93.184.216.34"]

    def v4_dead(req):
        if req.url.host == "93.184.216.34":
            raise httpx.ConnectError("unreachable", request=req)
        return httpx.Response(200)

    webhook_capture.respond = v4_dead
    result = await webhooks.post_signed("https://dual.example.com/cb", {}, secret=SECRET, msg_id="m")
    assert result.ok
    assert [r.url.host for r in webhook_capture.requests] == ["93.184.216.34", "2606:4700::6810:84e5"]
    assert all(r.headers["host"] == "dual.example.com" for r in webhook_capture.requests)


async def test_a_response_is_never_retried_on_another_address(public_dns, webhook_capture):
    # Only a failed connect falls through: once the receiver answered (or
    # might have received the body), a second POST would be a duplicate.
    public_dns["dual.example.com"] = ["2606:4700::6810:84e5", "93.184.216.34"]

    def slow(req):
        raise httpx.ReadTimeout("slow", request=req)

    webhook_capture.respond = slow
    result = await webhooks.post_signed("https://dual.example.com/cb", {}, secret=SECRET, msg_id="m")
    assert result.error == "timeout"
    assert len(webhook_capture.requests) == 1


async def test_every_address_dead_reports_connect(public_dns, webhook_capture):
    public_dns["dual.example.com"] = ["2606:4700::6810:84e5", "93.184.216.34"]

    def dead(req):
        raise httpx.ConnectError("unreachable", request=req)

    webhook_capture.respond = dead
    result = await webhooks.post_signed("https://dual.example.com/cb", {}, secret=SECRET, msg_id="m")
    assert result.status is None and result.error == "connect"
    assert len(webhook_capture.requests) == 2


async def test_post_signed_never_follows_a_redirect(public_dns, webhook_capture):
    webhook_capture.respond = lambda req: httpx.Response(302, headers={"location": "http://127.0.0.1/"})
    result = await webhooks.post_signed("https://hooks.example.com/cb", {}, secret=SECRET, msg_id="m")
    assert result.status == 302 and not result.ok
    assert len(webhook_capture.requests) == 1


async def test_post_signed_reads_a_bounded_response(public_dns, webhook_capture):
    webhook_capture.respond = lambda req: httpx.Response(200, content=b"x" * (webhooks.RESPONSE_MAX_BYTES * 4))
    result = await webhooks.post_signed("https://hooks.example.com/cb", {}, secret=SECRET, msg_id="m")
    assert len(result.body) == webhooks.RESPONSE_MAX_BYTES


def _gz(data: bytes) -> bytes:
    c = zlib.compressobj(9, zlib.DEFLATED, 31)
    return c.compress(data) + c.flush()


class _Sent(httpx.AsyncByteStream):
    """A body as it comes off the wire: httpx hasn't opened it yet."""

    def __init__(self, body: bytes):
        self.body, self.sent = body, 0

    async def __aiter__(self):
        for i in range(0, len(self.body), 4096):
            self.sent += 4096
            yield self.body[i:i + 4096]


_LONG = b"x" * (32 << 20)


@pytest.mark.parametrize("coding,sent,read", [
    ("", b"plain", b"plain"),
    ("gzip", _gz(b"opened"), b"opened"),
    ("deflate", zlib.compress(b"opened"), b"opened"),
    ("GZIP", _gz(b"y" * 70_000), b"y" * webhooks.RESPONSE_MAX_BYTES),
    ("gzip", _gz(_LONG), b"x" * webhooks.RESPONSE_MAX_BYTES),
    ("gzip", _gz(b"opened") + _LONG, b"opened"),
    ("gzip", _gz(b"")[:10] + b"\0\0\0\xff\xff" * 1_000_000, b""),
    ("identity,\tx-gzip,", _gz(b"opened"), b"opened"),
    ("br", b"as it came", b"as it came"),
    # Unread, and the status still stands.
    ("gzip, gzip", _gz(_gz(_LONG)), b""),
    ("gzip", b"not gzip at all", b""),
], ids=["plain", "gzip", "deflate", "gzip over the cap", "32 MB in gzip", "32 MB after the gzip",
        "gzip that opens to nothing", "one layer among other names", "an encoding we don't read",
        "32 MB in gzip twice", "not what it says"])
async def test_an_answer_is_opened_only_as_far_as_the_cap(
        public_dns, webhook_capture, coding, sent, read):
    """However it is compressed, an answer costs memory in step with the cap,
    and is left once it can't add to what is read."""
    stream = _Sent(sent)
    webhook_capture.respond = lambda req: httpx.Response(
        200, headers={"content-encoding": coding}, stream=stream)
    tracemalloc.start()
    try:
        result = await webhooks.post_signed("https://hooks.example.com/cb", {}, secret=SECRET, msg_id="m")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result.ok and result.body == read
    assert peak < 4 << 20
    assert stream.sent <= 2 * webhooks.RESPONSE_MAX_BYTES
    if sent.endswith(_LONG):
        assert stream.sent == 4096  # left where the gzip ended


async def test_post_signed_reports_a_timeout(public_dns, webhook_capture):
    def slow(req):
        raise httpx.ReadTimeout("slow", request=req)

    webhook_capture.respond = slow
    result = await webhooks.post_signed("https://hooks.example.com/cb", {}, secret=SECRET, msg_id="m")
    assert result.status is None and result.error == "timeout"


async def test_post_signed_refuses_before_connecting(public_dns, webhook_capture):
    public_dns["internal.example.com"] = ["10.0.0.7"]
    with pytest.raises(webhooks.CallbackRefused):
        await webhooks.post_signed("https://internal.example.com/cb", {}, secret=SECRET, msg_id="m")
    assert webhook_capture.requests == []


async def test_post_signed_refuses_an_oversized_body(public_dns, webhook_capture):
    with pytest.raises(ValueError):
        await webhooks.post_signed(
            "https://hooks.example.com/cb", {"x": "y" * webhooks.BODY_MAX_BYTES},
            secret=SECRET, msg_id="m",
        )
    assert webhook_capture.requests == []


async def test_an_internationalised_host_is_sent_in_its_ascii_form(public_dns, webhook_capture):
    result = await webhooks.post_signed("https://bücher.example/cb%2Fx?q=%C3%A9", {}, secret=SECRET, msg_id="m")
    assert result.ok
    req = webhook_capture.requests[0]
    assert req.headers["host"] == "xn--bcher-kva.example"
    assert req.extensions["sni_hostname"] == "xn--bcher-kva.example"
    # The path and query bytes are the subscriber's, untouched.
    assert req.url.raw_path == b"/cb%2Fx?q=%C3%A9"


async def test_a_trickling_receiver_hits_the_total_deadline(public_dns, webhook_capture, monkeypatch):
    """httpx's timeout is per read: a byte every few seconds never trips it.
    The wall-clock bound does."""
    import asyncio
    import time

    class Trickle(httpx.AsyncByteStream):
        async def __aiter__(self):
            while True:
                yield b"x"
                await asyncio.sleep(0.05)

    monkeypatch.setattr(webhooks, "TOTAL_TIMEOUT_S", 0.3)
    webhook_capture.respond = lambda req: httpx.Response(200, stream=Trickle())
    started = time.monotonic()
    result = await webhooks.post_signed("https://hooks.example.com/cb", {}, secret=SECRET, msg_id="m")
    assert result.status is None and result.error == "timeout"
    assert time.monotonic() - started < 2


async def test_the_total_deadline_includes_the_dns_lookup(public_dns, webhook_capture, monkeypatch):
    """OPS-9 (2026-11-07 audit): the resolution ran before the wall clock
    started, so a slow resolver stretched "20 s overall" to ~30 s. A lookup
    and a reply that each fit the budget alone must not fit it together."""
    import asyncio

    async def slow_dns(host):
        await asyncio.sleep(0.2)
        return ["93.184.216.34"]

    class Slow(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(4):
                await asyncio.sleep(0.05)
                yield b"x"

    monkeypatch.setattr(webhooks, "_getaddrinfo", slow_dns)
    monkeypatch.setattr(webhooks, "TOTAL_TIMEOUT_S", 0.3)
    webhook_capture.respond = lambda req: httpx.Response(200, stream=Slow())
    result = await webhooks.post_signed("https://hooks.example.com/cb", {}, secret=SECRET, msg_id="m")
    assert result.status is None and result.error == "timeout"


async def test_a_dns_failure_inside_the_deadline_is_still_a_refusal(monkeypatch, webhook_capture):
    async def boom(host):
        raise OSError("no such host")

    monkeypatch.setattr(webhooks, "_getaddrinfo", boom)
    with pytest.raises(webhooks.CallbackRefused) as exc:
        await webhooks.post_signed("https://nowhere.example.com/cb", {}, secret=SECRET, msg_id="m")
    assert exc.value.reason == "dns_failure"
    assert webhook_capture.requests == []


def test_the_client_ignores_environment_proxies(monkeypatch):
    """An HTTPS_PROXY would turn the pinned connection into a CONNECT the
    proxy resolves itself — undoing the address check."""
    import inspect

    assert "trust_env=False" in inspect.getsource(webhooks.post_signed)


# --- httpx's request line stays out of the journal ---------------------------------


def _httpx_request_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "httpx"]


async def test_a_delivery_leaves_no_httpx_request_line(public_dns, webhook_capture, caplog):
    """httpx logs each request's URL at INFO, and the web process logs at INFO
    into a journal kept a year. For a delivery that line held the callback's
    path and query on the pinned IP, long after /privacy says the notification
    is deleted (/check-legal, 2026-11-20)."""
    import logging

    caplog.set_level(logging.INFO, logger="httpx")
    result = await webhooks.post_signed(
        "https://hooks.example.com/cb/usr_8f3a2c?sub=abc123", {}, secret=SECRET, msg_id="m",
    )
    assert result.ok and len(webhook_capture.requests) == 1  # the request was made
    assert _httpx_request_lines(caplog) == []
    for needle in ("usr_8f3a2c", "abc123", "93.184.216.34"):
        assert needle not in caplog.text


async def test_httpx_request_lines_outside_a_delivery_are_kept(public_dns, webhook_capture, caplog):
    """Only a delivery's line is dropped: the Mailgun and Tor-list lines in the
    web journal are useful. Checked after a delivery that succeeded and one
    that was refused, so the flag cannot stay set."""
    import logging

    caplog.set_level(logging.INFO, logger="httpx")
    await webhooks.post_signed("https://hooks.example.com/cb", {}, secret=SECRET, msg_id="m")
    with pytest.raises(webhooks.CallbackRefused):
        await webhooks.post_signed("http://hooks.example.com/cb", {}, secret=SECRET, msg_id="m")
    assert webhooks._delivering.get() is False

    transport = httpx.MockTransport(lambda request: httpx.Response(200))
    async with httpx.AsyncClient(transport=transport) as client:
        await client.post("https://api.example.net/v3/messages")
    assert _httpx_request_lines(caplog) == [
        'HTTP Request: POST https://api.example.net/v3/messages "HTTP/1.1 200 OK"'
    ]


def test_the_delivery_filter_is_on_the_httpx_logger_once():
    import logging

    webhooks._keep_callback_urls_out_of_the_log()  # a second call adds nothing
    filters = [
        f for f in logging.getLogger("httpx").filters
        if isinstance(f, webhooks._DropDeliveryRequestLine)
    ]
    assert len(filters) == 1


@pytest.mark.parametrize("url", [
    "https://hooks.example.com/cb/usr_8f3a2c\x01?sub=abc123",    # a control character
    "https://hooks.example.com/cb/usr_8f3a2c?sub=abc123\ud800",  # a lone surrogate
    " https://hooks.example.com/cb/usr_8f3a2c?sub=abc123",       # urlsplit strips it, httpx doesn't
    "https://hooks\u200d.example.com/cb/usr_8f3a2c?sub=abc123",  # a host httpx's IDNA rules refuse
])
async def test_a_url_httpx_will_not_build_is_a_refusal_without_its_text(public_dns, webhook_capture, url):
    """``check_callback_url`` (urlsplit) passes these and httpx refuses them.
    That used to escape ``post_signed`` as httpx's own error, which a caller
    logs with its traceback: the text in it was httpx's choice. Now it is a
    refusal that carries nothing of the URL, the library's message included."""
    import traceback

    webhooks.check_callback_url(url)  # the static check alone lets it through
    with pytest.raises(webhooks.CallbackRefused) as exc:
        await webhooks.post_signed(url, {}, secret=SECRET, msg_id="m")
    assert exc.value.reason == "invalid_url"
    assert webhook_capture.requests == []
    assert webhooks._delivering.get() is False
    # What ``logger.exception`` would write: our message, and no chained
    # library error under it.
    assert str(exc.value) == "callback URL does not parse"
    logged = "".join(traceback.format_exception(exc.value))
    assert "InvalidURL" not in logged and "UnicodeEncodeError" not in logged
