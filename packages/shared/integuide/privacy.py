"""Masking for log lines: never write a full email address or IP to a log.

App logs (journald) on the droplets are kept for a year
(``deploy/journald/integuide.conf``), can't be deleted line by line when
someone asks us to delete their data, and are readable by the read-only
``monitor`` account and the weekly log-check jobs. So a log line names a
person only in masked form: enough to tell lines apart while debugging, not
enough to say who it was. When a delivery needs chasing, Mailgun's own logs
hold the full address, found by the message id we log next to it.

``unmasked_log_calls`` below is the guard: ai_news's and By Your Hand's
tests fail on a logger call that passes an address- or IP-shaped variable
without one of these. It works on variable names, so it can't promise that
no log line ever holds an address (exception text, say), only that the
obvious way in is closed. These masks are pseudonymous, not anonymous: a
masked address on a one-person domain still points at that person.

The guard reads OUR logger calls. A library's own log line is the other way
in: httpx logs every request's URL at INFO, and Mailgun's unsuppress call
carries the address in the URL path (ai_news check-logs, 2026-11-13: one
subscriber's address, twice, in the web journal). ``mask_addresses_in_logger``
puts ``MaskAddressesFilter`` on such a logger; ``integuide.email.client``
installs it on ``httpx`` when it is imported.
"""

from __future__ import annotations

import ast
import ipaddress
import logging
import re
import unicodedata
from pathlib import Path


def mask_email(address: object) -> str:
    """``jane.doe@example.com`` -> ``j***@example.com``.

    The domain stays (it's what deliverability problems turn on); the local
    part keeps one character. Anything without an ``@`` is masked whole.
    """
    if not address:
        return "<none>"
    local, at, domain = str(address).strip().partition("@")
    if not at:
        return "***"
    if len(local) <= 1:
        return f"*@{domain}"
    return f"{local[0]}***@{domain}"


def mask_ip(ip: object) -> str:
    """The network, not the host: an IPv4 address becomes its /24 and an
    IPv6 address its /48. Unparseable input becomes ``?``.

    A /24 is also the unit the signup risk gate judges, so a masked line
    still says which network tripped a trap. IPv6 is cut to /48, not the
    gate's /64, because a /64 is usually a single household.
    """
    try:
        addr = ipaddress.ip_address(str(ip).strip())
    except ValueError:
        return "?"
    bits = 24 if addr.version == 4 else 48
    return str(ipaddress.ip_network(f"{addr}/{bits}", strict=False))


# --- A library's own log lines ----------------------------------------------

# An address inside running text or a URL: ``local@domain``, or the
# percent-encoded ``local%40domain`` a URL path or query carries. The local
# part's characters are the ones ``integuide.email.validators`` accepts
# (apostrophe included: ``o'hara@…``) plus ``%``, since in a URL the local
# part is itself percent-encoded (``%2B``, ``%27``); the regex backtracks from
# the end of that run to the ``@`` / ``%40``. A legal character outside the
# class (``!``, ``#``, ``/``: URL punctuation, and none our validator takes)
# only moves where the mask starts: what follows it is still masked.
#
# Two compilations of the one pattern, because a plain search is quadratic:
# it retries a run of local-part characters from each of the run's positions,
# and this runs on every httpx request line, some of whose URLs are a
# stranger's (ai_news's MCP Events callback URLs). The leftmost address at or
# after a position starts either AT that position or where a run starts (a
# match from inside a run extends back to the run's start), so
# ``mask_addresses`` tries the position itself, then searches run starts
# only: the same matches as the plain search, each run read at most twice.
#
# Unicode word characters count too (``\w``): our validator takes ASCII only,
# but text we did not compose can hold ``jörg@exämple.de``. A domain is
# labels joined by dots whose last label (the top-level domain) starts with a
# letter, so a version (``react@18.3.1``) or an IP is not an address, while
# ``jane@acme.example.1`` still masks its ``jane@acme.example``.
_LOCAL_CHARS = r"[\w.%+'-]"
_ADDRESS = rf"({_LOCAL_CHARS}+)(?:@|%40)((?:[\w-]+\.)+[^\W\d_][\w-]*)"
_ADDRESS_HERE = re.compile(_ADDRESS)
_ADDRESS_AT_RUN_START = re.compile(rf"(?<!{_LOCAL_CHARS}){_ADDRESS}")


def _mask_found(match: re.Match) -> str:
    # In running text an apostrophe that OPENS the token is almost always a
    # quote mark around the address ('jane@example.com'), not its first
    # character: keep it outside the mask, so the address still shows the one
    # character ``mask_email`` shows.
    local = match.group(1)
    bare = local.lstrip("'") or local
    return local[: len(local) - len(bare)] + mask_email(f"{bare}@{match.group(2)}")


def mask_addresses(text: object) -> str:
    """``text`` with every address-shaped token masked as ``mask_email``
    masks one: ``.../bounces/jane.doe%40example.com`` ->
    ``.../bounces/j***@example.com``. For text we did not compose (a
    library's log line, an exception's message); our own log calls pass the
    address through ``mask_email`` instead."""
    # Composed form first: a decomposed "ö" (o + a combining mark) is not \w.
    text = unicodedata.normalize("NFC", str(text))
    out: list[str] = []
    pos = 0
    while True:
        # Right after one address a second can begin mid-run
        # (``a@x.com%2Cb@y.org``): the one start the run-start search skips.
        found = (_ADDRESS_HERE.match(text, pos) if pos else None) \
            or _ADDRESS_AT_RUN_START.search(text, pos)
        if found is None:
            break
        out.append(text[pos:found.start()])
        out.append(_mask_found(found))
        pos = found.end()
    out.append(text[pos:])
    return "".join(out)


class MaskAddressesFilter(logging.Filter):
    """Rewrites a record whose rendered message holds an address, so no
    handler ever sees the full one. Never drops a record, and leaves a
    record it cannot render to the logging module's own error handling."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            text = record.getMessage()
        except Exception:
            return True
        masked = mask_addresses(text)
        if masked != text:
            record.msg, record.args = masked, None
        return True


def mask_addresses_in_logger(name: str) -> None:
    """Put one ``MaskAddressesFilter`` on the logger called ``name``
    (idempotent). A logger's filters see only the records logged ON it, not
    its children's, so name the logger the library logs to (``httpx``)."""
    target = logging.getLogger(name)
    if not any(isinstance(f, MaskAddressesFilter) for f in target.filters):
        target.addFilter(MaskAddressesFilter())


# --- The guard: logger calls that pass an address or IP unmasked ----------

_ADDRESS_NAME = re.compile(
    r"(^|_)(email|emails|addr|address|addresses|recipient|recipients|to|sender|"
    r"normalized|ip|ips|client_ip)($|_)",
    re.IGNORECASE,
)
_LOG_METHODS = {"debug", "info", "warning", "error", "exception", "critical"}
# Calls whose result no longer identifies anyone.
_SAFE_CALLS = {"mask_email", "mask_ip", "mask_addresses", "len", "bool"}


def _name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def unmasked_names(node: ast.AST) -> list[str]:
    """Address- or IP-shaped variable names (and ``_client_ip(...)`` calls)
    in ``node`` that no masking call wraps. Counting them is fine."""
    if isinstance(node, ast.Call):
        fn = _name(node.func)
        if fn in _SAFE_CALLS:
            return []
        if fn == "_client_ip":
            return ["_client_ip()"]
    name = _name(node)
    if name and _ADDRESS_NAME.search(name):
        return [name]
    found: list[str] = []
    for child in ast.iter_child_nodes(node):
        found += unmasked_names(child)
    return found


def unmasked_log_calls(roots: list[Path], relative_to: Path) -> list[str]:
    """Every ``log*.<level>(...)`` call under ``roots`` whose positional
    arguments carry an address- or IP-shaped variable unmasked, as
    ``path:line: [names]``. Each product's tests assert this is empty.

    A heuristic on variable names: it can't see an address hidden in a
    keyword argument or inside exception text. If it flags something that
    isn't an address, rename the variable rather than widening the rules.
    """
    out = []
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            if ".venv" in path.parts:
                continue
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if not (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in _LOG_METHODS
                    and "log" in (_name(node.func.value) or "").lower()
                ):
                    continue
                names = [n for arg in node.args for n in unmasked_names(arg)]
                if names:
                    rel = path.relative_to(relative_to)
                    out.append(f"{rel}:{node.lineno}: {sorted(set(names))}")
    return out
