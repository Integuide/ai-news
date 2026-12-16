"""No ai_news (or shared-package) logger call passes an address or IP unmasked.

App logs go to journald, which the droplets keep for a year
(mono-root ``deploy/journald/integuide.conf``). A log line can't be deleted
when someone asks us to delete their data, and the read-only ``monitor``
account and the weekly log-check jobs read the journal. So every address
goes through ``integuide.privacy.mask_email`` and every client IP through
``mask_ip`` before it reaches a logger, so the journal never holds either in
full.
The scanner is shared (``integuide.privacy.unmasked_log_calls``); By Your
Hand runs it over its own code too.
"""

from __future__ import annotations

from pathlib import Path

from integuide.privacy import unmasked_log_calls

AI_NEWS = Path(__file__).resolve().parents[1]
MONO = AI_NEWS.parent
SCANNED = [
    AI_NEWS / "ai_news",
    AI_NEWS / "server",
    AI_NEWS / "scripts",
    MONO / "packages" / "shared" / "integuide",
]


def test_no_log_call_passes_an_unmasked_address_or_ip():
    assert all(root.is_dir() for root in SCANNED), "a scanned directory moved"
    offences = unmasked_log_calls(SCANNED, relative_to=MONO)
    assert not offences, (
        "Wrap these in integuide.privacy.mask_email / mask_ip:\n" + "\n".join(offences)
    )


def test_holding_a_mailgun_client_means_httpx_request_lines_are_masked():
    """httpx logs every request URL at INFO and the web process leaves it on
    (its Mailgun and Tor-list lines are useful). Mailgun's unsuppress call,
    made on a confirm-to-return, names the address in the URL path, so that
    line carried a subscriber's full address into the journal (check-logs
    2026-11-13). The shared client module installs the masking filter when it
    is imported, and every caller here imports it the way this test does, so
    no request of ours can be logged before the filter is on. The shared
    package's own tests run the real client and read the line."""
    import logging

    from integuide.email import MailgunClient  # noqa: F401  (the import is under test)
    from integuide.privacy import MaskAddressesFilter

    filters = logging.getLogger("httpx").filters
    assert any(isinstance(f, MaskAddressesFilter) for f in filters)
