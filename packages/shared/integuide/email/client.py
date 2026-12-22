"""Mailgun email client using async httpx."""

import logging
import os

import httpx

from integuide.privacy import mask_addresses, mask_addresses_in_logger, mask_email

logger = logging.getLogger(__name__)

# httpx logs each request's URL at INFO ('HTTP Request: DELETE https://…'),
# and ``delete_suppressions`` below has to put the address in the URL path,
# which is how Mailgun's API names a suppression. Without this filter the
# full address reaches the journal on every confirm-to-return (ai_news
# check-logs, 2026-11-13). Installed here, on import, because this module is
# the one that puts addresses on the wire: every product that can make the
# request has the filter before it does.
mask_addresses_in_logger("httpx")


class MailgunClient:
    """Async Mailgun email client.

    If MAILGUN_API_KEY or MAILGUN_DOMAIN are not set, sending is silently
    skipped (returns None). This lets developers test auth flows locally
    without Mailgun credentials.
    """

    MAILGUN_API_BASE = "https://api.mailgun.net/v3"

    def __init__(self):
        self.api_key = os.environ.get("MAILGUN_API_KEY")
        self.domain = os.environ.get("MAILGUN_DOMAIN")
        self.from_address = os.environ.get(
            "MAILGUN_FROM_ADDRESS",
            f"noreply@{self.domain}" if self.domain else None,
        )
        # The HTTP status of the last ``send``'s answer (None before one, or
        # when no request went). A caller that must not send twice reads it
        # after a None: a 4xx is Mailgun refusing, a 5xx or a 408 may have
        # landed all the same.
        self.last_status: int | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.domain)

    async def send(
        self,
        to: str,
        subject: str,
        text: str,
        html: str | None = None,
        reply_to: str | None = None,
        headers: dict[str, str] | None = None,
        quiet: bool = False,
    ) -> dict | None:
        """Send an email via Mailgun.

        ``reply_to`` sets the ``Reply-To`` header (Mailgun ``h:`` prefix), so
        replies land at a different address than the (DKIM-aligned) From.
        ``headers`` adds arbitrary extra headers via the same ``h:`` prefix
        (e.g. ``List-Unsubscribe`` for RFC 8058 one-click unsubscribe); an
        explicit ``Reply-To`` in ``headers`` wins over ``reply_to``. Values
        are passed verbatim: nothing here checks them for line breaks or extra
        addresses. So give only names and values made by our own code, or, for
        ``subject`` and ``reply_to``, ones the caller has checked itself.
        ``quiet`` keeps the subject and Mailgun's own words out of the log, for
        a mail whose subject or headers hold what a stranger typed (a refusal
        can quote them); the status is still logged.

        Returns the Mailgun API response dict, or None if not configured.
        """
        if not self.is_configured:
            shown = "(subject not logged)" if quiet else subject
            logger.info(f"Email not configured — would send to {mask_email(to)}: {shown}")
            return None

        url = f"{self.MAILGUN_API_BASE}/{self.domain}/messages"
        data = {
            "from": self.from_address,
            "to": to,
            "subject": subject,
            "text": text,
        }
        if html:
            data["html"] = html
        if reply_to:
            data["h:Reply-To"] = reply_to
        for name, value in (headers or {}).items():
            data[f"h:{name}"] = value

        self.last_status = None
        async with httpx.AsyncClient() as client:
            response = await client.post(
                url,
                auth=("api", self.api_key),
                data=data,
                timeout=10.0,
            )
        self.last_status = response.status_code

        if response.status_code != 200:
            # A rejected send's body can quote the recipient ("'to' parameter is
            # not a valid address…"), so it goes through the masker too.
            said = "(answer not logged)" if quiet else mask_addresses(response.text)
            logger.error(f"Mailgun error {response.status_code}: {said}")
            return None

        result = response.json()
        logger.info(f"Email sent to {mask_email(to)}: {result.get('id', 'unknown')}")
        return result

    async def domain_ready(self) -> bool:
        """Whether Mailgun accepts our key and has the sending domain in use,
        asked without sending anything. Never raises."""
        if not self.is_configured:
            return False
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"https://api.mailgun.net/v4/domains/{self.domain}",
                    auth=("api", self.api_key), timeout=10.0,
                )
            answer = response.json() if response.status_code == 200 else {}
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning(f"Mailgun domain check failed: {type(exc).__name__}")
            return False
        domain = answer.get("domain") if isinstance(answer, dict) else None
        domain = domain if isinstance(domain, dict) else {}
        # "unverified" and "disabled" are the other states. An answer that
        # names none still shows that the key and the domain are known.
        state = domain.get("state", "active")
        if response.status_code == 200 and state == "active" and not domain.get("is_disabled"):
            return True
        logger.warning(f"Mailgun domain not ready: HTTP {response.status_code}, state {state}")
        return False

    async def delete_suppressions(
        self, address: str, *, kinds: tuple[str, ...] = ("bounces", "complaints")
    ) -> bool:
        """Best-effort removal of ``address`` from this domain's bounce and
        complaint suppression lists (``kinds`` narrows it to one of them).

        After a hard bounce or spam complaint, Mailgun itself drops all future
        mail to the address at delivery time — silently, even when the product
        has since re-established consent (e.g. a resubscribe-confirmation
        flow). Call this when the user re-consents so mail can actually reach
        them again; if the address still bounces, Mailgun simply re-suppresses.

        Pass ``kinds=("bounces",)`` when it is the caller, not the reader,
        who decided the address is deliverable: a spam complaint is the
        reader's own word, and only their re-consent should lift it.

        A 404 (address wasn't suppressed) counts as success. Returns False
        only on an unexpected error; an unconfigured client no-ops (True).
        """
        if not self.is_configured:
            return True
        from urllib.parse import quote

        ok = True
        async with httpx.AsyncClient() as client:
            for kind in kinds:
                # The address is in the URL path, and httpx logs the URL: the
                # filter installed at the top of this module is what keeps it
                # out of the journal. Don't build this request anywhere that
                # doesn't import this module.
                url = f"{self.MAILGUN_API_BASE}/{self.domain}/{kind}/{quote(address)}"
                try:
                    response = await client.delete(
                        url, auth=("api", self.api_key), timeout=10.0
                    )
                except httpx.HTTPError as exc:
                    # An httpx error can quote the request URL, which holds the address.
                    logger.warning(
                        f"Mailgun {kind} unsuppress failed for {mask_email(address)}: "
                        f"{mask_addresses(exc)}"
                    )
                    ok = False
                    continue
                if response.status_code not in (200, 404):
                    # Mailgun's error body can echo the address it was asked about.
                    logger.warning(
                        f"Mailgun {kind} unsuppress for {mask_email(address)}: "
                        f"HTTP {response.status_code}: {mask_addresses(response.text)}"
                    )
                    ok = False
        return ok
