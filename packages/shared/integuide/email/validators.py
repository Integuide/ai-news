"""Email validation: typo detection, disposable domain blocking, and normalization."""

import re
from dataclasses import dataclass
from pathlib import Path

# Common TLD typos and their corrections
_TLD_TYPOS = {
    ".con": ".com",
    ".xom": ".com",
    ".cpm": ".com",
    ".vom": ".com",
    ".ocm": ".com",
    ".coom": ".com",
    ".comm": ".com",
    ".coim": ".com",
    ".cim": ".com",
    ".ckm": ".com",
    ".clm": ".com",
    # Note: '.co' (Colombia), '.cm' (Cameroon), '.om' (Oman) intentionally
    # excluded — they are legitimate country-code TLDs. Domain-specific entries
    # like 'gmail.cm' in _DOMAIN_CORRECTIONS are fine since those are clearly typos.
    ".ney": ".net",
    ".ner": ".net",
    ".met": ".net",
    ".nrt": ".net",
    ".ogr": ".org",
    ".prg": ".org",
    ".orf": ".org",
}

# Common email domain corrections (typo -> correct)
# Union of shared package and OSS project lists, minus .co entries
_DOMAIN_CORRECTIONS = {
    # Gmail
    "gmial.com": "gmail.com",
    "gmaill.com": "gmail.com",
    "gmal.com": "gmail.com",
    "gmali.com": "gmail.com",
    "gmai.com": "gmail.com",
    "gmail.cm": "gmail.com",
    "gmail.om": "gmail.com",
    "gamil.com": "gmail.com",
    "gnail.com": "gmail.com",
    "gmaol.com": "gmail.com",
    "gmil.com": "gmail.com",
    "gmaio.com": "gmail.com",
    "gmailc.om": "gmail.com",
    # Hotmail
    "hotmial.com": "hotmail.com",
    "hotmal.com": "hotmail.com",
    "hotmil.com": "hotmail.com",
    "hotamil.com": "hotmail.com",
    "hotmai.com": "hotmail.com",
    "hotmailc.om": "hotmail.com",
    # Yahoo
    "yahooo.com": "yahoo.com",
    "yaho.com": "yahoo.com",
    "yahho.com": "yahoo.com",
    "yhaoo.com": "yahoo.com",
    "yaoo.com": "yahoo.com",
    # Outlook
    "outloo.com": "outlook.com",
    "outlok.com": "outlook.com",
    "outllok.com": "outlook.com",
    "outloook.com": "outlook.com",
    # iCloud
    "iclould.com": "icloud.com",
    "icoud.com": "icloud.com",
    "icload.com": "icloud.com",
    "iclod.com": "icloud.com",
    # Protonmail
    "protonmal.com": "protonmail.com",
    "protonmai.com": "protonmail.com",
    # AOL
    "aoll.com": "aol.com",
}

# Path to the shared package root (parent of integuide/)
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent
_DATA_DIR = _PACKAGE_ROOT / "data"

# Lazy-loaded disposable domains set
_disposable_domains: set[str] | None = None


def _load_disposable_domains() -> set[str]:
    """Load disposable domains from data file."""
    global _disposable_domains
    if _disposable_domains is not None:
        return _disposable_domains

    data_file = _DATA_DIR / "disposable_domains.txt"
    if data_file.exists():
        _disposable_domains = {
            line.strip().lower()
            for line in data_file.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        }
    else:
        _disposable_domains = set()

    return _disposable_domains


def check_typo(email: str) -> str | None:
    """Check for common email domain typos.

    Returns a suggestion string like 'Did you mean user@gmail.com?'
    or None if no typo detected.

    Checks exact domain typos first (most reliable), then generic TLD typos.
    """
    parts = email.lower().split("@")
    if len(parts) != 2:
        return None

    local, domain = parts

    # Check exact domain typos first
    correction = _DOMAIN_CORRECTIONS.get(domain)
    if correction:
        return f"Did you mean {local}@{correction}?"

    # Check for TLD typos (generic — applies to any domain)
    for typo_tld, correct_tld in _TLD_TYPOS.items():
        if domain.endswith(typo_tld):
            corrected_domain = domain[: -len(typo_tld)] + correct_tld
            if corrected_domain != domain:
                return f"Did you mean {local}@{corrected_domain}?"

    return None


def is_disposable(email: str) -> bool:
    """Check if the email uses a disposable/temporary domain.

    Also checks parent domains, so anything.guerrillamail.com is blocked
    if guerrillamail.com is in the blocklist.
    """
    parts = email.lower().split("@")
    if len(parts) != 2:
        return False

    domain = parts[1]
    domains = _load_disposable_domains()

    # Check exact match
    if domain in domains:
        return True

    # Check if it's a subdomain of a blocked domain
    domain_parts = domain.split(".")
    for i in range(1, len(domain_parts)):
        parent_domain = ".".join(domain_parts[i:])
        if parent_domain in domains:
            return True

    return False


@dataclass
class EmailValidationResult:
    """Result of email validation."""
    error: str | None = None
    suggestion: str | None = None

    @property
    def is_valid(self) -> bool:
        return self.error is None


def normalize_email(email: str | None) -> str:
    """Normalize email to detect aliases of the same mailbox.

    - Lowercases the entire email
    - Strips +subaddressing for all providers (e.g. user+tag@outlook.com -> user@outlook.com)
    - Removes dots and normalizes domain for Gmail/Googlemail
      (e.g. u.s.e.r@googlemail.com -> user@gmail.com)
    """
    if not email or "@" not in email:
        return (email or "").lower()

    local, domain = email.rsplit("@", 1)
    local = local.lower()
    domain = domain.lower().strip()

    # Strip +subaddressing (works for all providers)
    if "+" in local:
        local = local.split("+")[0]

    # Gmail/Googlemail specific: dots are ignored, domains are equivalent
    if domain in ("gmail.com", "googlemail.com"):
        local = local.replace(".", "")
        domain = "gmail.com"

    return f"{local}@{domain}"


# RFC 5322 dot-atom shape: dot-separated atoms, so no leading/trailing/
# consecutive dots in either part. Mailgun rejects anything looser with a
# 400 "to parameter is not a valid address" on EVERY send — and because the
# message is never accepted, no bounce event ever fires to suppress the
# address (a `user..name@gmail.com` signup slipped through the old
# character-class regex and 400'd on four consecutive daily broadcasts).
#
# The local part's atoms also take an apostrophe: Exchange / Microsoft 365
# issues `pat.o'hara@contoso.example.net`, and refusing it turned that person away
# from every signup and contact form (2026-11-11). It is the ONLY character
# added, on purpose: the rest of RFC atext (`&/=!#$*?^{|}~` and the
# backtick) stays out. An accepted address can therefore contain `'`, so
# anything that prints one must escape it for where it lands (html.escape
# for a page, quote() for a URL path, a bound parameter for SQL).
_LOCAL_ATOM = r"[a-zA-Z0-9_%+'-]+"
_EMAIL_FORMAT_RE = re.compile(
    rf'^{_LOCAL_ATOM}(?:\.{_LOCAL_ATOM})*'
    r'@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*\.[a-zA-Z]{2,}$'
)


def is_valid_email_format(email: str) -> bool:
    """Syntactic check only — the shape Mailgun will accept in ``to``.

    No disposable-domain or typo heuristics (those are signup policy, not
    deliverability), so callers can use this to judge whether an already-
    stored address can EVER deliver.
    """
    return bool(_EMAIL_FORMAT_RE.match((email or "").strip().lower()))


def validate_email_address(email: str) -> EmailValidationResult:
    """Validate an email address for use in authentication.

    Returns an EmailValidationResult with:
    - error: hard block message (invalid format, disposable domain)
    - suggestion: soft warning (typo detected, user can override)
    """
    email = email.strip().lower()

    # Basic format check
    if not is_valid_email_format(email):
        return EmailValidationResult(error="Please enter a valid email address.")

    # Check for disposable domains
    if is_disposable(email):
        return EmailValidationResult(
            error="Disposable email addresses are not allowed. Please use a permanent email."
        )

    # Check for typos (suggestion only — not a hard block)
    typo = check_typo(email)
    if typo:
        return EmailValidationResult(suggestion=typo)

    return EmailValidationResult()
