"""Email: Mailgun client, templates, and validators."""

from integuide.email.client import MailgunClient
from integuide.email.validators import (
    validate_email_address,
    EmailValidationResult,
    is_valid_email_format,
    normalize_email,
)
from integuide.email.templates import magic_link_email

__all__ = [
    "MailgunClient",
    "validate_email_address",
    "EmailValidationResult",
    "is_valid_email_format",
    "magic_link_email",
    "normalize_email",
]
