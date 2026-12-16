"""Email templates for auth flows."""

from html import escape as _html_escape


def magic_link_email(verify_url: str) -> tuple[str, str, str]:
    """Generate the magic link sign-in email.

    Returns (subject, text_body, html_body).
    """
    subject = "Sign in to Integuide"

    text_body = f"""Sign in to Integuide

Click the link below to sign in. This link expires in 15 minutes.

{verify_url}

If you didn't request this, you can safely ignore this email.
"""

    safe_url = _html_escape(verify_url, quote=True)

    html_body = f"""\
<!DOCTYPE html>
<html>
<head><meta charset="utf-8"></head>
<body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 480px; margin: 0 auto; padding: 40px 20px; color: #1a1a1a;">
  <h2 style="margin-bottom: 24px;">Sign in to Integuide</h2>
  <p>Click the button below to sign in. This link expires in 15 minutes.</p>
  <p style="margin: 32px 0;">
    <a href="{safe_url}"
       style="background: #2563eb; color: #fff; padding: 12px 32px; border-radius: 6px; text-decoration: none; font-weight: 500;">
      Sign in
    </a>
  </p>
  <p style="font-size: 13px; color: #666;">
    Or copy this link: <a href="{safe_url}" style="color: #2563eb;">{safe_url}</a>
  </p>
  <hr style="border: none; border-top: 1px solid #e5e5e5; margin: 32px 0;">
  <p style="font-size: 12px; color: #999;">
    If you didn't request this email, you can safely ignore it.
  </p>
</body>
</html>"""

    return subject, text_body, html_body
