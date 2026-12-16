"""ai_news web service (FastAPI).

Serves the signup + contact landing page, unsubscribe, the contact endpoint,
and the public issue archive. Mirrors the by-your-hand / qa-bot ``server``
package layout (static SPA + a single app + lifespan).
"""

import os

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

# How long a browser may reuse a static asset without asking. Starlette's
# StaticFiles sends ETag + Last-Modified but no Cache-Control, so browsers were
# revalidating the fonts on every visit — and a font that arrives after first
# paint is a visible swap. The woff2 files change only when
# scripts/selfhost_fonts.py is re-run (rare, and a stale face is harmless), so
# they get a month (and are content-versioned, so a regenerate is a new URL);
# CSS/HTML/SVG get ten minutes so a deploy shows up promptly (and so do the
# root icon paths routes.py serves: crawlers and unfurlers hit them most).
# nginx proxies /static straight through (deploy/nginx/*.conf has no static
# location), so these ARE the headers the browser sees.
STATIC_CACHE_MAX_AGE_S = 600
FONT_CACHE_MAX_AGE_S = 30 * 24 * 3600
# The font URLs carry a content hash (?v=, see templates._content_version), so a
# changed file is a new URL: `immutable` tells the browser not to revalidate
# even on a reload. CSS/HTML are fetched by their bare names, so they are not.
STATIC_CACHE_CONTROL = f"public, max-age={STATIC_CACHE_MAX_AGE_S}"
FONT_CACHE_CONTROL = f"public, max-age={FONT_CACHE_MAX_AGE_S}, immutable"
