"""The web pages' font loading + static caching (2026-09-06).

The landing page used to paint in Georgia and then re-wrap every line half a
second later when the self-hosted woff2 landed (``font-display: swap`` with no
preload, no cache headers, and a fallback ~8% wider than Newsreader). Three
things fix that, each pinned here: the above-the-fold faces are preloaded on
both page shells, ``/static`` carries Cache-Control, and fonts.css declares
metric-matched ``*Fallback`` faces that the font stacks name so a swap that
does still happen moves nothing.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

from server import STATIC_DIR
from server.templates import (
    FEED_LINK_HTML, FONT_PRELOAD_HTML, FONT_PRELOADS, ICON_LINK_HTML, _preload_link,
    page_shell,
)


def _index() -> str:
    return Path(STATIC_DIR, "index.html").read_text()


def test_both_pages_preload_the_same_above_the_fold_fonts():
    shell = page_shell("t", "<p>x</p>")
    index = _index()
    fonts_css = Path(STATIC_DIR, "fonts.css").read_text()
    for name in FONT_PRELOADS:
        assert Path(STATIC_DIR, "fonts", name).is_file(), name
        # The @font-face and the preload must name the SAME versioned URL, or
        # the browser fetches the file twice and the preload is pure waste.
        declared = re.findall(rf"url\(/static/fonts/{re.escape(name)}\?v=([0-9a-f]{{8}})\)", fonts_css)
        assert declared, f"{name} is preloaded but no @font-face uses it — a wasted download"
        assert f'href="/static/fonts/{name}?v={declared[0]}"' in FONT_PRELOAD_HTML, (
            f"{name}: fonts.css declares ?v={declared[0]} but the preload differs — "
            "re-run scripts/selfhost_fonts.py or fix the hand-copied preloads"
        )
    for doc, label in ((shell, "shell"), (index, "index.html")):
        for line in FONT_PRELOAD_HTML.splitlines():
            assert line in doc, f"{label} is missing the preload {line!r}"
        # Ahead of the stylesheets, or the preload gains nothing; and with
        # `crossorigin`, or the font is fetched twice (fonts are CORS-mode).
        assert doc.index('rel="preload"') < doc.index("/static/fonts.css"), label
        assert 'as="font" type="font/woff2" crossorigin>' in doc, label


def test_both_pages_advertise_the_feed():
    """Feed autodiscovery: a reader handed any page's URL finds /feed.xml."""
    for doc, label in ((page_shell("t", "<p>x</p>"), "shell"), (_index(), "index.html")):
        assert FEED_LINK_HTML in doc, label
        assert doc.index(FEED_LINK_HTML) < doc.index("</head>"), label


def test_both_pages_link_the_same_icons():
    for doc, label in ((page_shell("t", "<p>x</p>"), "shell"), (_index(), "index.html")):
        assert ICON_LINK_HTML in doc, label
        assert doc.index(ICON_LINK_HTML) < doc.index("</head>"), label


def _png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def test_every_icon_is_square_and_large():
    """Favicon services draw a site's icon no bigger than its file declares:
    Google's served our 56x64 favicon.svg at 56x64 at most, blurry in Claude's
    connector list (2026-10-18). scripts/render_icons.py makes the rasters."""
    svg = Path(STATIC_DIR, "favicon.svg").read_text()
    width, height = (int(v) for v in re.search(r'width="(\d+)" height="(\d+)"', svg).groups())
    *_, box_w, box_h = re.search(r'viewBox="([^"]+)"', svg).group(1).split()
    assert width == height >= 192 and box_w == box_h, svg[:120]

    for name, size in (("icon-192.png", 192), ("apple-touch-icon.png", 180), ("icon-512.png", 512)):
        assert _png_size(Path(STATIC_DIR, name).read_bytes()) == (size, size), name

    ico = Path(STATIC_DIR, "favicon.ico").read_bytes()
    reserved, kind, count = struct.unpack("<HHH", ico[:6])
    assert (reserved, kind) == (0, 1)
    sizes = []
    for i in range(count):
        w, h, _, _, _, _, length, offset = struct.unpack("<BBBBHHII", ico[6 + 16 * i:22 + 16 * i])
        assert _png_size(ico[offset:offset + length]) == (w, h)
        sizes.append(w)
    assert sizes == [16, 32, 48]


def test_missing_font_file_costs_one_preload_version_not_the_boot():
    """FONT_PRELOAD_HTML is computed at import — a font file that can't be read
    (partial deploy, permissions slip) must degrade to an unversioned preload,
    never a FileNotFoundError that stops uvicorn (#610 review)."""
    link = _preload_link("no-such-face.woff2")
    assert link == (
        '<link rel="preload" href="/static/fonts/no-such-face.woff2" '
        'as="font" type="font/woff2" crossorigin>'
    )
    assert "?v=" in _preload_link(FONT_PRELOADS[0])


def test_fallback_faces_are_declared_and_named_in_both_font_stacks():
    fonts_css = Path(STATIC_DIR, "fonts.css").read_text()
    faces = re.findall(r"@font-face\s*\{(.*?)\}", fonts_css, flags=re.S)
    fallbacks = [f for f in faces if "Fallback" in f]
    assert {re.search(r"font-family:\s*'([^']+)'", f).group(1) for f in fallbacks} == {
        "Newsreader Fallback",
        "Fraunces Fallback",
    }
    for face in fallbacks:
        assert "local(" in face and "url(" not in face, face
        for descriptor in ("size-adjust", "ascent-override", "descent-override",
                           "line-gap-override", "unicode-range"):
            assert descriptor in face, f"{descriptor} missing from {face!r}"
    # Newsreader is narrower than Georgia; Fraunces bold narrower than Georgia Bold.
    size = {
        re.search(r"font-family:\s*'([^']+)'", f).group(1)
        + "/"
        + (re.search(r"font-style:\s*(\w+)", f).group(1))
        + "/"
        + (re.search(r"font-weight:\s*([^;]+);", f).group(1) if "font-weight" in f else "*"): float(
            re.search(r"size-adjust:\s*([\d.]+)%", f).group(1)
        )
        for f in fallbacks
    }
    assert size["Newsreader Fallback/normal/100 500"] < 100
    # A <b> run inside prose (templates.py sets them on /sources) must fall to
    # real Georgia Bold with its own ratio, not a synthesised bold of regular.
    assert size["Newsreader Fallback/normal/501 900"] < size["Newsreader Fallback/normal/100 500"]
    assert size["Fraunces Fallback/normal/501 900"] < 100
    # Both host pages' stacks fall through web font → matched fallback → Georgia.
    index = _index()
    app_css = Path(STATIC_DIR, "app.css").read_text()
    for doc in (index, app_css):
        assert re.search(r'"Newsreader",\s*"Newsreader Fallback",\s*Georgia', doc), "serif stack"
        assert re.search(r'"Fraunces",\s*"Fraunces Fallback",\s*Georgia', doc), "display stack"


def test_generator_script_appends_the_same_fallback_block():
    """scripts/selfhost_fonts.py rewrites fonts.css; it must keep the fallbacks."""
    script = Path(__file__).resolve().parent.parent / "scripts" / "selfhost_fonts.py"
    src = script.read_text()
    m = re.search(r'FALLBACK_CSS = """(.*?)"""', src, flags=re.S)
    assert m, "FALLBACK_CSS constant missing from the generator"
    assert m.group(1).strip() in Path(STATIC_DIR, "fonts.css").read_text()
    assert "FALLBACK_CSS)" in src, "the generator no longer appends the block"


def test_static_assets_carry_cache_headers(client):
    from server import FONT_CACHE_MAX_AGE_S, STATIC_CACHE_MAX_AGE_S

    # The URL the page actually uses — with its ?v= — is what must be cached.
    font_url = re.search(r'href="(/static/fonts/[^"]+\?v=[0-9a-f]{8})"', FONT_PRELOAD_HTML).group(1)
    font = client.get(font_url)
    assert font.status_code == 200
    assert font.headers["content-type"].startswith("font/woff2")
    assert font.headers["cache-control"] == f"public, max-age={FONT_CACHE_MAX_AGE_S}, immutable"
    assert FONT_CACHE_MAX_AGE_S >= 7 * 24 * 3600

    css = client.get("/static/app.css")
    assert css.status_code == 200
    assert css.headers["cache-control"] == f"public, max-age={STATIC_CACHE_MAX_AGE_S}"
    assert "immutable" not in css.headers["cache-control"], "CSS URLs aren't versioned"
    assert STATIC_CACHE_MAX_AGE_S <= 3600, "a deploy's CSS must show up within the hour"

    # A conditional re-request (what a browser sends after max-age) is a 304
    # that renews the header — never a bare 304 that leaves the entry uncached.
    again = client.get("/static/app.css", headers={"If-None-Match": css.headers["etag"]})
    assert again.status_code == 304
    assert again.headers["cache-control"] == css.headers["cache-control"]

    missing = client.get("/static/does-not-exist.css")
    assert missing.status_code == 404
    assert "cache-control" not in missing.headers, "a 404 must never be cached"


def test_one_reading_column_on_both_pages():
    """index.html and app.css set the same `.wrap` width (780px since
    2026-09-06 — 600px read as a phone column on a desktop screen)."""
    index = _index()
    app_css = Path(STATIC_DIR, "app.css").read_text()
    widths = {
        re.search(r"\.wrap\s*\{[^}]*max-width:\s*(\d+)px", doc).group(1) for doc in (index, app_css)
    }
    assert widths == {"780"}
    # No prose block inside a card caps itself narrower than the card any more.
    issue_css = re.sub(r"/\*.*?\*/", "", Path(STATIC_DIR, "issue.css").read_text(), flags=re.S)
    assert "max-width: 62ch" not in issue_css
