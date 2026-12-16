#!/usr/bin/env python3
"""Regenerate the self-hosted web fonts under ``server/static/fonts/``.

Fetches the woff2 the pages need straight from the Google Fonts API (with a
browser User-Agent so it serves woff2), keeps the ``latin`` + ``latin-ext``
subsets, downloads each file locally, and writes ``server/static/fonts.css``
with the ``@font-face`` rules rewritten to ``/static/fonts/…`` URLs.

Why: avoids the third-party fonts.googleapis.com / fonts.gstatic.com runtime
dependency (no visitor IP sent to Google). Run from anywhere:

    python scripts/selfhost_fonts.py

The license files under ``server/static/fonts/licenses/`` are committed
separately (SIL OFL 1.1) and are NOT touched by this script.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import urllib.request

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "server" / "static" / "fonts"
CSS_PATH = ROOT / "server" / "static" / "fonts.css"
KEEP = {"latin", "latin-ext"}

# Appended verbatim after the generated @font-face rules. The numbers are
# measured from the woff2 files this script downloads against Georgia (see the
# block's own comment); re-measure them if a family changes, not on every run.
FALLBACK_CSS = """/* Metric-matched fallbacks (hand-maintained; the generator appends this block
   verbatim). The faces above use font-display: swap, so a first paint in the
   fallback serif is expected — but Georgia sets ~8% wider than Newsreader, so
   every line used to re-wrap when the woff2 landed (the half-second "text
   folds differently" flash). These faces load the SAME local Georgia scaled to
   the web font's advance widths (size-adjust) and vertical metrics (the
   overrides — the web font's raw ascent/descent divided by size-adjust), so
   the fallback wraps and sits where the web font will. Ratios were measured
   with fontTools over this site's own copy: the lowercase-heavy lede for
   Newsreader (regular 400 against Georgia, bold 700 against Georgia Bold —
   both split at 500 so a <b> run falls to real Georgia Bold, not a
   synthesised one), the headings for Fraunces (whose width varies with its
   optical size — 92% is the 24–54px middle). The unicode-range is the union
   of the subsets the web faces above carry, so a glyph they lack (Cyrillic,
   Greek) falls through to plain Georgia at full size instead of stopping
   here scaled. Where Georgia isn't installed (Android, most Linux) local()
   fails and the stack falls through unchanged. No face for IBM Plex Mono: its
   fallbacks (SF Mono, Menlo) already advance at ~0.6em, and it only ever sets
   single-line labels. */
@font-face {
  font-family: 'Newsreader Fallback';
  font-style: normal;
  font-weight: 100 500;
  src: local('Georgia');
  size-adjust: 91.75%;
  ascent-override: 80.11%;
  descent-override: 28.88%;
  line-gap-override: 0%;
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD, U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF;
}
@font-face {
  font-family: 'Newsreader Fallback';
  font-style: normal;
  font-weight: 501 900;
  src: local('Georgia Bold'), local('Georgia-Bold');
  size-adjust: 87.08%;
  ascent-override: 84.41%;
  descent-override: 30.43%;
  line-gap-override: 0%;
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD, U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF;
}
@font-face {
  font-family: 'Newsreader Fallback';
  font-style: italic;
  font-weight: 100 500;
  src: local('Georgia Italic'), local('Georgia-Italic');
  size-adjust: 83.16%;
  ascent-override: 88.38%;
  descent-override: 31.87%;
  line-gap-override: 0%;
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD, U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF;
}
@font-face {
  font-family: 'Newsreader Fallback';
  font-style: italic;
  font-weight: 501 900;
  src: local('Georgia Bold Italic'), local('Georgia-BoldItalic');
  size-adjust: 83.85%;
  ascent-override: 87.66%;
  descent-override: 31.6%;
  line-gap-override: 0%;
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD, U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF;
}
@font-face {
  font-family: 'Fraunces Fallback';
  font-style: normal;
  font-weight: 100 500;
  src: local('Georgia');
  size-adjust: 104.23%;
  ascent-override: 93.83%;
  descent-override: 24.47%;
  line-gap-override: 0%;
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD, U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF;
}
@font-face {
  font-family: 'Fraunces Fallback';
  font-style: normal;
  font-weight: 501 900;
  src: local('Georgia Bold'), local('Georgia-Bold');
  size-adjust: 92%;
  ascent-override: 106.3%;
  descent-override: 27.72%;
  line-gap-override: 0%;
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD, U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF;
}
@font-face {
  font-family: 'Fraunces Fallback';
  font-style: italic;
  src: local('Georgia Italic'), local('Georgia-Italic');
  size-adjust: 98.8%;
  ascent-override: 98.99%;
  descent-override: 25.81%;
  line-gap-override: 0%;
  unicode-range: U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, U+2212, U+2215, U+FEFF, U+FFFD, U+0100-02BA, U+02BD-02C5, U+02C7-02CC, U+02CE-02D7, U+02DD-02FF, U+0304, U+0308, U+0329, U+1D00-1DBF, U+1E00-1E9F, U+1EF2-1EFF, U+2020, U+20A0-20AB, U+20AD-20C0, U+2113, U+2C60-2C7F, U+A720-A7FF;
}
"""

# Consolidated axis specs. Fraunces/Newsreader are variable -> one file per
# style+subset covering the whole weight range; IBM Plex Mono is static on
# Google -> one file per weight+subset.
FAMILIES = {
    "Fraunces": "Fraunces:ital,opsz,wght@0,9..144,400..700;1,9..144,400..700",
    "Newsreader": "Newsreader:ital,opsz,wght@0,6..72,400..700;1,6..72,400..700",
    "IBM Plex Mono": "IBM+Plex+Mono:wght@400;500;600",
}
# Minimum faces we expect per family (roman+italic latin for the variable
# serifs; 3 weights for the mono) — a guard against Google changing its CSS
# shape and the block parser silently emitting garbage.
MIN_FACES = {"Fraunces": 2, "Newsreader": 2, "IBM Plex Mono": 3}


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=30).read()


def _content_version(path: pathlib.Path) -> str:
    """First 8 hex chars of the file's SHA-1 — the ?v= cache-buster in every URL."""
    return hashlib.sha1(path.read_bytes()).hexdigest()[:8]


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    css = [
        "/* Self-hosted web fonts — generated from the Google Fonts woff2 (latin +",
        "   latin-ext). Avoids the third-party fonts.googleapis.com / fonts.gstatic.com",
        "   dependency (no visitor IP sent to Google; one fewer external render-path",
        "   failure point). Licenses: server/static/fonts/licenses/ (SIL OFL 1.1).",
        "   Regenerate with: python scripts/selfhost_fonts.py */",
        "",
    ]
    total = 0
    for fam, spec in FAMILIES.items():
        src_css = _fetch(
            f"https://fonts.googleapis.com/css2?family={spec}&display=swap"
        ).decode()
        # parts = ['', subset1, block1, subset2, block2, ...]
        parts = re.split(r"/\*\s*([\w-]+)\s*\*/", src_css)
        fam_faces = 0
        for i in range(1, len(parts), 2):
            subset, block = parts[i].strip(), parts[i + 1]
            if subset not in KEEP:
                continue
            m_url = re.search(r"src:\s*url\(([^)]+)\)", block)
            m_style = re.search(r"font-style:\s*([^;]+);", block)
            m_weight = re.search(r"font-weight:\s*([^;]+);", block)
            if not (m_url and m_style and m_weight):
                continue
            woff_url = m_url.group(1)
            style = m_style.group(1).strip()
            weight = m_weight.group(1).strip()
            fname = f"{_slug(fam)}-{style}-{_slug(weight)}-{subset}.woff2"
            (OUT_DIR / fname).write_bytes(_fetch(woff_url))
            face = block.split("@font-face {", 1)[1].split("}", 1)[0].rstrip()
            # Content-hashed ?v= so the month-long browser cache (server/main.py)
            # can never serve a stale file against a fresher fonts.css: a regenerate
            # that changes a subset changes the URL. server/templates.py derives the
            # same suffix from the file, and index.html copies it by hand (tested).
            versioned = f"/static/fonts/{fname}?v={_content_version(OUT_DIR / fname)}"
            css.append("@font-face {" + face.replace(woff_url, versioned) + "\n}")
            fam_faces += 1
            total += 1
            print(f"  {fname}  ({(OUT_DIR / fname).stat().st_size // 1024} KB)")
        if fam_faces < MIN_FACES[fam]:
            raise SystemExit(
                f"ERROR: {fam} produced {fam_faces} faces, expected >= {MIN_FACES[fam]} "
                "— Google's CSS shape may have changed; check the parser."
            )

    CSS_PATH.write_text("\n".join(css) + "\n" + FALLBACK_CSS)
    print(f"\nWrote {CSS_PATH.relative_to(ROOT)} with {total} @font-face rules.")


if __name__ == "__main__":
    main()
