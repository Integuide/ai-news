#!/usr/bin/env python3
"""Regenerate the site's raster icons under ``server/static/`` from its SVGs.

    favicon.ico            16/32/48 px (PNG-in-ICO), from favicon.svg
    icon-192.png           from favicon.svg, transparent
    apple-touch-icon.png   180 px, from logo-square.svg on an opaque paper
                           square (iOS fills transparency with black)
    icon-512.png           a copy of the plugin package's logo.png (the MCP
                           server's PNG icon; a test keeps the two identical)

Why: favicon services rasterise a site's icon no larger than the size its file
declares, and the apps that show a site's icon (Claude's connector list among
them) mostly go through one. Until 2026-10-18 our only icon was a 56x64 SVG,
so Google's service served at most 56x64 and the icon looked blurry anywhere
it was drawn bigger. favicon.svg now declares a 512px square.

Renders with ``chrome-headless-shell`` (``$CHROME``, else on PATH, else
Playwright's ``npx playwright install chromium-headless-shell`` copy). Not
plain Chrome: its ``--headless=new`` counts invisible toolbars inside
``--window-size``, so the screenshot is the right size with the bottom ~87px
of the icon cut off. Run from anywhere after changing either SVG:

    python scripts/render_icons.py
"""

from __future__ import annotations

import base64
import functools
import os
import pathlib
import shutil
import struct
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
STATIC = ROOT / "server" / "static"
PACKAGED_LOGO = ROOT / "integrations" / "chatgpt-plugin" / "assets" / "logo.png"
PAPER = "#f7f7f5"  # logo-square.svg's tile colour


@functools.cache
def _chrome() -> str:
    found = os.environ.get("CHROME") or shutil.which("chrome-headless-shell")
    if not found:
        playwright = sorted(
            pathlib.Path.home().glob(
                ".cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell"),
            key=lambda p: int(p.parent.parent.name.rsplit("-", 1)[1]),  # newest build
        )
        found = str(playwright[-1]) if playwright else None
    if not found:
        raise SystemExit("no chrome-headless-shell found: set CHROME to one")
    return found


def render(svg: str, size: int, background: str = "transparent") -> bytes:
    """One square PNG of ``svg`` at ``size`` px, via a headless screenshot."""
    src = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    with tempfile.TemporaryDirectory() as tmp:
        page = pathlib.Path(tmp, "icon.html")
        page.write_text(
            f'<html><body style="margin:0;background:{background}">'
            f'<img src="{src}" width="{size}" height="{size}" style="display:block">'
            f"</body></html>"
        )
        out = pathlib.Path(tmp, "icon.png")
        subprocess.run(
            [_chrome(), "--disable-gpu", "--hide-scrollbars",
             "--force-device-scale-factor=1", "--default-background-color=00000000",
             f"--window-size={size},{size}", f"--screenshot={out}", page.as_uri()],
            check=True, capture_output=True, timeout=60,
        )
        png = out.read_bytes()
    width, height = struct.unpack(">II", png[16:24])
    if (width, height) != (size, size):
        raise SystemExit(f"Chrome rendered {width}x{height}, wanted {size}x{size}")
    return png


def ico(pngs: dict[int, bytes]) -> bytes:
    """An ICO holding each PNG as-is (Windows Vista+ and every browser read these)."""
    header = struct.pack("<HHH", 0, 1, len(pngs))
    offset = len(header) + 16 * len(pngs)
    entries = data = b""
    for size, png in sorted(pngs.items()):
        entries += struct.pack("<BBBBHHII", size, size, 0, 0, 1, 32, len(png), offset + len(data))
        data += png
    return header + entries + data


def main() -> None:
    mark = (STATIC / "favicon.svg").read_text()
    tile = (STATIC / "logo-square.svg").read_text()
    outputs = {
        "favicon.ico": ico({size: render(mark, size) for size in (16, 32, 48)}),
        "icon-192.png": render(mark, 192),
        "apple-touch-icon.png": render(tile, 180, background=PAPER),
        "icon-512.png": PACKAGED_LOGO.read_bytes(),
    }
    for name, data in outputs.items():
        (STATIC / name).write_bytes(data)
        print(f"wrote server/static/{name} ({len(data):,} bytes)")


if __name__ == "__main__":
    main()
