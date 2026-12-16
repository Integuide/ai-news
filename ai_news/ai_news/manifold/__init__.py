"""Manifold market-swing monitor (component 11).

A self-contained subsystem that tracks AI-relevant Manifold prediction markets,
detects rapid odds swings, investigates the likely cause, and feeds the result
into the daily digest as a candidate news item.

Layers:
- ``client``  — read-only async wrapper over the public Manifold API.
- ``detect``  — pure swing-detection maths (binary + multiple-choice).
- ``explain`` — turn a detected swing into a "suspected reason + sources".
- ``tracker`` — the daily step: discover → poll snapshots → detect → explain →
  emit digest items. Owns its own persistence (the three ``manifold_*`` tables).
"""

from ai_news.manifold.client import ManifoldClient, MarketData
from ai_news.manifold.detect import SwingDelta, detect_swings
from ai_news.manifold.tracker import track_manifold

__all__ = [
    "ManifoldClient",
    "MarketData",
    "SwingDelta",
    "detect_swings",
    "track_manifold",
]
