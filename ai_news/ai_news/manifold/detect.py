"""Swing detection — pure maths over two probability (or expected-value) readings.

Kept DB-free and side-effect-free so it's trivially unit-testable. The tracker
builds the "before"/"after" readings (from the prior snapshot and the freshly
polled market) and asks this module which markets/answers moved enough to count.

Two market shapes:
- **probability** (binary + multiple-choice): a map ``{key: prob}`` where ``key``
  is the answer id for a multiple-choice market, or ``None`` for a binary YES.
- **numeric** (NUMBER/MULTI_NUMERIC/DATE): a single expected value over range
  buckets, whose swing is a *relative* move (see :func:`detect_numeric_swing`).
"""

from __future__ import annotations

from dataclasses import dataclass

_EPS = 1e-9


def format_estimate(value: float | None) -> str:
    """Human-readable expected value for a numeric market: a near-integer shows as
    an int (``2031``), otherwise one decimal (``2034.5``)."""
    if value is None:
        return "?"
    if abs(value - round(value)) < 0.05:
        return str(int(round(value)))
    return f"{value:.1f}"


@dataclass
class SwingDelta:
    """One detected move — a probability answer/binary, a numeric expected value,
    or a brand-new multiple-choice answer arriving (``is_new_entrant``)."""

    answer_id: str | None  # None for binary + numeric markets
    answer_text: str | None
    prob_before: float
    prob_after: float
    kind: str = "probability"  # "probability" | "numeric"
    is_new_entrant: bool = False  # a new answer's first appearance (no prior odds)
    milestone: str | None = None  # "high" | "low" — a first crossing into a confidence band
    value_before: float | None = None  # numeric markets only (expected value)
    value_after: float | None = None
    span: float | None = None  # numeric markets: the value range (max−min bucket)
    window_days: int = 1  # days between the two readings being compared

    @property
    def delta(self) -> float:
        """Signed move (positive = rose)."""
        if self.kind == "numeric":
            return (self.value_after or 0.0) - (self.value_before or 0.0)
        return self.prob_after - self.prob_before

    @property
    def magnitude(self) -> float:
        """Size of the move, on a 0–1-ish scale so numeric and probability swings
        sort and score comparably: absolute for probabilities; for numeric markets,
        the move as a *fraction of the market's value range* (so a 4-year shift on a
        25-year horizon reads as 0.16, not the ~0.002 a value-relative measure gives)."""
        if self.kind == "numeric":
            if self.span and self.span > _EPS:
                return abs(self.delta) / self.span
            base = abs(self.value_before or 0.0)
            return abs(self.delta) / base if base > _EPS else abs(self.delta)
        return abs(self.delta)

    @property
    def direction(self) -> str:
        return "rose" if self.delta > 0 else "fell"

    @property
    def points(self) -> int:
        """Magnitude in 'points' (e.g. 0.183 → 18): percentage points for a
        probability; for a numeric market, the move as a percentage of the
        market's value range (see ``magnitude``)."""
        return round(self.magnitude * 100)


def _survivor_scale(
    prev_map: dict[str | None, float], curr_map: dict[str | None, float]
) -> float:
    """Renormalisation factor for a sum-to-one market whose answer set changed: the
    surviving answers' total probability now vs. then. ``1.0`` when nothing churned
    (or there's no usable prior mass), so callers can multiply unconditionally.

    A pure renormalisation (an answer joining or resolving away) scales every
    survivor by this factor; comparing against ``before * scale`` isolates a genuine
    move from the arithmetic — used by both swing and milestone detection.
    """
    survivors = [
        k for k in curr_map
        if k in prev_map and curr_map.get(k) is not None and prev_map.get(k) is not None
    ]
    s_prev = sum(prev_map[k] for k in survivors)
    s_curr = sum(curr_map[k] for k in survivors)
    if s_prev > _EPS and abs(s_curr - s_prev) > _EPS:
        return s_curr / s_prev
    return 1.0


def detect_swings(
    prev_map: dict[str | None, float],
    curr_map: dict[str | None, float],
    *,
    threshold: float,
    answer_text_by_id: dict[str | None, str] | None = None,
    sum_to_one: bool = False,
    new_entrant_threshold: float | None = None,
) -> list[SwingDelta]:
    """Return the answers whose probability moved by ≥ ``threshold`` (absolute).

    - Answers present in **both** readings are compared. In a ``sum_to_one`` market
      whose answer set changed (an answer joined or resolved away), the survivors are
      mechanically rescaled — when one joins they all shrink, when one leaves they all
      grow. We rescale each survivor's prior reading by the **survivor mass ratio**
      ``S_curr / S_prev`` (the shared answers' total now vs. then) and compare against
      *that* renormalised baseline, so a purely arithmetic shift — in either direction
      — isn't flagged. This subsumes the add-only case and never goes negative.
    - A genuinely new answer has no prior reading to move from. If
      ``new_entrant_threshold`` is set and the answer arrives at ≥ that probability,
      its arrival is itself flagged as a swing (``is_new_entrant``).

    Results are ordered largest-move first.
    """
    text_by_id = answer_text_by_id or {}
    scale = _survivor_scale(prev_map, curr_map) if sum_to_one else 1.0

    out: list[SwingDelta] = []
    for key, after in curr_map.items():
        if after is None:
            continue
        before = prev_map.get(key)
        if before is None:
            if (
                new_entrant_threshold is not None
                and key is not None
                and after >= new_entrant_threshold
            ):
                out.append(
                    SwingDelta(
                        answer_id=key,
                        answer_text=text_by_id.get(key),
                        prob_before=0.0,
                        prob_after=after,
                        is_new_entrant=True,
                    )
                )
            continue
        baseline = before * scale
        if abs(after - baseline) >= threshold:
            # Report against the renormalised baseline so the move's direction and
            # size match the criterion that fired it (not the raw before, which can
            # point the other way once the field has been rescaled). When the answer
            # set didn't churn, scale==1 and baseline==before, so this is a no-op.
            out.append(
                SwingDelta(
                    answer_id=key,
                    answer_text=text_by_id.get(key),
                    prob_before=baseline,
                    prob_after=after,
                )
            )
    out.sort(key=lambda s: s.magnitude, reverse=True)
    return out


def detect_milestones(
    prev_map: dict[str | None, float],
    curr_map: dict[str | None, float],
    *,
    high: float | None,
    low: float | None,
    answer_text_by_id: dict[str | None, str] | None = None,
    sum_to_one: bool = False,
) -> list[SwingDelta]:
    """Candidates for a confidence-band *crossing*: a key now ≥ ``high`` (or ≤ ``low``)
    whose **prior** reading was outside that band — a level transition, independent of
    the swing threshold (a gradual climb to >90% qualifies even though no single step
    cleared 10 points).

    In a ``sum_to_one`` market a survivor can be pushed across a band purely by
    renormalisation (an answer resolving away grows the rest); we require the
    *renormalised* prior (``before * scale``) to also be outside the band, so a
    mechanical crossing — which carries no real shift in belief — isn't flagged
    (the same correction swing detection applies).

    Returns each crossing as a ``SwingDelta`` with ``milestone`` set (the reported
    ``prob_before`` stays the raw prior). Pass ``high``/``low`` as None to disable a
    side. The caller owns the *first-time-ever* guarantee (a market can leave and
    re-enter a band) — this only reports the immediate prev→curr transition.
    """
    text = answer_text_by_id or {}
    scale = _survivor_scale(prev_map, curr_map) if sum_to_one else 1.0
    out: list[SwingDelta] = []
    for key, after in curr_map.items():
        if after is None:
            continue
        before = prev_map.get(key)
        if before is None:  # no prior reading for this key → can't call it a crossing
            continue
        adj = before * scale  # renorm-adjusted prior; == before when nothing churned
        band: str | None = None
        if high is not None and after >= high and before < high and adj < high:
            band = "high"
        elif low is not None and after <= low and before > low and adj > low:
            band = "low"
        if band is not None:
            out.append(
                SwingDelta(
                    answer_id=key,
                    answer_text=text.get(key),
                    prob_before=before,
                    prob_after=after,
                    milestone=band,
                )
            )
    return out


def detect_numeric_swing(
    prev_value: float | None,
    curr_value: float | None,
    *,
    span: float | None,
    threshold: float,
) -> SwingDelta | None:
    """A numeric market's swing: a move in its expected value worth ≥ ``threshold``
    of the market's value range (``span`` = max−min bucket midpoint).

    ``threshold`` is a fraction of the range (0.10 = a tenth of the full horizon —
    e.g. ~2.5 years on a 2024–2050 timeline). Returns None if a reading is missing,
    the range is unknown, or the move is below the bar.
    """
    if prev_value is None or curr_value is None or not span or span <= _EPS:
        return None
    if abs(curr_value - prev_value) / span < threshold:
        return None
    return SwingDelta(
        answer_id=None,
        answer_text=None,
        prob_before=0.0,
        prob_after=0.0,
        kind="numeric",
        value_before=prev_value,
        value_after=curr_value,
        span=span,
    )
