"""The maintainer's private note on a tipped story, and the one way to drop it.

The tip extractor returns why the mail was sent in a field of its own: the
maintainer's words to the editor, who routes the story on them.
:func:`with_private_note` puts them at the end of the summary behind a label
this module writes, so taking them off never rests on how a model worded one.
(Until 22 December 2026 the model wrote the label itself, and rows from then
are still read.) The no-model fallback, which has only the mail's own text,
stores all of it behind the same label. Both live inside ``Item.summary``, so
everything that shows a summary to anyone else reads it through
:func:`without_private_note`: the raw feed (its email, ``/raw``, ``/api/raw``
and the MCP tool), a card's quote, the stub edition's blurb, the archive search
the check-in and Vibes writers use, and the scorer, whose reason and categories
are themselves published. The assembly and revise prompts keep the note.

``tests/test_private_note.py`` checks each public place, and fails on a
reader-facing module that reads a summary itself.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# The label we write, and the forms a model gave it before we did: any
# apostrophe (or none), any case, bold or bracketed. What follows "note" has to
# open the note (a colon, a dash, a bracket), so a story in which "the
# maintainers note that …" is whole, and so is one on "maintainer note-taking":
# a hyphen with a letter on each side joins a word.
_LABEL_RE = re.compile(
    r"(?<![^\W_])maintainer(?:[^\w\s]{1,2}s|s[^\w\s]{0,2})?[\s_-]+note(?!-\w)[\s*_]*[:：—–(\[-]",
    re.IGNORECASE,
)
# What may sit between the summary's last word and the label.
_JOINERS = " \t\r\n\u00a0([{*_>“‘—–-"


def as_private_note(text: str) -> str:
    """``text`` as a summary only the editor sees; "" when there is none."""
    text = text.strip()
    return f"Maintainer's note: {text}" if text else ""


# Short enough to be whole, with some of the page's summary beside it, in the
# 400 characters the revise prompt shows.
NOTE_MAX_CHARS = 300


def with_private_note(summary: str, note: str) -> str:
    """The summary a tip is stored with: ``note`` after it, for the editor."""
    note = note.strip()
    if len(note) > NOTE_MAX_CHARS:
        # Its length only: the note is private, and a log is read by others.
        logger.warning("A tip's private note was cut from %d to %d characters",
                       len(note), NOTE_MAX_CHARS)
    return " ".join(filter(None, (summary.strip(), as_private_note(note[:NOTE_MAX_CHARS]))))


def cut_keeping_note(summary: str, limit: int) -> str:
    """A tip's ``summary`` within ``limit`` characters for an editor's prompt,
    with the note at its end whole: the page's own sentences make the room.
    Only for the maintainer's own tips; anyone's page can hold such a label."""
    labels = list(_LABEL_RE.finditer(summary)) if len(summary) > limit else []
    if not labels:
        return summary[:limit]
    note = summary[labels[-1].start():]
    return (summary[: max(limit - len(note) - 2, 0)].rstrip() + "… " + note)[:limit]


def without_private_note(summary: str | None) -> str:
    """``summary`` up to the maintainer's note; whole when it carries none."""
    text = summary or ""
    label = _LABEL_RE.search(text)
    return text[: label.start()].rstrip(_JOINERS) if label else text
