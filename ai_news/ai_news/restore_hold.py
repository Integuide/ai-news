"""The restore hold: while ``/etc/ainews-restore-hold`` exists, nothing is
mailed to readers.

A restore from an old database copy (an offline backup set, a DigitalOcean
backup) brings back, as active, every reader who unsubscribed, bounced or
complained after the copy was made. The operator creates this file before
anything else on the new box and removes it by hand once those readers are
settled (mono root ``docs/offline-backup.md``, "Restore"). No code removes it.

Every function that mails anyone other than the maintainer (or our contact
inbox, ``CONTACT_EMAIL``) or the one person who just asked calls :func:`refuse_while_held` before its first email:
``digest.send_issue`` (the edition, test sends included), ``raw_feed.
send_raw_feed``, ``reconfirm.send_reconfirmation`` and the author notes' send.
``tests/test_restore_hold.py`` walks every ``send`` call in the code and fails
on one that mails anyone else without it.

On a normal host the file never exists, and the check is one ``lstat`` per
call: the send goes on exactly as before.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

HOLD_FILE = Path("/etc/ainews-restore-hold")


class RestoreHoldError(RuntimeError):
    """Raised instead of sending while the hold file exists."""


def is_held() -> bool:
    """True unless the hold path plainly does not exist (fail closed).

    ``lstat``, not ``Path.exists()``: a dangling symlink at the path counts
    as held, and so does any path that can't be checked (on Python 3.13+
    ``exists()`` returns False for errors that 3.12 raised). Only "no such
    file" means no hold."""
    try:
        os.lstat(HOLD_FILE)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True


def refuse_while_held(what: str) -> None:
    """Raise :class:`RestoreHoldError` (nothing sent) while the hold exists."""
    if is_held():
        message = (
            f"NOT SENT ({what}): the restore hold {HOLD_FILE} exists, so nothing "
            "is mailed to readers until a person removes it "
            "(docs/offline-backup.md, Restore)"
        )
        logger.error(message)
        raise RestoreHoldError(message)
