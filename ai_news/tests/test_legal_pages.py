"""/privacy's claims, tied to the code and config they describe.

The page is prose, so these pin the figures and examples a reader would
quote back at us, not the sentences around them: a rewording must not fail
here, a change to what is kept or how it is masked must. The weekly
mono-root ``/check-legal`` reads the rest. (The routes themselves are
checked in ``test_mcp_routes.py``; uvicorn's access log, which the 14 days
rest on, in ``test_server_main.py``.)
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from integuide.privacy import mask_email, mask_ip

from server.legal_routes import PRIVACY_HTML

MONO = Path(__file__).resolve().parents[2]


def test_privacy_page_example_is_what_the_masker_produces():
    """The application log's addresses are shortened as the page shows
    (/check-legal, 2026-11-13). If the masker changes, the page's example
    and its "network and not the full IP address" must change with it."""
    assert mask_email("jane.doe@example.com") == "j***@example.com"
    assert "<code>j***@example.com</code>" in PRIVACY_HTML
    assert mask_ip("203.0.113.57") == "203.0.113.0/24"


def test_privacy_page_retention_figures_match_the_journald_drop_in():
    """ "up to a year" is the mono-root journald drop-in's retention, and the
    page must not go back to one figure for every log."""
    assert "up to a year" in PRIVACY_HTML
    assert "14 days" in PRIVACY_HTML
    conf = MONO / "deploy" / "journald" / "integuide.conf"
    if not conf.exists():  # an ai_news export without the monorepo root
        pytest.skip("mono-root deploy/journald/integuide.conf not present")
    assert "MaxRetentionSec=1year" in conf.read_text()


def test_privacy_page_backup_figure_matches_the_backup_script():
    """The Backups bullet's "twelve" is the offline backup's default
    (mono-root scripts/prod_backup.py, ``--keep``): a deleted record stays in
    a set until the set is pruned (/check-legal, 2026-11-27). If the default
    moves, the page's figure and its "about a year" must move with it. Only
    the figure is pinned, so the sentence around it can be reworded."""
    bullet = re.search(r"<li>Backups:(.*?)</li>", PRIVACY_HTML, re.DOTALL)
    assert bullet, "/privacy has no Backups bullet"
    assert "twelve" in bullet.group(1)
    script = MONO / "scripts" / "prod_backup.py"
    if not script.exists():  # an ai_news export without the monorepo root
        pytest.skip("mono-root scripts/prod_backup.py not present")
    assert re.search(r"^DEFAULT_KEEP = 12$", script.read_text(), re.MULTILINE)


def test_privacy_names_the_speech_engine_the_podcast_sends_text_to():
    # The audio edition sends each edition's spoken script to ElevenLabs
    # (ai_news/audio/tts.py). The processor list must name it, and /terms
    # must count the podcast it serves as part of the service.
    from ai_news.audio import feed, tts
    from server.legal_routes import TERMS_HTML

    assert tts.API.startswith("https://api.elevenlabs.io")
    assert "<strong>ElevenLabs</strong>" in PRIVACY_HTML
    assert feed.FEED_PATH == "/podcast.xml"
    assert "the podcast" in TERMS_HTML


def test_privacy_says_the_comment_email_outlives_the_comment():
    """Each comment is emailed to ``MAINTAINER_EMAIL`` (``comment_mail.py``,
    #1214), and deleting the comment leaves that email in the mailbox. So the
    Comments bullet under "How long we keep it" must say a copy stays in our
    mailbox, and the processor list must name the mailbox's host (Google;
    /check-legal 2026-12-11, findings 1 and 2). Only the facts are pinned, so
    the sentences around them can be reworded."""
    bullet = re.search(r"<li>Comments:(.*?)</li>", PRIVACY_HTML, re.DOTALL)
    assert bullet, "/privacy has no Comments retention bullet"
    assert "mailbox" in bullet.group(1)
    assert "<strong>Google</strong>" in PRIVACY_HTML
