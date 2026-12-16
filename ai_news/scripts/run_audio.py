#!/usr/bin/env python
"""The audio edition's tick — invoked by ainews-audio.timer on the droplet.

    python scripts/run_audio.py                      # build whatever is owed
    python scripts/run_audio.py --date 2026-11-20    # build that day's edition (a backfill)
    python scripts/run_audio.py --date 2026-11-20 --force   # ...again, replacing its episode

Builds a podcast episode for each sent edition that is owed one
(ai_news/audio/build.py says which). Separate from run_daily.py on purpose:
audio runs after the send, on its own timer and lock, and can never delay or
fail a digest. An idle tick is three small queries and exits 0.

Exit code: 1 when an edition used up its build attempts on this tick or the run
crashed, else 0, so the unit's OnFailure emails once per edition and not on
every retry. An outage is tried a few more times after that, hours apart, and
those exit 0. ai_news/audio/alerts.py emails what leaves no failed unit.

Needs DATABASE_URL and ANTHROPIC_API_KEY, ffmpeg on PATH, and a speech
backend: ELEVENLABS_API_KEY, or AINEWS_AUDIO_TTS=tone for placeholder beeps
(no speech bought; the script call still runs). With neither it says so and
exits 0. Each real episode costs about $1.10 (docs/audio.md, "Cost").
"""

import argparse
import asyncio
import json
import logging
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_news import config  # noqa: E402
from ai_news.audio.build import run_tick  # noqa: E402
from ai_news.db import dispose_db, init_db  # noqa: E402


async def _main(args) -> int:
    init_db()
    try:
        result = await run_tick(run_date=args.date, force=args.force)
    finally:
        await dispose_db()
    payload = result.as_dict()
    if payload:
        print(json.dumps(payload, indent=2))
    if result.skipped:
        logging.info("audio tick skipped: %s", result.skipped)
    if result.gave_up:
        logging.error(
            "audio: no episode for %s after %d attempts (the lines above say whether more follow); "
            "once the cause is fixed: `run_audio.py --date <day> --force`",
            ", ".join(result.gave_up), config.AUDIO_MAX_ATTEMPTS)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the audio edition's episodes")
    parser.add_argument("--date", type=date.fromisoformat, default=None,
                        help="build this run date's edition, whatever its age (YYYY-MM-DD)")
    parser.add_argument("--force", action="store_true",
                        help="with --date: rebuild even if an episode exists or attempts ran out")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    if args.force and args.date is None:
        parser.error("--force requires --date")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # httpx (and httpx2, inside the Anthropic SDK) logs a line per request;
    # ours say what happened (see run_daily.py).
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.NOTSET if args.verbose else logging.WARNING)
    try:
        config.require_database()
        config.require_llm()
    except config.ConfigError as exc:
        logging.error("%s", exc)
        return 2
    return asyncio.run(_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
