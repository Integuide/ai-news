#!/usr/bin/env python
"""Auto-reloading dev server for ai_news.

Mirrors by-your-hand / qa-bot: watches the source dirs with watchfiles, kills
whatever holds the dev port, and restarts ``python -m server.main`` as a
subprocess (uvicorn's own reload is disabled under the dev server via the
AINEWS_DEV_SERVER env flag). Port is auto-detected from the branch (83N0).
"""

import os
import signal
import subprocess
import sys
from pathlib import Path

from watchfiles import watch

from ai_news.config import API_PORT

ROOT = Path(__file__).resolve().parent
WATCH_DIRS = [str(ROOT / "ai_news"), str(ROOT / "server")]


def _kill_port(port: int) -> None:
    try:
        out = subprocess.run(
            ["lsof", "-ti", f":{port}"], capture_output=True, text=True, timeout=5
        )
        for pid in out.stdout.split():
            try:
                os.kill(int(pid), signal.SIGKILL)
            except (ProcessLookupError, ValueError):
                pass
    except Exception:
        pass


def _start() -> subprocess.Popen:
    env = os.environ.copy()
    env["AINEWS_DEV_SERVER"] = "1"
    return subprocess.Popen([sys.executable, "-m", "server.main"], cwd=str(ROOT), env=env)


def main() -> None:
    print(f"ai_news dev server → http://localhost:{API_PORT}  (watching {', '.join(WATCH_DIRS)})")
    _kill_port(API_PORT)
    proc = _start()
    try:
        for _changes in watch(*WATCH_DIRS, debounce=1500, step=400):
            print("· change detected — reloading")
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            _kill_port(API_PORT)
            proc = _start()
    except KeyboardInterrupt:
        pass
    finally:
        proc.terminate()
        _kill_port(API_PORT)


if __name__ == "__main__":
    main()
