#!/usr/bin/env python
"""Put the audio edition's speech key into .env, through a hidden prompt.

    python scripts/set_audio_key.py

Run it as the app user from the ai_news directory, as the LAST line of
whatever you paste: it reads the key from the terminal, so a line pasted
after it would be taken as the key.

The key never touches a command line, the shell history or a log. Before
anything is written it is checked against the thing that will use it: a read
of every voice in audio/voices.toml at ElevenLabs. A wrong key, a placeholder,
a key without voices-read access, or an account that is missing one of the
voices is refused and .env is left as it was.

Exit code 0 = "ELEVENLABS_API_KEY set and verified"; anything else = not set.
"""

import getpass
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NAME = "ELEVENLABS_API_KEY"


def verify(key: str) -> str | None:
    """None when the key can read every voice the audio edition uses, else why not.

    All of them, not only the narrator's: a build fails on any voice it uses
    and can't read, after it has paid for the script."""
    import httpx

    from ai_news.audio import tts

    missing = []
    for name, role in tts.load_settings().roles.items():
        try:
            r = httpx.get(f"{tts.API}/voices/{role.voice_id}", headers={"xi-api-key": key},
                          timeout=20)
        except httpx.HTTPError as exc:
            return f"could not reach ElevenLabs ({type(exc).__name__})"
        said = tts.verdict(r)
        if said == "key":
            return (f"ElevenLabs rejected the key (HTTP {tts.answer(r)}): copy the whole key "
                    "again, or make a new one, with text-to-speech and voices-read access")
        if said == "voice":
            missing.append(f"  {name}  {role.voice_id}  (HTTP {tts.answer(r)})")
        elif said != "ok":
            return (f"ElevenLabs could not check voice {name} {role.voice_id} "
                    f"(HTTP {tts.answer(r)}): "
                    + ("run this again in a minute" if said == "busy"
                       else "that points at neither the key nor a voice, so check the plan "
                            "and look the answer up in ElevenLabs' error list"))
    if missing:
        return ("this account can't read these voices:\n"
                + "\n".join(missing)
                + "\nAdd each one to My Voices (elevenlabs.io, Voice Library, search for the id, +), "
                  "then run this again. If one can't be found there, it is gone: "
                  "pick a replacement in audio/voices.toml")
    return None


def write_env(path: Path, key: str) -> None:
    """Replace or add the one line, keeping the file's mode (0600 on the droplet)."""
    lines = path.read_text().splitlines() if path.exists() else []
    keep = [ln for ln in lines if not ln.startswith(f"{NAME}=")]
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o600
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "w") as f:
        f.write("\n".join([*keep, f"{NAME}={key}"]) + "\n")
    os.replace(tmp, path)


def main(env_path: Path = Path(".env"), *, ask=getpass.getpass, check=verify) -> int:
    if not env_path.exists():
        print(f"{env_path.resolve()} not found: run this from the ai_news directory")
        return 2
    key = ask("ElevenLabs API key (hidden, then Enter): ").strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        print("NOT set: the key was empty, or had a space or a stray character in it")
        return 1
    problem = check(key)
    if problem:
        print(f"NOT set: {problem}")
        return 1
    write_env(env_path, key)
    print(f"{NAME} set and verified ({len(env_path.read_text().splitlines())} lines in .env)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
