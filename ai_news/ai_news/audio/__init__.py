"""The audio edition: each SENT edition as a podcast episode.

Ported from ``mnoetel/integuide_audio`` (MIT, Copyright (c) 2026 Michael
Noetel; the notice is ``LICENSE-integuide-audio`` beside this file), a
reader's podcast of the digest that ran 26 episodes off ``/feed.xml`` before
it was made official (2026-11-20). What changed in the port: the edition comes
from our own rows (``edition.py``) instead of the feed's HTML, the script call
goes through the provider (``ClaudeProvider.audio_script``), and episodes are
rows in ``audio_episodes`` served from this box.

    edition.py   Issue + items -> Digest (the spoken edition, refs and links)
    script.py    validate a Script against its Digest; the offline stub script
    tts.py       a voice per segment, ElevenLabs / tone backends, a content cache
    assemble.py  join with pauses, loudness, MP3, ID3 + JSON chapters, show notes
    feed.py      the podcast RSS
    build.py     the tick: which editions are owed an episode, claim, build, publish

``docs/audio.md`` is the companion: read it before changing any of this.
"""
