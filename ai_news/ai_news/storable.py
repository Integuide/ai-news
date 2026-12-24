"""Text as the database can hold it."""

import re

_UNSTORABLE = re.compile("[\x00\ud800-\udfff]")


def storable(text: str) -> str:
    """``text`` without the characters Postgres refuses: a NUL, and half of a
    surrogate pair. Clean outside text where it comes in: one of these in one
    row fails the whole flush, and so the run. Clean it before it is judged,
    never after, so that what was checked is what is stored."""
    return _UNSTORABLE.sub("", text)


def storable_json(value):
    """``value``, as ``json.loads`` returns it, with every string ``storable``."""
    if isinstance(value, str):
        return storable(value)
    if isinstance(value, list):
        return [storable_json(v) for v in value]
    if isinstance(value, dict):
        return {storable(k): storable_json(v) for k, v in value.items()}
    return value
