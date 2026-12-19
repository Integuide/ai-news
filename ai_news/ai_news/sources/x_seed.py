"""Seed list for X / Twitter sources — the named accounts from sources.md.

One ``Source`` row per handle (type ``x``), so each account gets its own cursor,
its own enable/disable, and (after ``--resolve``) its own cached ``user_id``. This
is **not** part of the default ``ensure_sources_seeded`` (which runs in the app
lifespan + tests): X ingestion costs money and needs a Bearer token, so it's
opt-in via ``scripts/setup_x_sources.py``. Keeping it out of the default seed also
keeps the test suite hermetic.

Three lists: ``X_ACCOUNTS`` (individuals — researchers, engineers, policy voices,
and the frontier-lab CEOs/CTOs), ``X_ORG_ACCOUNTS`` (official lab/company/product
accounts), and ``X_ACCOUNTS_DISABLED``. The public /sources page shows orgs and
people merged into one "On X / Twitter" section, orgs first.

``@elder_plinius`` (Pliny) is seeded **disabled** — sources.md flags it as an
adversarial jailbreak/prompt-injection source to isolate from agents with tool
access. Enable it deliberately if you want it (and keep it away from the
web_search-tool-using revise pass).
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news.models import Source, SourceCursor, SourceType

# (handle, display name).  Handles verified in sources.md on 2026-05-31 — a few
# don't match the person's name (e.g. Eli Tyre → @EpistemicHope), so they're
# pinned here rather than derived. An entry's comment says who the account is
# and why its row is shaped as it is, never the history of how it was added;
# the editorial decision log keeps that (tests/test_x_sources.py checks).
X_ACCOUNTS: list[tuple[str, str]] = [
    ("logangraham", "Logan Graham"),
    # NOTE the handle: @RyanPGreenblatt (seeded May 2026) does not exist —
    # oEmbed 404s the profile, so that row could never resolve a user_id and
    # never ingested a post. @RyanGreenblatt is the canonical handle (verified
    # via oEmbed against his 2026-08-11 status, 2026-08-14).
    ("RyanGreenblatt", "Ryan Greenblatt"),
    ("ChrisPainterYup", "Chris Painter"),
    ("eli_lifland", "Eli Lifland"),
    ("trq212", "Thariq Shihipar"),
    ("hlntnr", "Helen Toner"),
    ("jkcarlsmith", "Joe Carlsmith"),
    ("peterwildeford", "Peter Wildeford"),
    ("bcherny", "Boris Cherny"),
    ("ESYudkowsky", "Eliezer Yudkowsky"),
    ("JeffDean", "Jeff Dean"),
    ("littmath", "Daniel Litt"),
    ("OfficialLoganK", "Logan Kilpatrick"),
    ("alexalbert__", "Alex Albert"),
    ("drew_bent", "Drew Bent"),
    ("_sholtodouglas", "Sholto Douglas"),
    ("NeelNanda5", "Neel Nanda"),
    ("amanrsanger", "Aman Sanger"),
    ("ShaneLegg", "Shane Legg"),
    ("DKokotajlo", "Daniel Kokotajlo"),
    ("Miles_Brundage", "Miles Brundage"),
    ("deanwball", "Dean W. Ball"),
    ("KatjaGrace", "Katja Grace"),
    ("tobyordoxford", "Toby Ord"),
    ("NoamShazeer", "Noam Shazeer"),
    ("EpistemicHope", "Eli Tyre"),
    ("EvanHub", "Evan Hubinger"),
    ("ch402", "Chris Olah"),
    ("ID_AA_Carmack", "John Carmack"),
    ("janleike", "Jan Leike"),
    ("ajeya_cotra", "Ajeya Cotra"),
    ("karpathy", "Andrej Karpathy"),
    ("nabla_theta", "Leo Gao"),
    # @DavidSKrueger retired 2026-09-11 (see X_RETIRED_SOURCE_KEYS).
    ("robertwiblin", "Rob Wiblin"),
    # @RichardMCNgo retired 2026-11-06 (see X_RETIRED_SOURCE_KEYS).
    ("AmandaAskell", "Amanda Askell"),
    ("jackclarkSF", "Jack Clark"),
    ("So8res", "Nate Soares"),
    ("fchollet", "François Chollet"),
    # Sequent co-founder & Chief Scientist; ex-UK AISI Chief Scientist,
    # ex-DeepMind/OpenAI. Handle verified via naml.us (his site), Jun 2026.
    ("geoffreyirving", "Geoffrey Irving"),
    # Accounts added since launch.
    # roon's employer is also stated by two prompts (absent news that he has
    # left): step 6 of the assembly prompt and the revise prompt's quick-takes
    # rule. If he leaves OpenAI, change both with this line;
    # ``test_roon_is_an_openai_employee_on_the_reviewers_word`` pins them.
    ("tszzl", "roon"),                       # OpenAI researcher
    ("labenz", "Nathan Labenz"),             # Cognitive Revolution host / AI scout
    ("mkratsios47", "Michael Kratsios"),     # OSTP Director — primary US AI-policy voice
    ("allTheYud", "Eliezer Yudkowsky (alt)"), # the account he actively posts
                                             # from. His @ESYudkowsky row stays
                                             # seeded: an idle account returns
                                             # no posts, and X bills per post.
    ("MaskedTorah", "Drake Thomas"),         # Anthropic alignment researcher
    ("AndrewCritchPhD", "Andrew Critch"),    # AI-safety researcher (ex-MIRI/CHAI)
    ("joshua_saxe", "Joshua Saxe"),          # AI-security researcher (Meta) —
                                             # the cyber lens
    ("__alpoge__", "Levent Alpöge"),         # mathematician; AI-for-math takes
    ("bshlgrs", "Buck Shlegeris"),           # Redwood Research CEO
    ("_NathanCalvin", "Nathan Calvin"),      # AI-policy counsel
    ("CRSegerie", "Charbel-Raphaël Segerie"),# CeSIA (AI-safety centre) director
    ("maksym_andr", "Maksym Andriushchenko"),# AI-safety researcher
    ("MicahCarroll", "Micah Carroll"),       # AI researcher (monitorability)
    ("_robertkirk", "Robert Kirk"),          # UK AISI (per his own post)
    ("thlarsen", "Thomas Larsen"),           # AI Futures Project
    ("saprmarks", "Samuel Marks"),           # Anthropic alignment researcher
    ("polynoamial", "Noam Brown"),           # OpenAI researcher (reasoning)
    ("Marcus_J_W", "Marcus Williams"),       # OpenAI, monitoring
    # His threads are the first-party channel for a steady stream of
    # alignment papers (emergent misalignment, situational awareness).
    ("OwainEvans_UK", "Owain Evans"),        # Truthful AI — alignment researcher
    ("1a3orn", "1a3orn"),                    # independent commentator
    ("dioscuri", "Henry Shevlin"),           # philosopher (AI minds)
    # Capped like every account: X_MAX_TWEETS_PER_ACCOUNT (100) x $0.005 is
    # at most ~$0.50 a day.
    ("AndrewCurran_", "Andrew Curran"),      # AI news + commentary
    ("KelseyTuoc", "Kelsey Piper"),          # journalist — AI policy + safety
    # No affiliation is claimed for the next three (none verified, or
    # pseudonymous).
    ("SydneyVonArx", "Sydney Von Arx"),      # AI-safety commentary — agent behaviour
    ("industriaalist", "Samip"),             # backprop-free training speedrun posts
    ("tomekkorbak", "Tomek Korbak"),         # AI-safety research posts
    # Both pseudonymous, so no affiliation is claimed. Janus's display name
    # is a stylised spelling that ``x.clean_display_name`` reduces to "jnus",
    # so the name is seeded in plain letters, and the row reads originals and
    # quotes only (X_ACCOUNT_CONFIG below): the account is taken to reply far
    # more than it posts.
    ("repligate", "Janus"),                  # model behaviour + welfare commentary
    ("Sauers_", "Sauers"),                   # small experiments on what models
                                             # do and prefer
    # Pseudonymous; "Jai" is the account's own display name and no
    # affiliation is claimed. Reads originals and quotes only
    # (X_ACCOUNT_CONFIG below): how much the account replies is not measured.
    ("Laneless_", "Jai"),                    # alignment arguments + commentary
                                             # on lab safety decisions
    # Frontier-lab leadership — CEOs / CTOs of the major labs & compute companies
    # (verified Jun 2026). Anthropic CTO Rahul Patil, NVIDIA CEO Jensen Huang, and
    # NVIDIA CTO Michael Kagan have no public X account, so they're absent here.
    # OpenAI has no single company-wide CTO since Mira Murati's 2024 departure;
    # Vijaye Raji is CTO of Applications (the closest current title).
    # @sama and @elonmusk were removed (see X_RETIRED_SOURCE_KEYS).
    ("DarioAmodei", "Dario Amodei"),        # Anthropic — CEO
    ("vijayeraji", "Vijaye Raji"),          # OpenAI — CTO, Applications
    ("demishassabis", "Demis Hassabis"),    # Google DeepMind — CEO
    ("koraykv", "Koray Kavukcuoglu"),       # Google DeepMind — CTO
    ("Gwynne_Shotwell", "Gwynne Shotwell"), # SpaceX — President & COO
    # Chief scientists / founders whose posts are primary technical
    # statements, not promotion; both post rarely (an idle row bills nothing).
    ("ilyasut", "Ilya Sutskever"),          # Safe Superintelligence — co-founder
    ("merettm", "Jakub Pachocki"),          # OpenAI — Chief Scientist
    # Meta was the one major lab with nobody in this block.
    ("alexandr_wang", "Alexandr Wang"),     # Meta — Chief AI Officer
    ("Sam_McCandlish", "Sam McCandlish"),   # Anthropic, RSP (the maintainer's words)
]

# Official lab / company / product accounts (not individuals), seeded enabled.
# @grok (the chatbot) is left out as a news source: it's reply-noise, not
# announcements.
X_ORG_ACCOUNTS: list[tuple[str, str]] = [
    ("AnthropicAI", "Anthropic"),
    ("claudeai", "Claude"),
    ("OpenAI", "OpenAI"),
    ("GoogleDeepMind", "Google DeepMind"),
    ("xai", "xAI"),
    ("SpaceX", "SpaceX"),
    ("nvidia", "NVIDIA"),
    ("nvidianewsroom", "NVIDIA Newsroom"),
    ("SemiAnalysis_", "SemiAnalysis"),
    # Vals AI — independent benchmark/evaluation firm. vals.ai has no feed or
    # blog index (probed /feed, /blog 2026-09-18 — 404; the home page is a
    # 1.4 MB app shell), so the account is the pollable channel.
    ("ValsAI", "Vals AI"),
    # Fireside Alpha — an account that posts interview and podcast clips with
    # the speaker's words transcribed. Unlike a news aggregator, what it
    # relays (what a principal said in an interview) reaches us from no polled
    # source. The read is capped at X_MAX_TWEETS_PER_ACCOUNT, at most ~$0.50
    # a day.
    ("firesidealpha", "Fireside Alpha"),
    # Two organisations whose sites we already poll (`goodfire_research`;
    # `epoch`, `epoch_latest`) and whose X posts carry what a site row
    # cannot: Goodfire's launch threads (step 4 links an organisation's own
    # thread only when it is in the day's material) and Epoch's benchmark
    # runs and charts published only as posts. Each read is capped like every
    # account (at most ~$0.50 a day).
    ("GoodfireAI", "Goodfire"),
    ("EpochAIResearch", "Epoch AI"),
]

# Per-account adapter options, set on the row's ``config`` (keys as the X
# adapter reads them; a handle here must be in one of the lists above): at
# insert, and on a row already in the database at every sync, which keeps
# the row's other keys (``user_id`` among them). ``exclude`` overrides
# ``config.X_DEFAULT_EXCLUDE``: "replies,retweets" reads originals and quotes
# only (a quote tweet is an original post with a quoted one attached, so no
# exclude drops it). Billing is per post returned and the default keeps
# replies, so an account that mostly replies would fill the per-account cap
# every morning and lose its oldest posts. Andrew Curran since 2026-12-05:
# the digest uses his originals and quotes, and replies were 362 of the 413
# he wrote in the week to 12-04, filling the 100-post cap on 11-30.
# Deleting an entry leaves its keys on the row: to read an account's replies
# again, set its exclude to the default's value here instead.
X_ACCOUNT_CONFIG: dict[str, dict[str, str]] = {
    "repligate": {"exclude": "replies,retweets"},
    "AndrewCurran_": {"exclude": "replies,retweets"},
    "Laneless_": {"exclude": "replies,retweets"},
}

# Seeded disabled — adversarial source (see module docstring / sources.md).
X_ACCOUNTS_DISABLED: list[tuple[str, str]] = [
    ("elder_plinius", "Pliny the Liberator"),
]

# Source keys for handles that used to be seeded and were removed. Seeding is
# keyed inserts, so on an already-provisioned DB the row lingers and keeps
# being polled (and billed) — force-disable it, mirroring seed.py's
# RETIRED_SOURCE_KEYS. sama/elonmusk: dropped from the followed accounts
# (editorial call, Jun 2026). x_ryanpgreenblatt: mistyped handle that never
# existed — replaced by x_ryangreenblatt (2026-08-14); the dead row
# never resolved, but retire it so it stops error-logging every run.
# x_davidskrueger (Sep 2026) and x_richardmcngo (Nov 2026): retired by
# editorial call; one review click re-adds either. The eleven retired
# 2026-12-05 had no post in any story, card or release line in the 56 days
# to 12-04, and X bills per post read. To re-add one, move its pair back from
# X_ACCOUNTS_RETIRED and its key out of here: that seeds it on a fresh DB, but
# a provisioned DB keeps the disabled row (seeding never re-enables one), so
# production also needs its `enabled` set back, a write by hand.
X_RETIRED_SOURCE_KEYS: set[str] = {
    "x_sama", "x_elonmusk", "x_ryanpgreenblatt", "x_davidskrueger",
    "x_richardmcngo",
    "x_ericzakariasson", "x_daniel_271828", "x_bogdanionutcir2",
    "x_catherineols", "x_thsottiaux", "x_fiorastarlight", "x_robertskmiles",
    "x_willdepue", "x_jeffladish", "x_clementdelangue", "x_dylan522p",
}


# (handle, display name) of the retired accounts, as each was seeded. Names
# only: sent editions still carry their posts, and ``seeded_name`` keeps
# crediting them the way a followed account is credited. Never seeded again.
X_ACCOUNTS_RETIRED: list[tuple[str, str]] = [
    ("sama", "Sam Altman"),
    ("elonmusk", "Elon Musk"),
    ("DavidSKrueger", "David Krueger"),
    ("RichardMCNgo", "Richard Ngo"),
    ("ericzakariasson", "Eric Zakariasson"),
    ("daniel_271828", "Daniel Eth"),
    ("BogdanIonutCir2", "Bogdan Ionut Cirstea"),
    ("catherineols", "Catherine Olsson"),
    ("thsottiaux", "Tibo Sottiaux"),
    ("FioraStarlight", "Fiora Starlight"),
    ("robertskmiles", "Rob Miles"),
    ("willdepue", "Will Depue"),
    ("JeffLadish", "Jeffrey Ladish"),
    ("ClementDelangue", "Clem Delangue"),
    ("dylan522p", "Dylan Patel"),
]


def _source_key(handle: str) -> str:
    return f"x_{handle.lower()}"


_NAMES_BY_HANDLE: dict[str, str] = {}


def seeded_name(handle: str | None) -> str | None:
    """The display name WE gave an X account (any list above, retired ones
    included), by handle, case-insensitively; None for an account we never
    seeded. Our own text, so the attribution line (``digest.x_author_name``)
    can print it for a post that reached us by any path, and for a stored
    card, which has no Source row to ask."""
    if not _NAMES_BY_HANDLE:
        for h, name in (*X_ACCOUNTS_RETIRED, *X_ACCOUNTS_DISABLED, *X_ACCOUNTS,
                        *X_ORG_ACCOUNTS):
            _NAMES_BY_HANDLE[h.lower()] = name
    return _NAMES_BY_HANDLE.get((handle or "").lower())


def _specs() -> list[dict]:
    specs = [
        {"handle": h, "name": f"{name} (X)", "enabled": True}
        for h, name in X_ORG_ACCOUNTS
    ]
    specs += [
        {"handle": h, "name": f"{name} (X)", "enabled": True} for h, name in X_ACCOUNTS
    ]
    specs += [
        {"handle": h, "name": f"{name} (X)", "enabled": False}
        for h, name in X_ACCOUNTS_DISABLED
    ]
    return specs


async def ensure_x_sources_seeded(session: AsyncSession) -> int:
    """Insert any missing X sources (idempotent, by key). Returns # inserted.

    Offline: stores only the handle in config; ``user_id`` is filled later by the
    ``--resolve`` pass (the adapter also resolves on the fly if it's still empty).
    Rows whose key is in ``X_RETIRED_SOURCE_KEYS`` are force-disabled (a removed
    account would otherwise keep being polled on an already-provisioned DB), and
    an existing row gets its ``X_ACCOUNT_CONFIG`` keys (the deploy runs this, so
    a change there reaches production without a hand edit of the row).
    """
    existing = {
        s.key: s for s in (await session.execute(select(Source))).scalars().all()
    }
    inserted = 0
    for spec in _specs():
        key = _source_key(spec["handle"])
        if key in existing:
            src = existing[key]
            want = X_ACCOUNT_CONFIG.get(spec["handle"], {})
            have = dict(src.config or {})
            if any(have.get(k) != v for k, v in want.items()):
                src.config = {**have, **want}  # a new dict, so the JSON change is saved
            continue
        src = Source(
            key=key,
            name=spec["name"],
            type=str(SourceType.X),
            url=f"https://x.com/{spec['handle']}",
            enabled=spec["enabled"],
            config={"handle": spec["handle"],
                    **X_ACCOUNT_CONFIG.get(spec["handle"], {})},
        )
        session.add(src)
        await session.flush()
        session.add(SourceCursor(source_id=src.id))
        inserted += 1
    for key in X_RETIRED_SOURCE_KEYS:
        src = existing.get(key)
        if src is not None and src.enabled:
            src.enabled = False
    return inserted
