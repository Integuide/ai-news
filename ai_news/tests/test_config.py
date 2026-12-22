"""Tests for ai_news.config — port detection + helpers."""

import re
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from ai_news import config


def test_port_base_is_ai_news_prefix():
    assert config.PORT_BASE == 8300


def test_parse_archive_floor():
    # unset/blank → no floor (show everything); valid ISO → date; junk → None + no raise
    assert config._parse_archive_floor(None) is None
    assert config._parse_archive_floor("") is None
    assert config._parse_archive_floor("  ") is None
    assert config._parse_archive_floor("2026-06-14") == date(2026, 6, 14)
    assert config._parse_archive_floor("not-a-date") is None


def test_get_port_from_branch_claude_n(monkeypatch):
    def fake_run(*args, **kwargs):
        class R:
            returncode = 0
            stdout = "0531a_claude_2\n"
        return R()

    monkeypatch.setattr(config.subprocess, "run", fake_run)
    assert config._get_port_from_branch() == 8320


def test_get_port_from_branch_master_default(monkeypatch):
    def fake_run(*args, **kwargs):
        class R:
            returncode = 0
            stdout = "master\n"
        return R()

    monkeypatch.setattr(config.subprocess, "run", fake_run)
    assert config._get_port_from_branch() == 8301


def test_get_port_from_branch_git_failure(monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("no git")

    monkeypatch.setattr(config.subprocess, "run", boom)
    assert config._get_port_from_branch() == 8301


def test_has_llm(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", None)
    assert config.has_llm() is False
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "sk-ant-xyz")
    assert config.has_llm() is True


def test_default_model_for_stage(monkeypatch):
    # Bulk scoring + the search scouts on Sonnet 5.6 (near-Opus quality at a
    # fraction of the price on the token-heavy stages), the editorial calls
    # (assembly/revise/check-ins/Vibes) on MODEL_EDITORIAL (Opus 5.6 since
    # 2026-12-22; Fable 5.2 before, now the rollback target); Opus 4.8
    # survives only as the refusal/outage fallback. The
    # same in every environment since 2026-10-08 (dev/staging/test ran Haiku
    # before), so the function takes no environment at all.
    assert config.MODEL_SONNET == "claude-sonnet-5-6"
    assert config._default_model_for_stage("scoring") == config.MODEL_SONNET
    assert config._default_model_for_stage("search") == config.MODEL_SONNET
    assert config._default_model_for_stage("assembly") == config.MODEL_EDITORIAL
    assert config.MODEL_EDITORIAL == config.MODEL_OPUS_5_6 == "claude-opus-5-6"
    assert config.MODEL_FABLE == "claude-fable-5-2"
    # Default stage (scoring) keeps the one-arg call shape working.
    assert config._default_model_for_stage() == config.MODEL_SONNET
    # AI_DEFAULT_MODEL puts every stage on one model (a cheap run off prod).
    monkeypatch.setattr(config, "DEFAULT_MODEL_OVERRIDE", "claude-haiku-5-5")
    for st in ("scoring", "search", "assembly"):
        assert config._default_model_for_stage(st) == "claude-haiku-5-5"
    monkeypatch.setattr(config, "DEFAULT_MODEL_OVERRIDE", "")
    # Haiku is an override target only (no stage defaults to it).
    assert config.MODEL_HAIKU == "claude-haiku-5-5"
    assert config.MODEL_HAIKU not in {
        config._default_model_for_stage(st) for st in ("scoring", "search", "assembly")}


def test_env_bool(monkeypatch):
    monkeypatch.delenv("AINEWS_TEST_FLAG", raising=False)
    assert config._env_bool("AINEWS_TEST_FLAG", True) is True
    assert config._env_bool("AINEWS_TEST_FLAG", False) is False
    for truthy in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("AINEWS_TEST_FLAG", truthy)
        assert config._env_bool("AINEWS_TEST_FLAG", False) is True
    for falsy in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("AINEWS_TEST_FLAG", falsy)
        assert config._env_bool("AINEWS_TEST_FLAG", True) is False


def test_batching_defaults_off_outside_production(monkeypatch):
    """Models match production everywhere, but batching stays production-only:
    a dev dry run shouldn't block on the batch queue for a 50% discount.

    Tests the resolution directly rather than the module-level constants, so a
    developer with ENVIRONMENT=production in their own .env can't make this
    flaky (the constants are frozen at import time from whatever the env was
    then).
    """
    monkeypatch.delenv("AI_SCORING_USE_BATCH", raising=False)
    monkeypatch.delenv("AI_ASSEMBLY_USE_BATCH", raising=False)
    for env in ("development", "staging", "test", ""):
        is_prod = env == "production"
        assert config._env_bool("AI_SCORING_USE_BATCH", is_prod) is False
        assert config._env_bool("AI_ASSEMBLY_USE_BATCH", is_prod) is False


# --- Editorial timezone / edition date ---------------------------------------
# These test the resolver + helper directly (not the import-time constants), so
# a developer with EDITORIAL_TIMEZONE in their own .env can't make them flaky —
# same stance as test_batching_defaults_off_outside_production.


@pytest.fixture
def _sydney(monkeypatch):
    """Pin the editorial calendar to the default (Sydney) for boundary tests."""
    monkeypatch.setattr(config, "EDITORIAL_TZ", ZoneInfo("Australia/Sydney"))


def test_editorial_tz_default_is_sydney(monkeypatch):
    monkeypatch.delenv("EDITORIAL_TIMEZONE", raising=False)
    assert config._editorial_tz_from_env().key == "Australia/Sydney"


def test_editorial_tz_env_override(monkeypatch):
    monkeypatch.setenv("EDITORIAL_TIMEZONE", "Europe/London")
    assert config._editorial_tz_from_env().key == "Europe/London"


def test_editorial_tz_invalid_falls_back(monkeypatch, caplog):
    """A typo'd zone must not crash config import — log + default calendar."""
    monkeypatch.setenv("EDITORIAL_TIMEZONE", "Mars/Olympus_Mons")
    with caplog.at_level("ERROR", logger="ai_news.config"):
        tz = config._editorial_tz_from_env()
    assert tz.key == "Australia/Sydney"
    assert "EDITORIAL_TIMEZONE" in caplog.text


def test_effort_knob_rejects_an_unknown_level(monkeypatch, caplog):
    """An unknown effort level is a 400 on the editorial call and on its
    failover, which degraded assembly to the stub with nothing naming the
    knob. A typo now falls back to the default, loudly."""
    monkeypatch.setenv("AI_ASSEMBLY_EFFORT", "meduim")
    with caplog.at_level("WARNING", logger="ai_news.config"):
        assert config._effort_env("AI_ASSEMBLY_EFFORT") == "high"
    assert "AI_ASSEMBLY_EFFORT" in caplog.text and "meduim" in caplog.text


def test_effort_knob_accepts_every_level_and_the_empty_opt_out(monkeypatch, caplog):
    for level in config.EFFORT_LEVELS:
        monkeypatch.setenv("AI_REVISE_EFFORT", f" {level.upper()} ")
        assert config._effort_env("AI_REVISE_EFFORT") == level
    monkeypatch.setenv("AI_REVISE_EFFORT", "")  # "" = the model's own default
    with caplog.at_level("WARNING", logger="ai_news.config"):
        assert config._effort_env("AI_REVISE_EFFORT") == ""
    assert not caplog.text
    monkeypatch.delenv("AI_REVISE_EFFORT")
    assert config._effort_env("AI_REVISE_EFFORT") == "high"


def test_assembly_and_revise_run_at_xhigh_by_default(monkeypatch, caplog):
    """The maintainer's yes, 2026-12-05 (docs/editorial.md#effort): assembly
    and revise at xhigh; check-ins, Vibes and corrections still at high (a
    correction has its own knob, so the move left its 240 s pass alone). A
    typo in the knob falls back to the knob's own default, not to high. The
    search tier is at medium and the funding read at low since Sonnet 5.6."""
    import re
    from pathlib import Path

    src = Path(config.__file__).read_text()
    for knob, level in (("ASSEMBLY", "xhigh"), ("REVISE", "xhigh"),
                        ("CHECKIN", "high"), ("VIBES", "high"),
                        ("CORRECTION", "high"), ("SEARCH_TIER", "medium"),
                        ("FUNDING_READ", "low")):
        m = re.search(rf'^{knob}_EFFORT = _effort_env\("AI_{knob}_EFFORT"(?:, "(\w+)")?\)$',
                      src, re.M)
        assert m, knob
        assert (m.group(1) or "high") == level, knob
    monkeypatch.setenv("AI_ASSEMBLY_EFFORT", "xhihg")
    with caplog.at_level("WARNING", logger="ai_news.config"):
        assert config._effort_env("AI_ASSEMBLY_EFFORT", "xhigh") == "xhigh"
    assert "xhihg" in caplog.text


def test_editorial_today_scheduled_run_is_next_sydney_day(_sydney):
    """The 07:30-Sydney preview timer fires at ~21:30 UTC the PREVIOUS day —
    the edition is stamped with the Sydney date, not yesterday's UTC date."""
    run_start = datetime(2026, 6, 12, 21, 30, tzinfo=timezone.utc)  # 07:30 Jun 13 AEST
    assert config.editorial_today(run_start) == date(2026, 6, 13)


def test_editorial_today_same_sydney_day_across_utc_midnight(_sydney):
    """A 23:00 UTC run and an 01:00 UTC run the next UTC day are the same
    Sydney morning — both stamp the SAME edition date, so the same-run_date
    guards see one day, not a phantom collision with the next edition."""
    a = config.editorial_today(datetime(2026, 6, 12, 23, 0, tzinfo=timezone.utc))  # 09:00 AEST
    b = config.editorial_today(datetime(2026, 6, 13, 1, 0, tzinfo=timezone.utc))   # 11:00 AEST
    assert a == b == date(2026, 6, 13)


def test_editorial_today_mid_utc_day_unchanged(_sydney):
    # 13:00 UTC = 23:00 AEST — still the same calendar day in both zones.
    assert config.editorial_today(
        datetime(2026, 6, 12, 13, 0, tzinfo=timezone.utc)
    ) == date(2026, 6, 12)


def test_editorial_today_naive_now_treated_as_utc(_sydney):
    # A SQLite round-trip hands back naive datetimes; treat them as UTC.
    assert config.editorial_today(datetime(2026, 6, 12, 21, 30)) == date(2026, 6, 13)


def test_editorial_today_respects_overridden_zone(monkeypatch):
    """EDITORIAL_TIMEZONE changes the calendar the helper computes on."""
    monkeypatch.setenv("EDITORIAL_TIMEZONE", "UTC")
    monkeypatch.setattr(config, "EDITORIAL_TZ", config._editorial_tz_from_env())
    assert config.editorial_today(
        datetime(2026, 6, 12, 21, 30, tzinfo=timezone.utc)
    ) == date(2026, 6, 12)


def test_is_sqlite(monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", "sqlite+aiosqlite:///x.db")
    assert config.is_sqlite() is True
    monkeypatch.setattr(config, "DATABASE_URL", "postgresql://u:p@h/db")
    assert config.is_sqlite() is False


def test_is_sqlite_none_safe(monkeypatch):
    # With no DATABASE_URL set, is_sqlite() must not blow up on None.
    monkeypatch.setattr(config, "DATABASE_URL", None)
    assert config.is_sqlite() is False


def test_require_database_raises_without_url(monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", None)
    with pytest.raises(config.ConfigError, match="DATABASE_URL"):
        config.require_database()


def test_require_database_returns_url_when_set(monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", "postgresql://u:p@h/db")
    assert config.require_database() == "postgresql://u:p@h/db"


def test_require_llm_raises_without_key(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", None)
    with pytest.raises(config.ConfigError, match="ANTHROPIC_API_KEY"):
        config.require_llm()


def test_require_llm_returns_key_when_set(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "sk-ant-xyz")
    assert config.require_llm() == "sk-ant-xyz"


# --- Knob parsing + import-time normalisation ---------------------------------


def test_parse_checkin_lookbacks():
    default = [(30, "30 Days On"), (183, "Six Months On")]
    # unset / blank → the default pair
    assert config._parse_checkin_lookbacks(None) == default
    assert config._parse_checkin_lookbacks("  ") == default
    # a custom list, whitespace-tolerant
    assert config._parse_checkin_lookbacks(" 7:One Week On , 90:A Quarter On ") == [
        (7, "One Week On"), (90, "A Quarter On"),
    ]
    # malformed / non-positive / unlabelled / duplicate-day entries are skipped
    assert config._parse_checkin_lookbacks("x:Bad,0:Zero,30:,30:First,30:Dup,60:OK") == [
        (30, "First"), (60, "OK"),
    ]
    # nothing usable → the default pair, never an empty feature
    assert config._parse_checkin_lookbacks("junk,more junk") == default


def _config_under_env(env: dict[str, str], expr: str) -> str:
    """Import ai_news.config in a fresh interpreter with ``env`` set and print
    ``expr``. The normalisations run at import time on module constants, so
    monkeypatching the loaded module can't exercise them — a subprocess can.
    (load_dotenv never overrides variables already in the environment, so a
    developer's .env can't leak into these.)"""
    import os
    import subprocess
    import sys

    from pathlib import Path

    proc = subprocess.run(
        [sys.executable, "-c", f"from ai_news import config; print({expr})"],
        cwd=str(Path(__file__).resolve().parent.parent),
        env={**os.environ, **env},
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def test_issue_envelope_normalised_at_import():
    """A typo'd env can never make the assembly prompt self-contradictory:
    1 <= MIN <= TARGET <= MAX is guaranteed whatever the three values say."""
    expr = "(config.ISSUE_MIN_ITEMS, config.ISSUE_TARGET_ITEMS, config.ISSUE_MAX_ITEMS)"
    # MIN > MAX and TARGET below MIN: MIN wins, MAX rises to MIN, TARGET clamps up.
    assert _config_under_env(
        {"ISSUE_MIN_ITEMS": "9", "ISSUE_TARGET_ITEMS": "2", "ISSUE_MAX_ITEMS": "4"}, expr
    ) == "(9, 9, 9)"
    # MIN of 0 floors to 1; TARGET above MAX clamps down.
    assert _config_under_env(
        {"ISSUE_MIN_ITEMS": "0", "ISSUE_TARGET_ITEMS": "50", "ISSUE_MAX_ITEMS": "10"}, expr
    ) == "(1, 10, 10)"
    # Sane values pass through untouched.
    assert _config_under_env(
        {"ISSUE_MIN_ITEMS": "1", "ISSUE_TARGET_ITEMS": "3", "ISSUE_MAX_ITEMS": "10"}, expr
    ) == "(1, 3, 10)"


def test_revise_caps_never_below_their_assembly_caps():
    """The reviewer's explicit-list channel must not truncate below the editor's
    daily cap (QUICK_TAKES_REVISE_MAX >= QUICK_TAKES_MAX, and likewise the
    blurb inline-link headroom)."""
    assert _config_under_env(
        {"AI_QUICK_TAKES_MAX": "8", "AI_QUICK_TAKES_REVISE_MAX": "2"},
        "config.QUICK_TAKES_REVISE_MAX",
    ) == "8"
    assert _config_under_env(
        {"AI_BLURB_MAX_INLINE_LINKS": "5", "AI_BLURB_REVISE_MAX_INLINE_LINKS": "1"},
        "config.BLURB_REVISE_MAX_INLINE_LINKS",
    ) == "5"
    # And the operator's 0 kill switch survives (revise headroom is 0 too).
    assert _config_under_env(
        {"AI_BLURB_MAX_INLINE_LINKS": "0", "AI_BLURB_REVISE_MAX_INLINE_LINKS": "4"},
        "config.BLURB_REVISE_MAX_INLINE_LINKS",
    ) == "4"


def test_the_funding_search_agent_is_on_by_default(monkeypatch):
    """The maintainer's yes, 2026-12-08 (docs/editorial.md, Funding and
    Fellowships cost): the search agent was merged off and runs by default
    since. Read from the source, so a developer's own .env can't decide
    this test; the env var still turns it off."""
    src = Path(config.__file__).read_text()
    assert re.search(
        r'^FUNDING_SCOUT_ENABLED = _env_bool\("AI_FUNDING_SCOUT_ENABLED", True\)$',
        src, re.M)
    for off in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("AI_FUNDING_SCOUT_ENABLED", off)
        assert config._env_bool("AI_FUNDING_SCOUT_ENABLED", True) is False, off
    monkeypatch.delenv("AI_FUNDING_SCOUT_ENABLED")
    assert config._env_bool("AI_FUNDING_SCOUT_ENABLED", True) is True


def test_quick_take_caps_default_to_seven_and_twelve():
    """Retro 2026-11-27: the daily cap went 5 -> 7, and the reviewer's cap
    10 -> 12 so a reply still has five cards of room above a full draft."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    unset = {"AI_QUICK_TAKES_MAX", "AI_QUICK_TAKES_REVISE_MAX"}
    clean = {k: v for k, v in os.environ.items() if k not in unset}
    proc = subprocess.run(
        [sys.executable, "-c",
         "from ai_news import config;"
         " print(config.QUICK_TAKES_MAX, config.QUICK_TAKES_REVISE_MAX)"],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=clean, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "7 12"


def test_manifold_count_knobs_floored():
    """MANIFOLD_POLL_CONCURRENCY sizes an asyncio.Semaphore — 0 would never
    admit a poll and hang the daily run without raising; the count knobs end up
    as list slices, where a negative silently keeps all-but-the-last-N."""
    assert _config_under_env(
        {"MANIFOLD_POLL_CONCURRENCY": "0", "MANIFOLD_MAX_TRACKED": "-3",
         "MANIFOLD_FEATURED_COUNT": "-1", "MANIFOLD_MAX_EXPLAIN_PER_RUN": "-9"},
        "(config.MANIFOLD_POLL_CONCURRENCY, config.MANIFOLD_MAX_TRACKED, "
        "config.MANIFOLD_FEATURED_COUNT, config.MANIFOLD_MAX_EXPLAIN_PER_RUN)",
    ) == "(1, 0, 0, 0)"
    # Same story for the dedup lookback: it becomes a SQL LIMIT, which Postgres
    # rejects when negative.
    assert _config_under_env(
        {"DEDUP_LOOKBACK_ISSUES": "-5"}, "config.DEDUP_LOOKBACK_ISSUES"
    ) == "0"


def test_parse_forwarded_allow_ips():
    # unset/blank → loopback only (nginx on the same box); a comma list is
    # trimmed and kept in order; a literal "*" survives (uvicorn's trust-all).
    assert config._parse_forwarded_allow_ips(None) == ["127.0.0.1"]
    assert config._parse_forwarded_allow_ips("") == ["127.0.0.1"]
    assert config._parse_forwarded_allow_ips(" , ") == ["127.0.0.1"]
    assert config._parse_forwarded_allow_ips(" 10.0.0.1 , ::1 ,192.168.0.0/16") == [
        "10.0.0.1", "::1", "192.168.0.0/16",
    ]
    assert config._parse_forwarded_allow_ips("*") == ["*"]


def test_reply_grace_default_matches_every_place_it_is_declared():
    """The shipped grace default and every file that restates it must agree.

    Three files can override this module's default on a real droplet, and each
    is a silent-rollback trap of the kind CLAUDE.md flags for the model pins:

    - ``deploy/env.production.template`` — what an operator copies onto the box.
    - ``scripts/setup_droplet.sh``'s ``resolve`` fallback — what actually lands
      in ``.env`` on a freshly provisioned droplet, so arguably the more
      important of the two.
    - ``.env.example`` — what a new contributor reads as the truth.

    The grace is one half of the reply→send latency (the tick cadence is the
    other), so a stale value here quietly restores the slow morning this was
    changed to fix. The 2026-09-05 auto-review caught exactly this: the first
    pass updated the template and missed the other two.
    """
    root = Path(__file__).resolve().parent.parent
    declared: dict[str, list[str]] = {}

    # The droplet side (the template and setup_droplet.sh) is private: the
    # public copy checks the other two declarations against each other.
    if (root / "deploy" / "env.production.template").exists():
        template = (root / "deploy" / "env.production.template").read_text()
        declared["env.production.template"] = [
            line.split("=", 1)[1].split("#", 1)[0].strip()
            for line in template.splitlines()
            if line.startswith("REVIEW_REPLY_GRACE_MINUTES=")
        ]

        # setup_droplet.sh: REVIEW_REPLY_GRACE_MINUTES="$(resolve REVIEW_REPLY_GRACE_MINUTES 2)"
        setup = (root / "scripts" / "setup_droplet.sh").read_text()
        declared["setup_droplet.sh"] = re.findall(
            r"resolve\s+REVIEW_REPLY_GRACE_MINUTES\s+(\d+)", setup
        )

    # .env.example carries it commented out, as the documented default.
    example = (root / ".env.example").read_text()
    declared[".env.example"] = re.findall(
        r"^#\s*REVIEW_REPLY_GRACE_MINUTES=(\d+)\s*$", example, re.MULTILINE
    )

    # The shipped default is read out of config.py's SOURCE, not the imported
    # module: a REVIEW_REPLY_GRACE_MINUTES in a local .env (load_dotenv runs at
    # import) would otherwise fail this for a reason unrelated to the tripwire.
    src = (root / "ai_news" / "config.py").read_text()
    m = re.search(
        r'REVIEW_REPLY_GRACE_MINUTES\s*=\s*int\(os\.getenv\("REVIEW_REPLY_GRACE_MINUTES",\s*"(\d+)"\)\)',
        src,
    )
    assert m, "config.py no longer declares REVIEW_REPLY_GRACE_MINUTES the way this test reads it"
    shipped = m.group(1)
    for where, values in declared.items():
        assert values == [shipped], (where, values)

    # A reply has to be able to overtake the 08:30 floor by a useful margin —
    # the whole point of the acceleration (2026-09-05: 5 min of grace plus a
    # missed 5-min tick put 9 of the 22 reply→inbox minutes into pure waiting).
    assert 0 <= config.REVIEW_REPLY_GRACE_MINUTES <= 3
