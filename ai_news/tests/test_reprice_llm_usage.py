"""Tests for scripts/reprice_llm_usage.py — re-deriving ``llm_usage.cost_usd``
from the raw counts after a price-table correction (first use: the Sonnet 5
rise scheduled for 2026-09-01 that Anthropic cancelled; #631)."""

import csv
import importlib.util
import io
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import select

from ai_news import config, db
from ai_news.llm import pricing
from ai_news.models import LlmUsage

_SPEC = importlib.util.spec_from_file_location(
    "reprice_llm_usage",
    Path(__file__).resolve().parent.parent / "scripts" / "reprice_llm_usage.py",
)
reprice_llm_usage = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(reprice_llm_usage)

_COUNTS = dict(input_tokens=1000, output_tokens=100, cache_read_tokens=5000,
               cache_write_tokens=200, web_search_requests=3, web_fetch_requests=1)


def _row(*, run_date, model, batch, cost_usd, stage="scoring"):
    return LlmUsage(run_date=run_date, stage=stage, model=model, batch=batch,
                    cost_usd=cost_usd, **_COUNTS)


def _at(*, batch, input_rate, output_rate):
    """What the row cost under a hypothetical $in/$out rate — the shape of the
    stale table (cache multipliers off base input, batch halves tokens, the
    search fee flat)."""
    per_mtok = (
        _COUNTS["input_tokens"] * input_rate
        + _COUNTS["output_tokens"] * output_rate
        + _COUNTS["cache_read_tokens"] * input_rate * 0.1
        + _COUNTS["cache_write_tokens"] * input_rate * 1.25
    )
    cost = per_mtok / 1_000_000 * (0.5 if batch else 1.0)
    return cost + _COUNTS["web_search_requests"] * pricing.WEB_SEARCH_COST_PER_REQUEST


def _true(model, *, batch, on):
    return pricing.compute_cost_usd(model, batch=batch, on=on, **_COUNTS)


async def _stored(session):
    # Drop the identity map first so the re-select reads what the DB holds,
    # not the in-memory attributes the script just assigned.
    session.expire_all()
    return {(r.model, r.run_date): r.cost_usd
            for r in (await session.execute(select(LlmUsage))).scalars()}


async def test_reprice_moves_only_the_mispriced_rows(session):
    over = _at(batch=True, input_rate=3.0, output_rate=15.0)
    right_sonnet = _true("claude-sonnet-5", batch=True, on=date(2026, 8, 20))
    right_fable = _true("claude-fable-5-1", batch=False, on=date(2026, 9, 5))
    session.add_all([
        # Recorded 2026-09-05 at the cancelled $3/$15 — the one to fix.
        _row(run_date=date(2026, 9, 5), model="claude-sonnet-5", batch=True, cost_usd=over),
        # Recorded at the intro/standard $2/$10 — already right, must not move.
        _row(run_date=date(2026, 8, 20), model="claude-sonnet-5", batch=True, cost_usd=right_sonnet),
        # A different family priced correctly — the search fee and the Fable
        # 5.1 cache-read multiplier both come through the recompute unchanged.
        _row(run_date=date(2026, 9, 5), model="claude-fable-5-1", batch=False,
             cost_usd=right_fable, stage="assembly"),
    ])
    await session.flush()
    assert over > _true("claude-sonnet-5", batch=True, on=date(2026, 9, 5))  # the stale table over-stated

    # Dry run: reported, nothing written.
    result = await reprice_llm_usage.reprice(session, apply=False)
    assert result["rows"] == 3 and result["changed"] == 1
    assert result["before"] == pytest.approx(over + right_sonnet + right_fable)
    fixed = _true("claude-sonnet-5", batch=True, on=date(2026, 9, 5))
    assert result["after"] == pytest.approx(fixed + right_sonnet + right_fable)
    assert set(result["by_model"]) == {"claude-sonnet-5"}
    assert result["by_model"]["claude-sonnet-5"] == pytest.approx((over, fixed))
    assert set(result["by_day"]) == {date(2026, 9, 5)}
    # The per-row audit trail names the one row, with exact (repr) floats.
    [change] = result["changes"]
    assert (change["model"], change["run_date"], change["stage"], change["batch"]) == (
        "claude-sonnet-5", "2026-09-05", "scoring", 1)
    assert float(change["cost_usd_before"]) == over
    assert float(change["cost_usd_after"]) == fixed
    assert (await _stored(session))[("claude-sonnet-5", date(2026, 9, 5))] == pytest.approx(over)

    # Apply: the one row moves, the others are byte-identical — read back
    # from the DB, not the identity map.
    result = await reprice_llm_usage.reprice(session, apply=True)
    await session.flush()
    assert result["changed"] == 1
    stored = await _stored(session)
    assert stored[("claude-sonnet-5", date(2026, 9, 5))] == pytest.approx(fixed)
    assert stored[("claude-sonnet-5", date(2026, 8, 20))] == right_sonnet
    assert stored[("claude-fable-5-1", date(2026, 9, 5))] == right_fable

    # Idempotent: a second pass finds nothing to do.
    again = await reprice_llm_usage.reprice(session, apply=True)
    assert again["changed"] == 0 and again["changes"] == []


async def test_reprice_since_bounds_the_scan(session):
    over = _at(batch=True, input_rate=3.0, output_rate=15.0)
    session.add_all([
        _row(run_date=date(2026, 9, 1), model="claude-sonnet-5", batch=True, cost_usd=over),
        _row(run_date=date(2026, 9, 8), model="claude-sonnet-5", batch=True, cost_usd=over),
    ])
    await session.flush()
    result = await reprice_llm_usage.reprice(session, apply=False, since=date(2026, 9, 5))
    assert result["rows"] == 1 and result["changed"] == 1
    assert set(result["by_day"]) == {date(2026, 9, 8)}


def test_repriced_cost_is_the_providers_own_formula():
    """The script must price a row exactly as ``_note_usage`` would have at
    record time — same function, same arguments, including ``on=run_date``."""
    row = _row(run_date=date(2026, 9, 5), model="claude-sonnet-5", batch=False, cost_usd=0.0)
    assert reprice_llm_usage.repriced_cost(row) == pytest.approx(
        pricing.compute_cost_usd("claude-sonnet-5", batch=False, on=date(2026, 9, 5), **_COUNTS)
    )


def test_report_orders_models_by_overstatement_and_days_ascending(capsys):
    """The dry-run print-out is what the operator reads before ``--apply``:
    total delta, the models with the biggest over-statement first, the days
    in order."""
    result = {
        "rows": 5, "changed": 3, "before": 10.0, "after": 7.5,
        "by_model": {"claude-haiku-4-5": (1.0, 0.9), "claude-sonnet-5": (9.0, 6.6)},
        "by_day": {date(2026, 9, 8): (4.0, 3.0), date(2026, 9, 1): (6.0, 4.5)},
        "changes": [],
    }
    reprice_llm_usage._report(result, apply=False)
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "5 row(s) scanned; would reprice 3"
    assert out[1].strip() == "total: $10.0000 -> $7.5000 (-2.5000)"
    assert out.index("  by model (changed rows only):") < out.index("  by editorial date (changed rows only):")
    models = [line.split()[0] for line in out if line.startswith("    claude-")]
    assert models == ["claude-sonnet-5", "claude-haiku-4-5"]  # biggest over-statement first
    days = [line.split()[0] for line in out if line.startswith("    2026-")]
    assert days == ["2026-09-01", "2026-09-08"]
    assert "$   9.0000 -> $   6.6000 (-2.4000)" in "".join(out)

    reprice_llm_usage._report({**result, "changed": 0, "changes": []}, apply=True)
    assert capsys.readouterr().out == "5 row(s) scanned; repriced 0\n"


def test_write_changes_csv_round_trips_the_old_cost():
    over = _at(batch=True, input_rate=3.0, output_rate=15.0)
    changes = [{"id": "abc", "run_date": "2026-09-05", "stage": "scoring", "model": "claude-sonnet-5",
                "batch": 1, "cost_usd_before": repr(over), "cost_usd_after": repr(0.5)}]
    buf = io.StringIO()
    reprice_llm_usage.write_changes_csv(changes, buf)
    [read] = list(csv.DictReader(io.StringIO(buf.getvalue())))
    assert list(read) == list(reprice_llm_usage.CHANGE_FIELDS)
    assert float(read["cost_usd_before"]) == over  # exact, not a rounded print
    assert read["model"] == "claude-sonnet-5" and read["batch"] == "1"


async def test_main_dry_run_writes_csv_and_leaves_rows_alone(session, tmp_path, monkeypatch, capsys):
    """``main()`` end to end against the test engine: the CSV lands with the
    changed row, the DB is untouched without ``--apply``, and the dump is
    written before any commit."""
    over = _at(batch=True, input_rate=3.0, output_rate=15.0)
    session.add(_row(run_date=date(2026, 9, 5), model="claude-sonnet-5", batch=True, cost_usd=over))
    await session.commit()

    async def _noop():
        return None
    monkeypatch.setattr(config, "require_database", lambda: None)
    monkeypatch.setattr(db, "init_db", lambda *a, **k: db.get_engine())  # the fixture's engine
    monkeypatch.setattr(db, "dispose_db", _noop)  # the fixture disposes
    out = tmp_path / "reprice.csv"
    monkeypatch.setattr("sys.argv", ["reprice_llm_usage.py", "--since", "2026-09-01", "--csv", str(out)])

    assert await reprice_llm_usage.main() == 0
    printed = capsys.readouterr().out
    assert "1 row(s) scanned; would reprice 1" in printed
    assert f"per-row before/after written to {out}" in printed
    [read] = list(csv.DictReader(out.open()))
    assert read["model"] == "claude-sonnet-5" and float(read["cost_usd_before"]) == over
    assert (await _stored(session))[("claude-sonnet-5", date(2026, 9, 5))] == pytest.approx(over)

    monkeypatch.setattr("sys.argv", ["reprice_llm_usage.py", "--apply"])
    assert await reprice_llm_usage.main() == 0
    assert "repriced 1" in capsys.readouterr().out
    assert (await _stored(session))[("claude-sonnet-5", date(2026, 9, 5))] == pytest.approx(
        _true("claude-sonnet-5", batch=True, on=date(2026, 9, 5)))


async def test_reprice_leaves_an_openrouter_rows_reported_charge_alone(session):
    """An OpenRouter row stores what OpenRouter CHARGED (usage.cost): its
    search count is queries, billed per call, so the table would re-price a
    live scout's $0.094 as ~$0.32 (2026-09-23). Re-pricing must not touch it."""
    session.add(_row(run_date=date(2026, 9, 24), model="openai/gpt-6-luna",
                     batch=False, cost_usd=0.0935, stage="scout"))
    await session.flush()
    assert pricing.charged_upstream("openai/gpt-6-luna")
    assert not pricing.charged_upstream("claude-sonnet-5")
    result = await reprice_llm_usage.reprice(session, apply=True)
    assert result["changed"] == 0
    assert (await _stored(session))[("openai/gpt-6-luna", date(2026, 9, 24))] == 0.0935
