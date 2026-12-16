"""live-edition uniqueness per run_date + review_comments.message_id

Revision ID: 0035_live_edition_unique
Revises: 0034_mcp_event_subscriptions
Create Date: 2026-11-07

Two hardening constraints from the 2026-11-07 state-machine audit
(docs/state-machines.md):

- ISSUE-9: "at most one IN_REVIEW or SENT edition per run_date" was only a
  read-then-write check, so a second row for a day (a panel ``send_all`` on a
  husk, a legacy ``--send``, two concurrent previews) could reach every
  subscriber as a second digest. A partial unique index now fails that write
  closed. It covers ``run_date >= 2026-06-14`` only: that is production's
  archive floor, and every public edition from there on is checked clean (one
  per date), while the rows before it are early-MVP data nobody can see. The
  upgrade checks first and stops with the offending dates rather than
  half-applying.
- ISSUE-10: a Mailgun redelivery stored the same reply twice. Each reply now
  records its ``Message-Id``, unique among non-null values (both SQLite and
  Postgres allow many NULLs under a unique index, as ``review_token`` does).

Additive only. As in 0002-0034 the schema is resolved from the live dialect
(``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0035_live_edition_unique"
down_revision: Union[str, None] = "0034_mcp_event_subscriptions"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"

# Keep in step with models.LIVE_EDITION_PREDICATE (migrations never import models).
LIVE_EDITION_PREDICATE = "status IN ('in_review', 'sent') AND run_date >= '2026-06-14'"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    schema = _schema()
    issues = f"{schema}.issues" if schema else "issues"
    dupes = op.get_bind().execute(sa.text(
        f"SELECT run_date, COUNT(*) FROM {issues} WHERE {LIVE_EDITION_PREDICATE} "
        "GROUP BY run_date HAVING COUNT(*) > 1"
    )).fetchall()
    if dupes:
        raise RuntimeError(
            "0035: more than one IN_REVIEW/SENT issue for run_date(s) "
            + ", ".join(f"{d} ({n})" for d, n in dupes)
            + ". Resolve them (demote the unsent duplicate to 'assembled') and re-run."
        )
    op.create_index(
        "ux_issues_live_run_date", "issues", ["run_date"], unique=True, schema=schema,
        sqlite_where=sa.text(LIVE_EDITION_PREDICATE),
        postgresql_where=sa.text(LIVE_EDITION_PREDICATE),
    )
    op.add_column(
        "review_comments", sa.Column("message_id", sa.String(998), nullable=True),
        schema=schema,
    )
    op.create_index(
        "ux_review_comments_message_id", "review_comments", ["message_id"],
        unique=True, schema=schema,
    )


def downgrade() -> None:
    schema = _schema()
    op.drop_index("ux_review_comments_message_id", table_name="review_comments", schema=schema)
    op.drop_column("review_comments", "message_id", schema=schema)
    op.drop_index("ux_issues_live_run_date", table_name="issues", schema=schema)
