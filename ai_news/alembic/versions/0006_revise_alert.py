"""issues.revise_alert_sent_at — guard against re-alerting a held digest

Revision ID: 0006_revise_alert
Revises: 0006_manifold_expected_value
Create Date: 2026-06-10

(Re-parented at merge: this and 0006_manifold_expected_value landed from
parallel branches, both off 0005 — two alembic heads, so `upgrade head` errored
for everyone. Linearised manifold→revise_alert because the manifold migration
merged first and could already be stamped on a deployed DB; this one could not.)

When a reviewer reply can't be applied (the web_search-using revise call returns
unparseable JSON), ``finalize_issue`` holds the send and emails the maintainer.
This column records that alert so a deterministically-failing reply doesn't email
the maintainer on every scheduled finalize while the issue stays IN_REVIEW.
``record_reply`` clears it so a fresh reply is eligible for a fresh alert. As in
0002-0005 the schema is resolved from the live dialect (``ai_news`` on Postgres,
default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0006_revise_alert"
down_revision: Union[str, None] = "0006_manifold_expected_value"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    op.add_column(
        "issues",
        sa.Column("revise_alert_sent_at", sa.DateTime(timezone=True), nullable=True),
        schema=_schema(),
    )


def downgrade() -> None:
    op.drop_column("issues", "revise_alert_sent_at", schema=_schema())
