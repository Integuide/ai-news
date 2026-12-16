"""Merge the two parallel 0006 heads (manifold_expected_value + revise_alert)

Revision ID: 0007_merge_heads
Revises: 0006_manifold_expected_value, 0006_revise_alert
Create Date: 2026-06-10

PRs #338 and #339 were built in parallel clones and each added a migration with
``down_revision = 0005_subscriber_events``, leaving two heads — so a plain
``alembic upgrade head`` (the deploy path, see DEPLOY.md) refused to run. This
is the no-op merge point; a merge (rather than re-parenting one 0006 onto the
other) stays correct for any DB that already applied either head in either order.
"""
from typing import Sequence, Union

revision: str = "0007_merge_heads"
down_revision: Union[str, Sequence[str], None] = (
    "0006_manifold_expected_value",
    "0006_revise_alert",
)
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
