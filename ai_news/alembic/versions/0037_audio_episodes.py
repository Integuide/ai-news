"""audio_episodes (the audio edition: one podcast episode per sent edition)

Revision ID: 0037_audio_episodes
Revises: 0036_issue_corrections
Create Date: 2026-11-20

The audio edition (``ai_news/audio``): after an edition is sent, a separate
timer writes a spoken script, renders it to speech and publishes an MP3 with
chapters. One row per issue holds both the build's bookkeeping (status,
attempts claimed before anything is bought, our own error text) and what is
published (the file's name, duration, size, chapters, show notes, the script
that was spoken). ``audio_file`` NULL = no episode yet.

Additive only: a new table. No existing row changes, and with no speech key
configured nothing ever writes to it. As in 0002-0036 the schema is resolved
from the live dialect (``ai_news`` on Postgres, default on SQLite).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0037_audio_episodes"
down_revision: Union[str, None] = "0036_issue_corrections"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "ai_news"


def _schema() -> str | None:
    return None if op.get_bind().dialect.name == "sqlite" else SCHEMA


def upgrade() -> None:
    schema = _schema()
    issues = f"{schema}.issues.id" if schema else "issues.id"
    op.create_table(
        "audio_episodes",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("issue_id", sa.Uuid(), sa.ForeignKey(issues, ondelete="CASCADE"),
                  nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_attempt_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("builds", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("corrections_seen", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("corrections_claimed", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("audio_file", sa.String(120), nullable=True),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("duration_s", sa.Float(), nullable=True),
        sa.Column("size_bytes", sa.Integer(), nullable=True),
        sa.Column("chapters", sa.JSON(), nullable=True),
        sa.Column("notes_html", sa.Text(), nullable=True),
        sa.Column("script", sa.JSON(), nullable=True),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now()),
        schema=schema,
    )
    op.create_index("ux_audio_episodes_issue_id", "audio_episodes", ["issue_id"],
                    unique=True, schema=schema)
    op.create_index("ix_audio_episodes_audio_file", "audio_episodes", ["audio_file"],
                    schema=schema)


def downgrade() -> None:
    schema = _schema()
    op.drop_index("ix_audio_episodes_audio_file", table_name="audio_episodes", schema=schema)
    op.drop_index("ux_audio_episodes_issue_id", table_name="audio_episodes", schema=schema)
    op.drop_table("audio_episodes", schema=schema)
