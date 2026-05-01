"""Voice providers — admin-configurable STT/TTS endpoints.

Voice support lands the same way the chat-side LLM providers did: one
table of admin-curated rows, each pointing at an OpenAI-shaped HTTP
endpoint plus an encrypted API key. Rows can point directly at OpenAI
or at an OpenAI-compatible proxy such as LiteLLM, faster-whisper, or a
TTS shim without touching env vars or restarting the app.

A few decisions baked into the schema:

* **One table, ``kind`` column** instead of two parallel tables. STT
  and TTS rows differ only in *which upstream endpoint they hit at
  use time* — every other field is identical, and a single CRUD
  surface keeps the admin UI simpler. The ``kind`` column carries a
  CHECK constraint pinning the value to ``'stt'`` or ``'tts'`` so a
  typo in a future migration can't smuggle in a third value.

* **Mirrors ``model_providers``** column-for-column on the shared
  fields (``user_id``, ``name``, ``type``, ``base_url``, ``api_key``,
  ``enabled``, ``models``, ``enabled_models``). The voice plumbing
  reuses the same Fernet encryption helper, the same masked-key UI
  treatment, and the same NULL-user-id-means-system-wide convention.
  Worth duplicating the columns rather than abstracting because the
  two systems will diverge as voice grows specific knobs (default
  voice, sample rate, format) the chat side has no use for.

* **``default_model`` + ``default_voice``** so the transcribe / speak
  endpoints have something to fall back on when the caller doesn't name
  a model or voice. ``default_voice`` only makes sense for TTS rows; we
  don't enforce that at the DB level because the column is harmless on
  STT rows and a CHECK there would just be noise — the schema/router
  layer normalises it instead.

The HTTP wiring lives in the application router; this migration is only
the durable schema needed by that runtime path.

Revision ID: 0043_voice_providers
Revises: 0042_resource_grants
Create Date: 2026-05-02 13:00:00
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0043_voice_providers"
down_revision: Union[str, Sequence[str], None] = "0042_resource_grants"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "voice_providers",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("type", sa.String(length=32), nullable=False),
        sa.Column("base_url", sa.String(length=512), nullable=True),
        sa.Column("api_key", sa.Text(), nullable=True),
        sa.Column(
            "enabled", sa.Boolean(), nullable=False, server_default=sa.text("true")
        ),
        sa.Column("kind", sa.String(length=8), nullable=False),
        sa.Column(
            "models",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "enabled_models",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column("default_model", sa.String(length=255), nullable=True),
        sa.Column("default_voice", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint(
            "kind IN ('stt', 'tts')",
            name="voice_providers_kind_check",
        ),
    )
    op.create_index("ix_voice_providers_user_id", "voice_providers", ["user_id"])
    op.create_index("ix_voice_providers_kind", "voice_providers", ["kind"])


def downgrade() -> None:
    op.drop_index("ix_voice_providers_kind", table_name="voice_providers")
    op.drop_index("ix_voice_providers_user_id", table_name="voice_providers")
    op.drop_table("voice_providers")
