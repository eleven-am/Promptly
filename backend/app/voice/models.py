"""Voice provider ORM model."""
from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import Boolean, CheckConstraint, ForeignKey, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base
from app.db_types import CreatedAtMixin, UUIDPKMixin


class VoiceProvider(UUIDPKMixin, CreatedAtMixin, Base):
    __tablename__ = "voice_providers"
    __table_args__ = (
        # ``kind`` is a closed enum but we keep it as a String column so a
        # future "stt+tts" combo type (some self-hosted servers expose
        # both behind one URL) can land without a migration. The CHECK
        # constraint keeps today's two values honest at the DB level.
        CheckConstraint(
            "kind IN ('stt', 'tts')",
            name="voice_providers_kind_check",
        ),
    )

    # NULL user_id = system-wide provider (e.g. from env vars / admin defaults).
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )

    name: Mapped[str] = mapped_column(String(128), nullable=False)
    # openai or openai_compatible. The column stays a free-form String
    # so native ElevenLabs / Deepgram profiles can land as code-only
    # additions until they need provider-specific columns.
    type: Mapped[str] = mapped_column(String(32), nullable=False)
    base_url: Mapped[str | None] = mapped_column(String(512), nullable=True)

    # Fernet-encrypted at rest. See app.auth.utils.encrypt_secret.
    api_key: Mapped[str | None] = mapped_column(Text, nullable=True)

    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")

    # Discriminator: 'stt' (speech-to-text) or 'tts' (text-to-speech). One
    # row per (provider, kind) so an admin can wire OpenAI Whisper for
    # transcription and a different OpenAI-compat host for synthesis
    # without forcing both onto the same credentials.
    kind: Mapped[str] = mapped_column(String(8), nullable=False, index=True)

    # [{id, display_name, kind?, ...}] — the catalog fetched from
    # ``GET /v1/models``. Shape follows the OpenAI Audio API: ``id``
    # is the model name passed to ``/audio/transcriptions`` or
    # ``/audio/speech``, plus whatever metadata the upstream returned.
    models: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, default=list, server_default="[]"
    )

    # Optional whitelist of model IDs the admin has curated. Matches the
    # chat-side semantics: NULL means "expose every model in `models`",
    # an empty list means "expose none".
    enabled_models: Mapped[list[str] | None] = mapped_column(
        JSONB, nullable=True, default=None
    )

    # Preferred default model id from the catalog. The transcribe / speak
    # endpoints (Phase 2 / 3) fall back to this when the caller doesn't
    # name a model explicitly.
    default_model: Mapped[str | None] = mapped_column(String(255), nullable=True)

    # TTS-only default voice (e.g. ``"alloy"`` for OpenAI). Always NULL
    # for STT rows; we don't enforce that at the DB level because the
    # column is harmless on STT rows and a CHECK would just be noise.
    # The Pydantic schema warns when callers set it on an STT row.
    default_voice: Mapped[str | None] = mapped_column(String(64), nullable=True)

    def __repr__(self) -> str:
        return (
            f"<VoiceProvider id={self.id} name={self.name!r} "
            f"type={self.type} kind={self.kind}>"
        )
