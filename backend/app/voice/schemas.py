"""Pydantic schemas for the Voice tab API."""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl  # noqa: F401

# ``openai`` is the first native profile because Promptly can supply
# the canonical base URL itself. ``openai_compatible`` covers LiteLLM,
# LocalAI, faster-whisper servers, and any other proxy that exposes
# OpenAI-shaped ``/v1/audio/*`` endpoints.
VoiceProviderType = Literal["openai", "openai_compatible"]

# 'stt' (speech-to-text) or 'tts' (text-to-speech). Immutable after
# create — see VoiceProviderUpdate, which intentionally omits the field.
VoiceProviderKind = Literal["stt", "tts"]


class VoiceModelInfo(BaseModel):
    """One row in the JSONB ``models`` catalog.

    The OpenAI ``/v1/models`` shape only guarantees ``id``; everything
    else is best-effort and may be absent depending on the upstream.
    ``kind`` is a tag some self-hosted catalogs add to disambiguate
    STT vs TTS models when both are served from the same endpoint —
    we surface it untouched so the admin UI can offer a filter without
    a backend change.
    """

    id: str
    display_name: str
    kind: str | None = None
    description: str | None = None


class VoiceProviderCreate(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    type: VoiceProviderType
    kind: VoiceProviderKind
    # Optional for native OpenAI, required for openai_compatible
    # providers such as LiteLLM. The router accepts both root hosts and
    # /v1 base URLs and normalises them before making upstream calls.
    base_url: HttpUrl | None = None
    # Every supported type today requires a key. The router still rejects
    # an empty/whitespace-only string with a type-aware 400.
    api_key: str | None = Field(default=None, max_length=1024)
    enabled: bool = True
    # Optional admin-curated catalog. When empty, the create handler
    # auto-fetches from the upstream so the UI has something to pick
    # from immediately.
    models: list[VoiceModelInfo] = Field(default_factory=list)
    # Preferred default model id. The transcribe/speak endpoints fall
    # back to this when the caller doesn't name a model. Validated only
    # by length here; coherence with ``models`` is checked at request
    # time when enough catalog metadata is available.
    default_model: str | None = Field(default=None, max_length=255)
    # TTS-only. Ignored — and warned on — by the router when ``kind``
    # is ``stt``.
    default_voice: str | None = Field(default=None, max_length=64)


class VoiceProviderUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=128)
    base_url: HttpUrl | None = None
    # None = leave unchanged; an empty string would be ambiguous so the
    # router rejects it with a 400.
    api_key: str | None = Field(default=None, max_length=1024)
    enabled: bool | None = None
    models: list[VoiceModelInfo] | None = None
    # None = leave unchanged. Pass a list (possibly empty) to overwrite,
    # or an explicit JSON ``null`` via PATCH to reset to "all enabled".
    enabled_models: list[str] | None = None
    default_model: str | None = Field(default=None, max_length=255)
    default_voice: str | None = Field(default=None, max_length=64)
    # ``kind`` is intentionally absent: an STT row and a TTS row use
    # totally different upstream endpoints, so flipping the value would
    # silently break every caller pointing at the existing id. Make a
    # new row instead.


class VoiceProviderResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    type: VoiceProviderType
    kind: VoiceProviderKind
    base_url: str | None
    # Never returns the raw key — just a static placeholder so the UI
    # can confirm a key is set without leaking it.
    api_key_masked: str | None
    enabled: bool
    models: list[VoiceModelInfo]
    # NULL → the UI should treat every model in `models` as enabled.
    enabled_models: list[str] | None = None
    default_model: str | None
    default_voice: str | None
    created_at: datetime


class TestConnectionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    ok: bool
    error: str | None = None
    model_count: int | None = None


class TranscribeResponse(BaseModel):
    """Result of a successful POST /api/voice/transcribe round-trip.

    ``model`` is whatever the upstream actually billed against: request
    override, row default, a matching catalog model, or the only enabled
    catalog model. ``language`` is whatever the upstream echoed back;
    OpenAI Whisper-shaped servers populate it on success but we don't
    depend on it because some self-hosted forks omit the field entirely.
    """

    model_config = ConfigDict(protected_namespaces=())

    text: str
    model: str
    language: str | None = None
    latency_ms: int
    provider_id: uuid.UUID


class VoiceAvailability(BaseModel):
    """Whether the caller has any enabled provider of each kind.

    Drives the chat composer's mic-button visibility. Returning two
    booleans rather than a list keeps the frontend's "should I render
    this control?" check trivial — the full provider catalog stays
    behind the admin-only list endpoint.
    """

    stt: bool
    tts: bool
