"""Voice tab API — admin-only CRUD plus user-facing STT.

Mirrors the surface of :mod:`app.models_config.router` deliberately so
the frontend wiring is "the same thing, but for voice". The current
runtime path supports server-side transcription through OpenAI-compatible
``/v1/audio/transcriptions`` providers such as OpenAI and LiteLLM.
"""
from __future__ import annotations

import time
import uuid

import httpx
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.deps import get_current_user, require_admin
from app.auth.models import User
from app.database import get_db
from app.rate_limit import enforce_user_message_rate
from app.voice.models import VoiceProvider
from app.voice.provider import (
    DEFAULT_VOICE_BASE_URLS,
    SUPPORTED_VOICE_PROVIDER_TYPES,
    VoiceProviderConfigError,
    VoiceProviderError,
    has_usable_audio_model,
    list_models,
    test_connection,
    transcribe,
)
from app.voice.schemas import (
    TestConnectionResponse,
    TranscribeResponse,
    VoiceAvailability,
    VoiceProviderCreate,
    VoiceProviderResponse,
    VoiceProviderUpdate,
)
from app.voice.service import encrypt_api_key, voice_provider_to_response

# 25 MB hard cap on the uploaded clip. Larger blobs almost always
# indicate a stuck recorder (or someone trying to drain provider
# tokens by uploading garbage) and the OpenAI audio surface itself
# refuses anything over 25 MB, so we may as well reject early.
TRANSCRIBE_MAX_BYTES = 25 * 1024 * 1024

# Upload chunk size for the size-cap loop. Mirrors the value used by
# ``files.storage.copy_stream_to_disk`` so behaviour is consistent
# across the codebase's two streaming-upload sites.
_TRANSCRIBE_CHUNK = 64 * 1024

# Browsers we care about (Chromium MediaRecorder default is
# ``audio/webm;codecs=opus``; Safari emits ``audio/mp4``; Firefox
# emits ``audio/ogg``). Anything outside this set is almost certainly
# a misuse — the provider would just reject it with a 400 anyway.
_ALLOWED_AUDIO_TYPES: frozenset[str] = frozenset(
    {
        "audio/webm",
        "audio/ogg",
        "audio/mpeg",
        "audio/mp4",
        "audio/aac",
        "audio/x-m4a",
        "audio/wav",
        "audio/x-wav",
        "audio/flac",
    }
)

router = APIRouter()


def _blank_to_none(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _clean_form_text(
    value: str | None,
    *,
    field: str,
    max_chars: int,
) -> str | None:
    stripped = _blank_to_none(value)
    if stripped is None:
        return None
    if len(stripped) > max_chars:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{field} must be at most {max_chars} characters",
        )
    return stripped


def _voice_provider_visible_filter(user: User):
    """Return the SQL visibility rule for user-facing voice use.

    Mirrors chat model visibility: admins use their own providers plus
    system-wide rows; normal users use provider rows owned by any admin
    plus system-wide rows. User-owned rows are also included so a
    demoted admin does not lose access to rows they still own.
    """

    if user.role == "admin":
        return (VoiceProvider.user_id == user.id) | (
            VoiceProvider.user_id.is_(None)
        )

    admin_ids_subq = select(User.id).where(User.role == "admin").scalar_subquery()
    return (
        (VoiceProvider.user_id == user.id)
        | (VoiceProvider.user_id.in_(admin_ids_subq))
        | (VoiceProvider.user_id.is_(None))
    )


async def _get_owned_voice_provider(
    provider_id: uuid.UUID, user: User, db: AsyncSession
) -> VoiceProvider:
    """Admin-scoped fetch: admins see their own providers + system-wide rows."""
    provider = await db.get(VoiceProvider, provider_id)
    if provider is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Provider not found"
        )
    if provider.user_id is not None and provider.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Provider not found"
        )
    return provider


async def _resolve_stt_provider(
    user: User,
    db: AsyncSession,
    provider_id: uuid.UUID | None,
) -> VoiceProvider:
    """Pick the STT row to use for a transcription request.

    Two paths:
      * ``provider_id`` supplied → visible-to-user check, plus an STT-kind /
        enabled gate so a TTS or disabled row can't be used by accident.
      * ``provider_id`` is None → first enabled, visible STT row with a usable
        model. User-owned/admin-owned rows sort ahead of system-wide fallback.

    Raises 400 on "nothing configured" so the frontend can surface an
    admin-prompting hint without having to distinguish 404 / 403 / 400
    upstream.
    """
    visible = _voice_provider_visible_filter(user)

    if provider_id is not None:
        result = await db.execute(
            select(VoiceProvider)
            .where(VoiceProvider.id == provider_id)
            .where(visible)
            .limit(1)
        )
        provider = result.scalar_one_or_none()
        if provider is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Provider not found"
            )
        if provider.kind != "stt":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Provider {provider.name!r} is not an STT provider",
            )
        if not provider.enabled:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Provider {provider.name!r} is disabled",
            )
        if not has_usable_audio_model(provider):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Provider {provider.name!r} has no usable STT model. "
                    "Set a default model or curate its catalog."
                ),
            )
        return provider

    # NULLS LAST keeps owned/admin rows ahead of a system-wide fallback
    # of the same age.
    result = await db.execute(
        select(VoiceProvider)
        .where(VoiceProvider.kind == "stt")
        .where(VoiceProvider.enabled.is_(True))
        .where(visible)
        .order_by(
            VoiceProvider.user_id.is_(None),
            VoiceProvider.created_at.asc(),
        )
    )
    providers = result.scalars().all()
    if not providers:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "No STT provider configured. Ask an admin to add one in "
                "Settings → Voice."
            ),
        )
    for provider in providers:
        if has_usable_audio_model(provider):
            return provider

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=(
            "No usable STT model configured. Ask an admin to set a default "
            "model in Settings → Voice."
        ),
    )


# --------------------------------------------------------------------
# List (admin only)
# --------------------------------------------------------------------
@router.get("", response_model=list[VoiceProviderResponse])
@router.get(
    "/",
    response_model=list[VoiceProviderResponse],
    include_in_schema=False,
)
async def list_providers(
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_admin),
) -> list[VoiceProviderResponse]:
    result = await db.execute(
        select(VoiceProvider)
        .where((VoiceProvider.user_id == user.id) | (VoiceProvider.user_id.is_(None)))
        .order_by(VoiceProvider.created_at.desc())
    )
    return [voice_provider_to_response(p) for p in result.scalars().all()]


# --------------------------------------------------------------------
# Create (admin only)
# --------------------------------------------------------------------
@router.post(
    "/providers",
    response_model=VoiceProviderResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_provider(
    payload: VoiceProviderCreate,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_admin),
) -> VoiceProviderResponse:
    if payload.type not in SUPPORTED_VOICE_PROVIDER_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Provider type {payload.type!r} is not supported. "
                f"Supported: {sorted(SUPPORTED_VOICE_PROVIDER_TYPES)}"
            ),
        )

    # Every supported type today requires a key. Enforced at the router
    # rather than the schema so the error message can name the type
    # when we add keyless variants later.
    api_key_plain = (payload.api_key or "").strip()
    if not api_key_plain:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Provider type {payload.type!r} requires an api_key",
        )

    if (
        DEFAULT_VOICE_BASE_URLS.get(payload.type) is None
        and payload.base_url is None
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Provider type {payload.type!r} requires a base_url",
        )

    # ``default_voice`` is meaningless on STT rows. We accept the value
    # but blank it so an admin who pastes it into the wrong form
    # doesn't end up with phantom data on a row that can never use it.
    default_voice = (
        _blank_to_none(payload.default_voice) if payload.kind == "tts" else None
    )

    provider = VoiceProvider(
        user_id=user.id,
        name=payload.name,
        type=payload.type,
        kind=payload.kind,
        base_url=str(payload.base_url) if payload.base_url else None,
        api_key=encrypt_api_key(api_key_plain),
        enabled=payload.enabled,
        models=[m.model_dump() for m in payload.models],
        default_model=_blank_to_none(payload.default_model),
        default_voice=default_voice,
    )
    db.add(provider)
    await db.commit()
    await db.refresh(provider)

    # If the caller didn't supply a curated model list, fetch the live
    # catalog so the UI has something to pick from immediately.
    if not provider.models:
        try:
            catalog = await list_models(provider)
            provider.models = catalog
            await db.commit()
            await db.refresh(provider)
        except VoiceProviderError:
            # Non-fatal — UI can retry via /test or /fetch-models later.
            pass

    return voice_provider_to_response(provider)


# --------------------------------------------------------------------
# Read one (admin only)
# --------------------------------------------------------------------
@router.get("/providers/{provider_id}", response_model=VoiceProviderResponse)
async def get_provider(
    provider_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_admin),
) -> VoiceProviderResponse:
    provider = await _get_owned_voice_provider(provider_id, user, db)
    return voice_provider_to_response(provider)


# --------------------------------------------------------------------
# Update (admin only)
# --------------------------------------------------------------------
@router.patch("/providers/{provider_id}", response_model=VoiceProviderResponse)
async def update_provider(
    provider_id: uuid.UUID,
    payload: VoiceProviderUpdate,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_admin),
) -> VoiceProviderResponse:
    provider = await _get_owned_voice_provider(provider_id, user, db)

    if payload.name is not None:
        provider.name = payload.name
    if "base_url" in payload.model_fields_set:
        provider.base_url = str(payload.base_url) if payload.base_url else None
        if (
            DEFAULT_VOICE_BASE_URLS.get(provider.type) is None
            and provider.base_url is None
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Provider type {provider.type!r} requires a base_url",
            )
    if payload.api_key is not None:
        if payload.api_key.strip() == "":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="api_key cannot be blank — omit the field to leave unchanged",
            )
        provider.api_key = encrypt_api_key(payload.api_key)
    if payload.enabled is not None:
        provider.enabled = payload.enabled
    if payload.models is not None:
        provider.models = [m.model_dump() for m in payload.models]
    # Distinguish "omitted" (leave unchanged) from "explicit null" (reset to
    # all-enabled) by inspecting what the caller actually sent. Omit → field
    # not in model_fields_set; null → field present with None value.
    if "enabled_models" in payload.model_fields_set:
        if payload.enabled_models is None:
            provider.enabled_models = None
        else:
            seen: set[str] = set()
            cleaned: list[str] = []
            for model_id in payload.enabled_models:
                trimmed = model_id.strip()
                if trimmed and trimmed not in seen:
                    seen.add(trimmed)
                    cleaned.append(trimmed)
            provider.enabled_models = cleaned
    if "default_model" in payload.model_fields_set:
        provider.default_model = _blank_to_none(payload.default_model)
    if "default_voice" in payload.model_fields_set:
        # Keep the STT/TTS invariant: an STT row never holds a voice id,
        # even if a misrouted PATCH tries to plant one.
        provider.default_voice = (
            _blank_to_none(payload.default_voice) if provider.kind == "tts" else None
        )

    await db.commit()
    await db.refresh(provider)
    return voice_provider_to_response(provider)


# --------------------------------------------------------------------
# Delete (admin only)
# --------------------------------------------------------------------
@router.delete(
    "/providers/{provider_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
async def delete_provider(
    provider_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_admin),
) -> Response:
    provider = await _get_owned_voice_provider(provider_id, user, db)
    if provider.user_id is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="System-wide providers cannot be deleted",
        )
    await db.delete(provider)
    await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --------------------------------------------------------------------
# Test connection (admin only)
# --------------------------------------------------------------------
@router.post("/providers/{provider_id}/test", response_model=TestConnectionResponse)
async def test_provider(
    provider_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_admin),
) -> TestConnectionResponse:
    provider = await _get_owned_voice_provider(provider_id, user, db)
    return await test_connection(provider)


# --------------------------------------------------------------------
# Refresh model catalog (admin only)
# --------------------------------------------------------------------
@router.post(
    "/providers/{provider_id}/fetch-models",
    response_model=VoiceProviderResponse,
)
async def fetch_provider_models(
    provider_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user: User = Depends(require_admin),
) -> VoiceProviderResponse:
    provider = await _get_owned_voice_provider(provider_id, user, db)
    try:
        catalog = await list_models(provider)
    except VoiceProviderConfigError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)
        ) from e
    except VoiceProviderError as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e)
        ) from e

    provider.models = catalog
    await db.commit()
    await db.refresh(provider)
    return voice_provider_to_response(provider)


# --------------------------------------------------------------------
# Availability probe (any authenticated user)
# --------------------------------------------------------------------
@router.get("/availability", response_model=VoiceAvailability)
async def voice_availability(
    db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
) -> VoiceAvailability:
    """Tell the chat composer whether to render voice controls at all.

    Fetches visible, enabled rows and verifies they have at least one
    usable model. This is a little heavier than ``SELECT 1`` but avoids
    lighting up the mic for a provider whose catalog/default model can
    never produce a transcription.
    """

    async def _has_kind(kind: str) -> bool:
        result = await db.execute(
            select(VoiceProvider)
            .where(VoiceProvider.kind == kind)
            .where(VoiceProvider.enabled.is_(True))
            .where(_voice_provider_visible_filter(user))
        )
        return any(has_usable_audio_model(p) for p in result.scalars().all())

    return VoiceAvailability(
        stt=await _has_kind("stt"),
        tts=await _has_kind("tts"),
    )


# --------------------------------------------------------------------
# Transcribe (any authenticated user)
# --------------------------------------------------------------------
@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(
    request: Request,
    audio: UploadFile = File(...),
    provider_id: uuid.UUID | None = Form(default=None),
    language: str | None = Form(default=None),
    prompt: str | None = Form(default=None),
    model: str | None = Form(default=None),
    db: AsyncSession = Depends(get_db),
    user: User = Depends(get_current_user),
) -> TranscribeResponse:
    """Forward a recorded clip to the configured STT provider.

    The flow is straight passthrough: the frontend's MediaRecorder
    hands us a ``audio/webm;codecs=opus`` (or whatever the browser
    settled on) blob, we forward it to the resolved provider's
    ``/v1/audio/transcriptions`` endpoint, and return the resulting
    text. We don't persist the audio or the transcript — the user is
    going to review the text in the composer textarea before they
    actually hit send, at which point the *message* gets persisted
    through the normal chat path.

    Rate limit is the same per-user sliding window the chat-send
    route uses. STT calls aren't free for the operator (provider
    tokens) so a runaway client uploading 25 MB clips on a loop
    would otherwise burn through the bill long before any chat-side
    cap fired.
    """
    # Per-user sliding window — same bucket / strategy as chat-send,
    # because a transcribe is the front-half of a chat-send and
    # ought to count against the same allowance. Cheaper to share
    # the limiter than maintain a parallel transcribe-only one.
    await enforce_user_message_rate(request, user)

    language = _clean_form_text(language, field="language", max_chars=32)
    prompt = _clean_form_text(prompt, field="prompt", max_chars=1_000)
    model = _clean_form_text(model, field="model", max_chars=255)

    declared_type = (audio.content_type or "").split(";", 1)[0].strip().lower()
    if declared_type not in _ALLOWED_AUDIO_TYPES:
        # 415 communicates "I understood the request but the body type
        # isn't acceptable" which is exactly what's happening here.
        # The body is well-formed multipart; we just don't take this
        # codec.
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Audio type {declared_type or 'unknown'!r} is not supported. "
                f"Record in WebM/Opus, MP4/AAC/M4A, OGG, MP3, WAV, or FLAC."
            ),
        )

    # Stream-read the body in chunks rather than ``await audio.read()``
    # so a 200 MB upload doesn't load 200 MB into memory before we get
    # to throw it away. Mirrors the size-cap loop in
    # ``app.files.storage.copy_stream_to_disk``; we keep the bytes in
    # memory here (instead of touching disk) because the upload is
    # ephemeral — it goes straight back out to the provider in the
    # same request.
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await audio.read(_TRANSCRIBE_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > TRANSCRIBE_MAX_BYTES:
            await audio.close()
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=(
                    f"Audio exceeds maximum size of "
                    f"{TRANSCRIBE_MAX_BYTES // (1024 * 1024)} MB"
                ),
            )
        chunks.append(chunk)
    await audio.close()

    if total == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded audio was empty.",
        )

    file_bytes = b"".join(chunks)
    filename = audio.filename or "recording.webm"

    provider = await _resolve_stt_provider(user, db, provider_id)

    # ``time.perf_counter`` is monotonic so a wall-clock NTP step can't
    # produce a negative latency reading; relevant on long-running
    # workers that may sit through a clock adjustment between request
    # arrival and response.
    started = time.perf_counter()
    try:
        body = await transcribe(
            provider,
            file_bytes=file_bytes,
            filename=filename,
            content_type=declared_type,
            language=language,
            prompt=prompt,
            model=model,
        )
    except httpx.TimeoutException as e:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Transcription provider timed out. Try a shorter clip.",
        ) from e
    except VoiceProviderConfigError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)
        ) from e
    except VoiceProviderError as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e)
        ) from e
    latency_ms = int((time.perf_counter() - started) * 1000)

    text = body.get("text", "")
    upstream_language = body.get("language")
    if not isinstance(upstream_language, str):
        upstream_language = None
    resolved_model = body.get("_resolved_model")
    if not isinstance(resolved_model, str):
        # ``transcribe`` always stamps this; the isinstance is only here
        # so the response type is honest.
        resolved_model = model or provider.default_model or ""

    return TranscribeResponse(
        text=text,
        model=resolved_model,
        language=upstream_language,
        latency_ms=latency_ms,
        provider_id=provider.id,
    )
