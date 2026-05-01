"""Voice provider abstraction layer.

Supported provider types
------------------------
``openai``            Native OpenAI audio endpoints.
``openai_compatible`` Generic catch-all for OpenAI-shaped audio
                      endpoints: LiteLLM, LocalAI, faster-whisper
                      servers, Kokoro / XTTS shims, and similar
                      proxies.

The adapter deliberately treats the configured ``base_url`` as an
OpenAI-compatible base URL, not a host root. Admins may enter either
``https://api.openai.com`` or ``https://api.openai.com/v1``; we
normalise to exactly one trailing ``/v1`` before appending
``/models`` or ``/audio/transcriptions``.

The shape mirrors ``app.models_config.provider`` deliberately. When
the audio adapters land they'll grow alongside ``stream_chat`` /
``generate_image`` rather than reinventing the same auth +
base-url + httpx scaffolding.
"""
from __future__ import annotations

import logging
from typing import Any

import httpx

from app.auth.utils import decrypt_secret
from app.voice.models import VoiceProvider
from app.voice.schemas import TestConnectionResponse

logger = logging.getLogger("promptly.voicerouter")

# Per-type defaults for ``base_url``. ``None`` means the type requires
# the admin to supply one at provider-create time. LiteLLM is intentionally
# covered by ``openai_compatible`` because operators deploy it at their
# own host/path.
DEFAULT_VOICE_BASE_URLS: dict[str, str | None] = {
    "openai": "https://api.openai.com/v1",
    "openai_compatible": None,
}

SUPPORTED_VOICE_PROVIDER_TYPES: frozenset[str] = frozenset(
    DEFAULT_VOICE_BASE_URLS
)


class VoiceProviderError(Exception):
    """Raised when a voice provider request fails (auth, network, bad shape)."""


class VoiceProviderConfigError(VoiceProviderError):
    """Raised for local provider misconfiguration before an upstream call."""


def _api_key_for(provider: VoiceProvider) -> str:
    """Decrypt and return the provider's API key.

    Every supported voice type today requires an api_key (no keyless
    Ollama-style fallback) so a missing key is a hard error rather
    than a fabricated placeholder.
    """
    if not provider.api_key:
        raise VoiceProviderConfigError(
            f"Provider {provider.name!r} has no API key configured"
        )
    try:
        return decrypt_secret(provider.api_key)
    except ValueError as e:
        raise VoiceProviderConfigError(
            f"Unable to decrypt API key for {provider.name!r}: {e}"
        ) from e


def _resolve_base_url(provider: VoiceProvider) -> str:
    """Return the effective base URL for a voice provider, no trailing slash.

    ``openai_compatible`` is intentionally generic and has no canonical
    host, so we require the admin to supply one at create time.
    """
    if provider.type not in SUPPORTED_VOICE_PROVIDER_TYPES:
        raise VoiceProviderConfigError(
            f"Unsupported voice provider type: {provider.type!r}. "
            f"Supported: {sorted(SUPPORTED_VOICE_PROVIDER_TYPES)}"
        )

    base = provider.base_url or DEFAULT_VOICE_BASE_URLS.get(provider.type)
    if not base:
        raise VoiceProviderConfigError(
            f"Provider type {provider.type!r} requires an explicit base_url"
        )
    base = str(base).rstrip("/")
    # Promptly's chat provider convention stores OpenAI-compatible base
    # URLs including /v1. Accepting both shapes here prevents the common
    # LiteLLM/OpenAI mistake of producing /v1/v1/audio/transcriptions.
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    return base


def _normalise_kind(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    lowered = value.strip().lower()
    if lowered in {"stt", "speech-to-text", "transcription", "transcribe"}:
        return "stt"
    if lowered in {"tts", "text-to-speech", "speech", "synthesis"}:
        return "tts"
    return None


def _infer_voice_model_kind(model_id: str, raw: dict[str, Any]) -> str | None:
    """Best-effort STT/TTS tag for mixed OpenAI-compatible catalogs."""

    explicit = _normalise_kind(raw.get("kind"))
    if explicit:
        return explicit

    haystack = " ".join(
        part
        for part in (
            model_id,
            raw.get("display_name")
            if isinstance(raw.get("display_name"), str)
            else "",
            raw.get("name") if isinstance(raw.get("name"), str) else "",
            raw.get("description")
            if isinstance(raw.get("description"), str)
            else "",
        )
        if part
    ).lower()
    if any(
        marker in haystack
        for marker in (
            "whisper",
            "transcribe",
            "transcription",
            "speech-to-text",
            "stt",
        )
    ):
        return "stt"
    if any(
        marker in haystack
        for marker in (
            "text-to-speech",
            "tts",
            "speech-synthesis",
            "kokoro",
            "xtts",
            "piper",
        )
    ):
        return "tts"
    return None


def _catalog_entry_id(entry: Any) -> str | None:
    if not isinstance(entry, dict):
        return None
    model_id = entry.get("id")
    return model_id if isinstance(model_id, str) and model_id.strip() else None


def _iter_enabled_catalog(provider: VoiceProvider) -> list[dict[str, Any]]:
    allowed = (
        set(provider.enabled_models)
        if provider.enabled_models is not None
        else None
    )
    out: list[dict[str, Any]] = []
    for entry in provider.models or []:
        model_id = _catalog_entry_id(entry)
        if model_id is None:
            continue
        if allowed is not None and model_id not in allowed:
            continue
        out.append(entry)
    return out


def _known_catalog_kind(provider: VoiceProvider, model_id: str) -> str | None:
    for entry in provider.models or []:
        if _catalog_entry_id(entry) == model_id:
            return _infer_voice_model_kind(model_id, entry)
    return None


def resolve_audio_model(
    provider: VoiceProvider,
    requested_model: str | None = None,
) -> str:
    """Resolve and validate the model id used for an audio request."""

    allowed = (
        set(provider.enabled_models)
        if provider.enabled_models is not None
        else None
    )

    requested = (requested_model or "").strip()
    if requested:
        if allowed is not None and requested not in allowed:
            raise VoiceProviderConfigError(
                f"Model {requested!r} is not enabled for provider {provider.name!r}"
            )
        known_kind = _known_catalog_kind(provider, requested)
        if known_kind is not None and known_kind != getattr(provider, "kind", None):
            raise VoiceProviderConfigError(
                f"Model {requested!r} is tagged as {known_kind}, not {provider.kind}"
            )
        return requested

    default = (provider.default_model or "").strip()
    if default:
        if allowed is not None and default not in allowed:
            raise VoiceProviderConfigError(
                f"Default model {default!r} is not enabled for provider {provider.name!r}"
            )
        known_kind = _known_catalog_kind(provider, default)
        if known_kind is not None and known_kind != getattr(provider, "kind", None):
            raise VoiceProviderConfigError(
                f"Default model {default!r} is tagged as {known_kind}, not {provider.kind}"
            )
        return default

    enabled_catalog = _iter_enabled_catalog(provider)
    kind = getattr(provider, "kind", None)
    matching_kind: list[str] = []
    for entry in enabled_catalog:
        model_id = _catalog_entry_id(entry)
        if model_id is None:
            continue
        if _infer_voice_model_kind(model_id, entry) == kind:
            matching_kind.append(model_id)

    if matching_kind:
        return matching_kind[0]

    # If the admin curated the catalog down to a single row, honour it
    # even when the upstream did not expose enough metadata to infer
    # STT vs TTS. Otherwise make them choose a default explicitly.
    if len(enabled_catalog) == 1:
        only = _catalog_entry_id(enabled_catalog[0])
        if only:
            return only

    kind_label = "STT" if kind == "stt" else "TTS"
    raise VoiceProviderConfigError(
        f"Provider {provider.name!r} has no usable {kind_label} model. "
        "Set a default_model or curate the catalog to one matching model."
    )


def has_usable_audio_model(provider: VoiceProvider) -> bool:
    try:
        resolve_audio_model(provider)
    except VoiceProviderConfigError:
        return False
    return True


async def list_models(provider: VoiceProvider) -> list[dict[str, Any]]:
    """Fetch the live model catalog for a voice provider.

    Hits ``GET {base_url}/models`` with ``Authorization: Bearer {key}``
    — the OpenAI-shaped endpoint every supported type implements. The
    response shape we accept is ``{"data": [{"id": ..., ...}, ...]}``;
    each row is normalised to a dict with at least ``id`` and
    ``display_name``, plus any extra metadata the upstream returned
    (so the admin UI can surface ``kind`` / ``description`` tags
    without us hard-coding a per-server schema).
    """
    api_key = _api_key_for(provider)
    url = f"{_resolve_base_url(provider)}/models"
    headers = {"Authorization": f"Bearer {api_key}"}

    async with httpx.AsyncClient(timeout=15.0) as client:
        try:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise VoiceProviderError(f"Failed to fetch model list: {e}") from e

    try:
        body = resp.json()
    except ValueError as e:
        raise VoiceProviderError(f"Model list returned non-JSON: {e}") from e

    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list):
        raise VoiceProviderError("Model list response missing 'data' array")

    out: list[dict[str, Any]] = []
    for m in data:
        if not isinstance(m, dict):
            continue
        model_id = m.get("id")
        if not isinstance(model_id, str):
            continue
        entry: dict[str, Any] = {
            "id": model_id,
            "display_name": (
                m.get("display_name")
                or m.get("name")
                or model_id
            ),
        }
        # Pass through optional tags the upstream offered. Only the keys
        # our schema models — keep the JSONB blob narrow so a chatty
        # upstream can't bloat the row.
        inferred_kind = _infer_voice_model_kind(model_id, m)
        if inferred_kind:
            entry["kind"] = inferred_kind
        if isinstance(m.get("description"), str):
            entry["description"] = m["description"]
        out.append(entry)
    return out


async def transcribe(
    provider: VoiceProvider,
    *,
    file_bytes: bytes,
    filename: str,
    content_type: str,
    language: str | None = None,
    prompt: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Forward an audio clip to the provider's ``/v1/audio/transcriptions``.

    Returns the parsed JSON body verbatim — the OpenAI Whisper shape is
    ``{"text": "...", "language": "...", ...}`` but we don't narrow the
    type here so any extra fields a self-hosted server adds (segment
    timings, log-probs, etc.) flow through to the caller untouched.

    Resolution order for the model name:
      1. Explicit ``model`` argument (request override).
      2. ``provider.default_model`` (admin's pick on the row).
      3. First enabled catalog entry tagged/inferred for this provider kind.
      4. The only enabled catalog entry, if there is exactly one.
      5. Raise — STT endpoints universally require a model name and we
         don't want to invent one ("whisper-1") that might not exist on
         a self-hosted server.

    Timeout is generous (60s) because long clips legitimately take time
    to transcribe; the request body size is already capped at 25 MB at
    the router so this can't be abused into an indefinite hang.
    """
    api_key = _api_key_for(provider)
    url = f"{_resolve_base_url(provider)}/audio/transcriptions"
    headers = {"Authorization": f"Bearer {api_key}"}

    resolved_model = resolve_audio_model(provider, model)

    # OpenAI's audio API is multipart/form-data; ``files`` carries the
    # binary blob and ``data`` carries the scalar fields. httpx merges
    # both into the same form on the wire.
    files = {"file": (filename, file_bytes, content_type)}
    data: dict[str, str] = {"model": resolved_model}
    if language:
        data["language"] = language
    if prompt:
        data["prompt"] = prompt

    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            resp = await client.post(url, headers=headers, files=files, data=data)
        except httpx.TimeoutException:
            # Re-raise as-is so the router can map to a 504 and keep the
            # message specific to "took too long" rather than the generic
            # 502 the rest of the upstream-error surface uses.
            raise
        except httpx.HTTPError as e:
            raise VoiceProviderError(f"Transcription request failed: {e}") from e

    if resp.status_code >= 400:
        # Surface the upstream's error body so the admin/user can see
        # exactly what went wrong (model not found, key revoked, audio
        # rejected as too long…) without having to tail server logs.
        snippet = (resp.text or "").strip()
        if len(snippet) > 500:
            snippet = snippet[:500] + "…"
        raise VoiceProviderError(
            f"Transcription failed with HTTP {resp.status_code}: {snippet}"
        )

    try:
        body = resp.json()
    except ValueError as e:
        raise VoiceProviderError(f"Transcription returned non-JSON: {e}") from e

    if not isinstance(body, dict) or not isinstance(body.get("text"), str):
        raise VoiceProviderError(
            "Transcription response missing 'text' field"
        )

    # Stamp the resolved model onto the response so the router can read
    # it back without recomputing the resolution rules.
    body.setdefault("_resolved_model", resolved_model)
    return body


async def test_connection(provider: VoiceProvider) -> TestConnectionResponse:
    """Validate the provider's credentials.

    Wraps ``list_models`` because the same ``/v1/models`` call is the
    cheapest authenticated read every supported type answers. A 401
    is mapped to a friendly "Invalid API key" so the admin card shows
    something actionable instead of a raw HTTPError dump.
    """
    try:
        _api_key_for(provider)  # surface key/decrypt errors up-front
    except VoiceProviderError as e:
        return TestConnectionResponse(ok=False, error=str(e))

    try:
        models = await list_models(provider)
    except VoiceProviderError as e:
        msg = str(e)
        if "401" in msg or "Unauthorized" in msg:
            return TestConnectionResponse(ok=False, error="Invalid API key")
        return TestConnectionResponse(ok=False, error=msg)
    return TestConnectionResponse(ok=True, model_count=len(models))
