"""Regression tests for OpenAI-compatible voice provider resolution."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from app.voice import provider as voice_provider


def _provider(
    *,
    provider_type: str = "openai_compatible",
    kind: str = "stt",
    base_url: str | None = "http://litellm:4000/v1",
    models: list[dict[str, Any]] | None = None,
    enabled_models: list[str] | None = None,
    default_model: str | None = None,
) -> Any:
    return SimpleNamespace(
        name="Voice",
        type=provider_type,
        kind=kind,
        base_url=base_url,
        models=models or [],
        enabled_models=enabled_models,
        default_model=default_model,
    )


def test_base_url_accepts_openai_root_or_v1_base() -> None:
    native = _provider(provider_type="openai", base_url=None)
    explicit_root = _provider(provider_type="openai", base_url="https://api.openai.com")
    explicit_v1 = _provider(provider_type="openai", base_url="https://api.openai.com/v1")

    assert voice_provider._resolve_base_url(native) == "https://api.openai.com/v1"
    assert (
        voice_provider._resolve_base_url(explicit_root)
        == "https://api.openai.com/v1"
    )
    assert (
        voice_provider._resolve_base_url(explicit_v1)
        == "https://api.openai.com/v1"
    )


def test_base_url_does_not_double_litellm_v1_path() -> None:
    proxy = _provider(base_url="http://litellm:4000/v1")

    assert voice_provider._resolve_base_url(proxy) == "http://litellm:4000/v1"


def test_resolve_audio_model_prefers_matching_stt_catalog_entry() -> None:
    provider = _provider(
        kind="stt",
        models=[
            {"id": "gpt-4o", "display_name": "GPT-4o"},
            {"id": "gpt-4o-mini-transcribe", "display_name": "Transcribe"},
        ],
    )

    assert voice_provider.resolve_audio_model(provider) == "gpt-4o-mini-transcribe"


def test_resolve_audio_model_rejects_disabled_requested_model() -> None:
    provider = _provider(
        models=[{"id": "whisper-1"}, {"id": "gpt-4o-mini-transcribe"}],
        enabled_models=["whisper-1"],
    )

    with pytest.raises(voice_provider.VoiceProviderConfigError):
        voice_provider.resolve_audio_model(provider, "gpt-4o-mini-transcribe")


def test_resolve_audio_model_rejects_wrong_kind_default() -> None:
    provider = _provider(
        kind="stt",
        default_model="gpt-4o-mini-tts",
        models=[{"id": "gpt-4o-mini-tts", "kind": "tts"}],
    )

    with pytest.raises(voice_provider.VoiceProviderConfigError):
        voice_provider.resolve_audio_model(provider)


def test_resolve_audio_model_does_not_guess_from_mixed_unknown_catalog() -> None:
    provider = _provider(
        kind="stt",
        models=[{"id": "alpha"}, {"id": "beta"}],
    )

    with pytest.raises(voice_provider.VoiceProviderConfigError):
        voice_provider.resolve_audio_model(provider)
