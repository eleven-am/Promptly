import { apiClient } from "./client";

/** Result of ``POST /api/voice/transcribe`` — mirrors the backend's
 *  ``TranscribeResponse``. ``model`` is whatever the upstream actually
 *  billed against (request override, the row's ``default_model``, or
 *  the first id in the catalog) so the UI can surface "transcribed
 *  with whisper-large-v3" without re-running the resolution rules. */
export interface TranscribeResponse {
  text: string;
  model: string;
  /** BCP-47 / ISO-639 tag the upstream echoed back. Whisper-shaped
   *  servers populate it on success but some self-hosted forks omit
   *  the field, so callers must treat it as best-effort. */
  language: string | null;
  latency_ms: number;
  provider_id: string;
}

/** ``GET /api/voice/availability`` payload — one boolean per kind.
 *  Drives the chat composer's mic-button visibility (``stt``); the
 *  ``tts`` flag lights up the matching playback affordance once
 *  Phase 3 lands. */
export interface VoiceAvailability {
  stt: boolean;
  tts: boolean;
}

interface TranscribeOptions {
  /** Specific provider row id. Omit to let the backend pick the first
   *  enabled STT row owned by the user (or system-wide). */
  providerId?: string;
  /** BCP-47 language hint forwarded to the upstream. Whisper-shaped
   *  servers use it to skip language detection on short clips. */
  language?: string;
  /** Free-text prompt that biases the upstream's vocabulary. Useful
   *  for jargon-heavy domains; ignored by servers that don't
   *  implement the ``prompt`` form field. */
  prompt?: string;
  /** Override the resolved model id. Only useful when the row's
   *  ``default_model`` is wrong for this particular utterance. */
  model?: string;
}

export const voiceApi = {
  /** Probe whether the signed-in user has any enabled STT / TTS
   *  provider. Cheap enough to call on every chat-page mount —
   *  the backend answers with two indexed ``LIMIT 1`` reads. */
  async availability(): Promise<VoiceAvailability> {
    const { data } = await apiClient.get<VoiceAvailability>(
      "/voice/availability"
    );
    return data;
  },

  /** Forward a recorded audio blob to the configured STT provider.
   *  ``audio`` is whatever the browser's ``MediaRecorder`` emitted
   *  (typically ``audio/webm;codecs=opus`` on Chromium); the backend
   *  validates the content-type and size before forwarding. */
  async transcribe(
    audio: Blob,
    opts: TranscribeOptions = {}
  ): Promise<TranscribeResponse> {
    const form = new FormData();
    // Field name has to be ``audio`` — that's the parameter the FastAPI
    // route binds via ``UploadFile = File(...)``. Filename is mostly
    // cosmetic but the upstream provider sometimes uses the extension
    // to pick a decoder, so we stamp one matching the blob's type.
    const ext = pickExtension(audio.type);
    form.append("audio", audio, `recording.${ext}`);
    if (opts.providerId) form.append("provider_id", opts.providerId);
    if (opts.language) form.append("language", opts.language);
    if (opts.prompt) form.append("prompt", opts.prompt);
    if (opts.model) form.append("model", opts.model);

    const { data } = await apiClient.post<TranscribeResponse>(
      "/voice/transcribe",
      form,
      {
        headers: { "Content-Type": "multipart/form-data" },
        // Match the upstream timeout the backend uses (60 s) plus a
        // small allowance for the round-trip itself. Long clips
        // legitimately take time to transcribe.
        timeout: 70_000,
      }
    );
    return data;
  },
};

/** Map a MediaRecorder mime-type to the file extension the upstream
 *  is most likely to recognise. Defaults to ``webm`` because that's
 *  what Chromium emits when no ``mimeType`` is specified. */
function pickExtension(mime: string): string {
  const base = (mime || "").split(";", 1)[0].trim().toLowerCase();
  switch (base) {
    case "audio/webm":
      return "webm";
    case "audio/ogg":
      return "ogg";
    case "audio/mp4":
      return "mp4";
    case "audio/aac":
      return "aac";
    case "audio/x-m4a":
      return "m4a";
    case "audio/mpeg":
      return "mp3";
    case "audio/wav":
    case "audio/x-wav":
      return "wav";
    case "audio/flac":
      return "flac";
    default:
      return "webm";
  }
}
