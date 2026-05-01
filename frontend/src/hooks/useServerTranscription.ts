import { useCallback, useEffect, useRef, useState } from "react";

import { voiceApi } from "@/api/voice";

/**
 * Server-side speech-to-text capture for the chat composer.
 *
 * Distinct from :func:`useSpeechRecognition` (which wraps the browser's
 * Web Speech API) on three counts:
 *
 *   * Audio is recorded with ``MediaRecorder``, buffered locally, then
 *     uploaded as a single multipart blob to ``POST /api/voice/transcribe``
 *     where the backend forwards it to the configured STT provider
 *     (Whisper, faster-whisper, etc.). Latency is "stop button →
 *     transcript" rather than streaming.
 *   * No browser-fork blocklist needed — every modern browser ships
 *     ``MediaRecorder`` with at least one usable codec, and the
 *     backend takes WebM/Opus, MP4/AAC, OGG, MP3, WAV, and FLAC.
 *   * Hard 2 minute cap on each session: STT calls aren't free for
 *     the operator (provider tokens) and a stuck recorder would
 *     otherwise sit there until the user navigated away, billing
 *     against their dictation quota the whole time.
 *
 * The hook exposes ``state`` rather than a boolean ``isRecording`` flag
 * because the consumer (InputBar) needs to render three distinct
 * affordances: idle (filled mic icon), recording (pulsing red dot),
 * and transcribing (spinner). The error path has its own state so a
 * past error doesn't leak into the next session's button label.
 */

export type ServerTranscriptionState =
  | "idle"
  | "recording"
  | "transcribing"
  | "error";

interface UseServerTranscriptionOptions {
  /** Called once per successful round-trip with the transcribed text.
   *  The hook never touches the consumer's state directly — keeping
   *  the integration in one direction makes the InputBar's
   *  textarea-append logic the single source of truth. */
  onTranscript?: (text: string) => void;
  /** BCP-47 language hint forwarded to the upstream. The composer
   *  doesn't expose a picker today; callers can hard-wire one if
   *  they end up needing it. */
  language?: string;
}

interface UseServerTranscriptionResult {
  /** ``true`` when the browser exposes ``MediaRecorder`` *and*
   *  ``getUserMedia``. When ``false`` the rest of the API is still
   *  callable but ``start`` is a no-op — consumers should hide
   *  their mic UI rather than show a disabled button. */
  supported: boolean;
  state: ServerTranscriptionState;
  error: string | null;
  start: (opts?: { language?: string }) => Promise<void>;
  stop: () => Promise<void>;
  /** Abandon the current recording without uploading. Releases the
   *  mic immediately and resets to ``idle``. */
  cancel: () => void;
}

/** Two minutes. Long enough for any reasonable composer-driven
 *  utterance, short enough that a stuck recorder gives up before
 *  it can rack up a meaningful provider bill. */
const MAX_RECORDING_MS = 2 * 60 * 1000;

/** Preferred MIME type for the MediaRecorder. Chromium's default,
 *  and the Whisper API documents Opus as a first-class input. We
 *  fall back to the browser's native default when this isn't
 *  supported (Safari historically returns ``false`` for any
 *  WebM probe and emits MP4 instead). */
const PREFERRED_MIME = "audio/webm;codecs=opus";

function detectSupport(): boolean {
  if (typeof window === "undefined") return false;
  if (typeof navigator === "undefined") return false;
  if (!navigator.mediaDevices?.getUserMedia) return false;
  // ``MediaRecorder`` lives on ``window`` directly; the cast keeps
  // the SSR branch above honest without polluting global typings.
  const w = window as unknown as { MediaRecorder?: unknown };
  return typeof w.MediaRecorder === "function";
}

/** Pick a MIME type the browser's MediaRecorder will actually accept.
 *  Returning ``undefined`` lets the constructor fall back to its own
 *  default — which Safari needs because it rejects any explicit
 *  WebM type. */
function resolveMimeType(): string | undefined {
  if (typeof window === "undefined") return undefined;
  const w = window as unknown as {
    MediaRecorder?: { isTypeSupported?: (t: string) => boolean };
  };
  const probe = w.MediaRecorder?.isTypeSupported;
  if (typeof probe !== "function") return undefined;
  if (probe(PREFERRED_MIME)) return PREFERRED_MIME;
  if (probe("audio/webm")) return "audio/webm";
  if (probe("audio/mp4")) return "audio/mp4";
  if (probe("audio/ogg")) return "audio/ogg";
  return undefined;
}

function describeMediaError(err: unknown): string {
  if (err instanceof Error) {
    // ``DOMException.name`` is the useful discriminator here —
    // ``message`` varies wildly between engines.
    const name = (err as DOMException).name;
    if (name === "NotAllowedError" || name === "SecurityError") {
      return "Microphone permission was denied. Enable it in your browser's site settings.";
    }
    if (name === "NotFoundError" || name === "OverconstrainedError") {
      return "No microphone was detected.";
    }
    if (name === "NotReadableError") {
      return "The microphone is in use by another application.";
    }
    return err.message || "Could not access the microphone.";
  }
  return "Could not access the microphone.";
}

function describeUploadError(err: unknown): string {
  if (typeof err === "object" && err && "response" in err) {
    const resp = (err as { response?: { data?: { detail?: unknown } } }).response;
    const detail = resp?.data?.detail;
    if (typeof detail === "string") return detail;
  }
  if (err instanceof Error) return err.message;
  return "Transcription failed.";
}

export function useServerTranscription(
  options: UseServerTranscriptionOptions = {}
): UseServerTranscriptionResult {
  const { onTranscript, language } = options;

  const [supported] = useState<boolean>(() => detectSupport());
  const [state, setState] = useState<ServerTranscriptionState>("idle");
  const [error, setError] = useState<string | null>(null);

  // Live MediaRecorder + its backing stream. We keep these in refs so
  // the start/stop closures don't go stale on parent re-renders.
  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);
  const mimeRef = useRef<string>("audio/webm");
  // Tracks whether the current session was abandoned via ``cancel`` —
  // ``onstop`` fires either way, so we use this flag to skip the
  // upload path on cancellation.
  const cancelledRef = useRef(false);
  const safetyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Callback ref keeps the recorder's ``onstop`` closure fresh
  // without rebuilding the recorder on every parent render.
  const onTranscriptRef = useRef<typeof onTranscript>(onTranscript);
  useEffect(() => {
    onTranscriptRef.current = onTranscript;
  }, [onTranscript]);

  /** Release the mic + clear timers. Safe to call from any state —
   *  individual fields are nulled out so a double-stop doesn't try
   *  to stop already-stopped tracks. */
  const teardown = useCallback(() => {
    if (safetyTimerRef.current !== null) {
      clearTimeout(safetyTimerRef.current);
      safetyTimerRef.current = null;
    }
    const stream = streamRef.current;
    if (stream) {
      for (const track of stream.getTracks()) {
        try {
          track.stop();
        } catch {
          // noop — track may already be ended
        }
      }
      streamRef.current = null;
    }
    recorderRef.current = null;
  }, []);

  const start = useCallback(
    async (opts: { language?: string } = {}) => {
      if (!supported) return;
      // Re-entrancy guard — clicking the mic button while the previous
      // session is still tearing down would otherwise leak a stream.
      if (recorderRef.current) return;

      setError(null);
      cancelledRef.current = false;
      chunksRef.current = [];

      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      } catch (e) {
        setError(describeMediaError(e));
        setState("error");
        return;
      }
      streamRef.current = stream;

      const mimeType = resolveMimeType();
      mimeRef.current = mimeType ?? "audio/webm";

      let recorder: MediaRecorder;
      try {
        recorder = mimeType
          ? new MediaRecorder(stream, { mimeType })
          : new MediaRecorder(stream);
      } catch (e) {
        // Some Safari builds throw on construction with any explicit
        // mimeType; the fallback above should have handled that, but
        // if we still land here the mic itself is the problem.
        teardown();
        setError(describeMediaError(e));
        setState("error");
        return;
      }
      recorderRef.current = recorder;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          chunksRef.current.push(ev.data);
        }
      };

      recorder.onerror = (ev) => {
        // ``MediaRecorderErrorEvent`` carries a generic ``DOMException``
        // — surface its message directly. The UI will already be in a
        // weird state at this point so we just bail to ``error``.
        const err = (ev as unknown as { error?: Error }).error;
        setError(err?.message ?? "Recording failed.");
        cancelledRef.current = true;
        teardown();
        setState("error");
      };

      recorder.onstop = async () => {
        // Snapshot + clear chunks before we await — a fast user could
        // hit the mic button again before the upload resolves.
        const captured = chunksRef.current;
        chunksRef.current = [];
        const wasCancelled = cancelledRef.current;
        const recordedMime = mimeRef.current;
        teardown();

        if (wasCancelled) {
          // ``cancel`` already moved us back to ``idle``.
          return;
        }
        if (captured.length === 0) {
          setError("No audio was captured.");
          setState("error");
          return;
        }

        const blob = new Blob(captured, { type: recordedMime });
        setState("transcribing");
        try {
          const result = await voiceApi.transcribe(blob, {
            language: opts.language ?? language,
          });
          const text = (result.text || "").trim();
          if (text.length > 0) {
            onTranscriptRef.current?.(text);
          }
          setState("idle");
        } catch (e) {
          setError(describeUploadError(e));
          setState("error");
        }
      };

      try {
        recorder.start();
      } catch (e) {
        teardown();
        setError(describeMediaError(e));
        setState("error");
        return;
      }
      setState("recording");

      // Hard cap. Calls into ``stop`` rather than ``recorder.stop``
      // so the upload still happens — the user might want what they
      // managed to dictate before the cap fired.
      safetyTimerRef.current = setTimeout(() => {
        if (recorderRef.current && recorderRef.current.state !== "inactive") {
          setError("Recording stopped — 2 minute limit reached.");
          try {
            recorderRef.current.stop();
          } catch {
            // noop
          }
        }
      }, MAX_RECORDING_MS);
    },
    [supported, language, teardown]
  );

  const stop = useCallback(async () => {
    const recorder = recorderRef.current;
    if (!recorder) return;
    if (recorder.state === "inactive") return;
    try {
      recorder.stop();
    } catch {
      // Stopping an already-stopping recorder throws in some engines;
      // the ``onstop`` handler will fire either way, so swallow.
    }
  }, []);

  const cancel = useCallback(() => {
    const recorder = recorderRef.current;
    cancelledRef.current = true;
    chunksRef.current = [];
    if (recorder && recorder.state !== "inactive") {
      try {
        recorder.stop();
      } catch {
        // noop
      }
    }
    teardown();
    setState("idle");
    setError(null);
  }, [teardown]);

  // Release the mic on unmount so a lingering recorder doesn't keep
  // the indicator lit after the composer unmounts (e.g. navigating
  // away mid-dictation).
  useEffect(() => {
    return () => {
      cancelledRef.current = true;
      const recorder = recorderRef.current;
      if (recorder && recorder.state !== "inactive") {
        try {
          recorder.stop();
        } catch {
          // noop
        }
      }
      teardown();
    };
  }, [teardown]);

  return {
    supported,
    state,
    error,
    start,
    stop,
    cancel,
  };
}
