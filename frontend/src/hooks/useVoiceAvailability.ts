import { useQuery } from "@tanstack/react-query";

import { voiceApi, type VoiceAvailability } from "@/api/voice";

export const VOICE_AVAILABILITY_KEY = ["voice-availability"] as const;

/** Reports whether the signed-in user has any enabled STT / TTS
 *  provider. The chat composer reads ``data?.stt`` to decide whether
 *  to render the mic button at all — hiding the affordance is
 *  cheaper UX than showing a disabled control with an error tooltip
 *  every time the user hovers it.
 *
 *  Cached for a minute (``staleTime``) and kept around for five
 *  (``gcTime``) so navigating between chats doesn't refetch on every
 *  remount. Any admin voice-configuration surface should invalidate
 *  this key after create / delete / enable-toggle changes. */
export function useVoiceAvailability() {
  return useQuery<VoiceAvailability>({
    queryKey: VOICE_AVAILABILITY_KEY,
    queryFn: () => voiceApi.availability(),
    staleTime: 60_000,
    gcTime: 5 * 60_000,
  });
}
