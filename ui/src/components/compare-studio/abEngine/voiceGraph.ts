// voiceGraph.ts — the pure part of the A/B engine: voices, loop plans, playhead.
//
// Split out of `useAbEngine`. These rules decide where every take's
// source sits and when it stops; they are arithmetic over a loop region, so
// they live outside the hook and are covered by `voiceGraph.test.ts`. The hook
// keeps the AudioContext, the buffers and the transport.

/** Decoded takes kept at once; the active take is never evicted. */
export const MAX_DECODED = 4;
/** Crossfade between takes on a switch. */
export const RAMP_SEC = 0.01;
/** Every voice starts a hair in the future so one context clock drives them. */
export const START_LEAD_SEC = 0.03;

/** The slice of an `AudioBufferSourceNode` a stop touches. Narrow on purpose:
 *  the engine only needs to silence and forget the node, so a test fake needs no
 *  Web Audio implementation. */
interface VoiceSource {
  onended: ((...args: never[]) => unknown) | null;
  stop: () => void;
  disconnect: () => void;
}

export interface Voice {
  src: VoiceSource;
}

/** Stop one take's voice. Module-level so transport callbacks do not depend on
 * a function identity that changes every render. */
export function stopVoiceIn(voices: Map<string, Voice>, id: string): void {
  const v = voices.get(id);
  if (!v) return;
  try {
    v.src.onended = null;
    v.src.stop();
  } catch {
    /* already stopped */
  }
  v.src.disconnect();
  voices.delete(id);
}

export function stopVoicesIn(voices: Map<string, Voice>): void {
  for (const id of [...voices.keys()]) stopVoiceIn(voices, id);
}

/**
 * Loop plan for one take. Every take must loop on the same cycle
 * (loop.end - loop.start), so loopEnd is never clamped to the take length.
 * A take shorter than loop.end is padded with silence up to padTo, so it
 * goes quiet until the shared loop restarts instead of running its own cycle.
 */
export function voiceLoopPlan(
  loop: { start: number; end: number },
  bufDuration: number,
): { loopStart: number; loopEnd: number; padTo: number } {
  return { loopStart: loop.start, loopEnd: loop.end, padTo: Math.max(bufDuration, loop.end) };
}

/** Position of a native looping source after `elapsed` seconds from `offset`. */
export function loopedSourcePosition(
  offset: number,
  elapsed: number,
  loopStart: number,
  loopEnd: number,
): number {
  const pos = offset + elapsed;
  if (loopEnd <= loopStart || pos < loopEnd) return pos;
  return loopStart + ((pos - loopStart) % (loopEnd - loopStart));
}

/** Map an elapsed play time to a position, wrapping inside the loop region. */
export function wrapPosition(pos: number, loop: { start: number; end: number } | null): number {
  if (!loop || loop.end <= loop.start) return pos;
  if (pos < loop.end) return pos;
  const len = loop.end - loop.start;
  return loop.start + ((pos - loop.start) % len);
}
