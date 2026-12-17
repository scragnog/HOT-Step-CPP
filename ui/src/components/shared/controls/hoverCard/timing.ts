// timing.ts — the hover card's open and close timing and timer slots, shared
// by ParamLabel's cards and the global plain-hint host. One set of numbers and
// one timer helper means a field's explanation and a plain hint open and fade
// at the same speed, with the same replacement rule for a pending timer.

/** Hover delay before a card opens. Keyboard focus and taps ignore it. */
export const HOVER_CARD_SHOW_DELAY = 500;
/** Grace period so the pointer can travel from the trigger to the card. */
export const HIDE_GRACE = 320;

/** A mutable timer ref, the shape `useRef` already gives a hook. */
export type TimerRef = { current: ReturnType<typeof setTimeout> | null };

/** Cancel a pending timer, if the ref holds one. */
export function cancelTimer(ref: TimerRef): void {
  if (ref.current !== null) {
    clearTimeout(ref.current);
    ref.current = null;
  }
}

/** Replace the ref's pending timer with a new one; the ref clears itself when it fires. */
export function scheduleTimer(ref: TimerRef, fn: () => void, ms: number): void {
  cancelTimer(ref);
  ref.current = setTimeout(() => {
    ref.current = null;
    fn();
  }, ms);
}
