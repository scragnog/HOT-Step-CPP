// coverSourceHandoff.ts — the "already applied" marker for Send to Cover Studio.
//
// Cover Studio unmounts when you leave the tab, so a sameness check kept inside
// the component would forget the handoff and re-apply the same library track on
// every revisit (#61). The marker therefore outlives the component, which is the
// one piece of state this module exists for.
//
// Keeping it here rather than in a `let` at the top of a 4,000-line component
// also gives tests a reset, so a fixture cannot inherit the previous file's
// handoff.

let lastConsumedTimestamp = 0;

/** True when this exact handoff (same send timestamp) has already been applied. */
export function isCoverSourceConsumed(timestamp: number): boolean {
  return timestamp === lastConsumedTimestamp;
}

/** Record that this handoff has been applied. */
export function markCoverSourceConsumed(timestamp: number): void {
  lastConsumedTimestamp = timestamp;
}

/** Tests only: forget the last handoff. */
export function resetCoverSourceHandoff(): void {
  lastConsumedTimestamp = 0;
}
