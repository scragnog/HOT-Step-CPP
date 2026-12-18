// delay.ts — wait for `ms`, as a promise.
//
// The one place a bare timer is written out for waiting: the audio path spelled
// `new Promise((r) => setTimeout(r, ms))` at two call sites and fired a third
// timer for the same reason, so each kept its own idea of the seam cases.

/** Resolve after `ms` milliseconds. */
export const delay = (ms: number): Promise<void> =>
  new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
