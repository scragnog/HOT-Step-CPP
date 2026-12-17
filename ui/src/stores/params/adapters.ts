// params/adapters.ts — the adapter-stack bodies.
//
// The store keeps the flat one-line setters; the three actions that REWRITE the
// stack need the current array and return the next one, so the rewrite itself
// lives here. That is what makes "what a scale edit does to an entry" callable
// from a test without standing up the store, and the store keeps only the
// `set` + `writeKey` pair.

/** One entry of `adapterStack`. The server contract types the two window
 *  fields as unknown because they are optional per entry: an entry that is
 *  always on carries neither. */
export type AdapterStackEntry = {
  path: string;
  scale: number;
  stepStart?: number;
  stepEnd?: number;
};

/** Add or remove a path from the stack (idempotent toggle). */
export function toggleAdapterInStack(
  cur: readonly AdapterStackEntry[],
  path: string,
  scale = 1.0,
): AdapterStackEntry[] {
  const exists = cur.some((a) => a.path === path);
  return exists ? cur.filter((a) => a.path !== path) : [...cur, { path, scale }];
}

/** Set one entry's per-adapter scale (sum mode) or relative weight (blend mode). */
export function withAdapterScale(
  cur: readonly AdapterStackEntry[],
  path: string,
  scale: number,
): AdapterStackEntry[] {
  return cur.map((a) => (a.path === path ? { ...a, scale } : a));
}

/** Set one entry's active-timestep window (timestep-dependent adapters).
 *
 *  Axis is remaining-steps fraction: 1 = first step (noise), 0 = last step
 *  (clean). Evaluated per STEP by the engine (gain_domain 'steps'), so 50%
 *  means half the steps even on shift-skewed schedules. The full range [0,1]
 *  means "always on" and is stripped to keep entries clean. */
export function withAdapterWindow(
  cur: readonly AdapterStackEntry[],
  path: string,
  stepStart: number,
  stepEnd: number,
): AdapterStackEntry[] {
  const full = stepStart <= 0 && stepEnd >= 1;
  return cur.map((a) => {
    if (a.path !== path) return a;
    if (full) {
      const { stepStart: _s, stepEnd: _e, ...rest } = a;
      return rest;
    }
    return { ...a, stepStart, stepEnd };
  });
}
