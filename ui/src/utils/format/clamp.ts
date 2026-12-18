/**
 * `x` confined to `lo`..`hi`. Sliders, blend strengths and stems-per-mode
 * counts re-derived this rule with their own `Math.max(lo, Math.min(hi, v))`
 * each, which is where an inverted pair (lo > hi) silently pins the value to
 * the wrong end. One implementation keeps the corners of every range in one
 * place. A non-finite value becomes `lo`, so a missing measurement cannot
 * write `NaN` into a form field.
 */
export function clamp(x: number, lo: number, hi: number): number {
  if (!Number.isFinite(x)) return lo;
  return Math.min(hi, Math.max(lo, x));
}

/**
 * `x` confined to 0..1 for progress, fades and drag fractions. A non-finite
 * value becomes 0, so a missing measurement cannot put a bar or a handle at
 * `NaN%` and strand it there.
 */
export function clamp01(x: number): number {
  return Number.isFinite(x) ? Math.min(1, Math.max(0, x)) : 0;
}
