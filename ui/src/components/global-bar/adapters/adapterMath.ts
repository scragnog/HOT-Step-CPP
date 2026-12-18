// adapterMath.ts — the arithmetic the adapter stack displays, kept pure so it
// can be tested without a store.
//
// Timestep windows: the store keeps flow-matching t (1 = noise, 0 = clean) as
// `stepStart`/`stepEnd`, while the panel shows "% of denoising" (0% = first
// step). The two forms are flips of each other, which is why every conversion
// lives here rather than inline in the JSX.

import { clamp } from '@/utils/format/clamp';

export interface StackEntry {
  path: string;
  scale: number;
  stepStart?: number;
  stepEnd?: number;
}

/** Any window on any row forces runtime mode server-side. */
export function stackHasWindows(stack: StackEntry[]): boolean {
  return stack.some((e) => e.stepStart !== undefined || e.stepEnd !== undefined);
}

/** Where a row's window starts, as a percentage of the denoising run. */
export function windowStartPct(entry: { stepEnd?: number }): number {
  return Math.round((1 - (entry.stepEnd ?? 1)) * 100);
}

/** Where a row's window ends, as a percentage of the denoising run. */
export function windowEndPct(entry: { stepStart?: number }): number {
  return Math.round((1 - (entry.stepStart ?? 0)) * 100);
}

/** Turn two percentages into the store's (stepStart, stepEnd) pair.
 *
 *  The inputs are clamped to 0–100 and ordered before the flip, so dragging
 *  either box past the other cannot invert the window. */
export function windowStepsFromPct(
  startPct: number,
  endPct: number,
): { stepStart: number; stepEnd: number } {
  const lo = clamp(Math.min(startPct, endPct), 0, 100);
  const hi = clamp(Math.max(startPct, endPct), 0, 100);
  return { stepStart: 1 - hi / 100, stepEnd: 1 - lo / 100 };
}

/** Blend mode: per-row sliders are weights, normalised so the effective scales
 *  sum to the combined-strength budget. Sum mode, and a single-adapter stack,
 *  send the row's scale unchanged. */
export function effectiveScale(args: {
  weight: number;
  isBlend: boolean;
  multiStack: boolean;
  budget: number;
  weightSum: number;
  count: number;
}): number {
  const { weight, isBlend, multiStack, budget, weightSum, count } = args;
  if (!isBlend || !multiStack) return weight;
  return weightSum > 0 ? (budget * (weight || 0)) / weightSum : budget / Math.max(1, count);
}
