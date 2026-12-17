// chartPrimitives.ts — the layout constants and formatting behind TrainingChart.
//
// The chart is a UI file, so everything it exports must be a component for
// fast refresh (`react-refresh/only-export-components`). This is why the layout
// numbers, the nearest-sample hit test and the axis formatting used to be
// un-exported functions that no test could reach. They live here instead: pure,
// dependency-light and covered by `chartPrimitives.test.ts`, the way
// `chartMeans` already sits in `yue2ChartData.ts`.
//
// Formatting goes through `utils/format/format`, so a clock reads the same here
// as it does on a song row, and the trailing mean itself is `chartMeans` — this
// module does not re-derive it.

import { formatClock } from '@/utils/format/format';
import { MA_WINDOW } from '@/utils/training/trainingEta';

export { MA_WINDOW };

/** Side of the square viewBox the metric lines are drawn in. */
export const VB = 100;
/** Vertical breathing room so the target line and the extremes clear the edges. */
export const PAD_T = 8;
export const PAD_B = 8;
/** Above this many epochs the per-epoch dots turn into a solid smear. */
export const MAX_DOTS = 60;
/** Horizontal room one axis tick column needs, in px. Five visible metrics is
 *  three columns one side and two the other, so this is what the plot pays for
 *  readable axes on a card ~600 px wide. */
export const AXIS_W = 44;
/** Tick levels, as a fraction of the plot band from the bottom up. */
export const TICKS = [0.06, 0.37, 0.68, 0.96];

/** Elapsed label for the cursor readout: `m:ss`, never negative. */
export function fmtElapsed(ms: number): string {
  return formatClock(Math.max(0, Math.round(ms / 1000)));
}

/** Axis ticks and tooltips share this: a learning rate needs exponent notation,
 *  a loss needs decimals, and a step time in ms needs neither. */
export function fmtVal(v: number): string {
  const a = Math.abs(v);
  if (v === 0) return '0';
  if (a < 1e-3 || a >= 1e5) return v.toExponential(2);
  if (a >= 100) return v.toFixed(0);
  if (a >= 1) return v.toFixed(2);
  return v.toFixed(4);
}

/** Index of the element of `xs` (ascending) closest to `x`, or -1 when empty. */
export function nearestIndex(xs: number[], x: number): number {
  if (!xs.length) return -1;
  let lo = 0,
    hi = xs.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(xs[lo - 1] - x) <= Math.abs(xs[lo] - x)) return lo - 1;
  return lo;
}
