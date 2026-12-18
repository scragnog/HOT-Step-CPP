// model/geometry.ts — where things land on the strip: the ruler's label
// spacing, and the left edge a paging click scrolls to.
import {
  RULER_DENSE_PX,
  RULER_FINE_PX,
  RULER_STEP_DENSE,
  RULER_STEP_FINE,
  RULER_STEP_MEDIUM,
  RULER_STEP_WIDE,
  RULER_WIDE_PX,
} from './constants';
import type { EditLine, PageView } from './types';

/**
 * The time that should land at the left edge when paging, one window per click.
 *
 * Forward moves right so the last word on screen becomes the first. Back moves
 * left so the first word on screen becomes the last, landing on a word start at
 * or before the new left edge so the strip never begins mid-word. Null when
 * there is nothing further to page to, and the button stays disabled.
 */
export function pageTargetTime(lines: EditLine[], dir: -1 | 1, view: PageView): number | null {
  if (view.pxPerSec <= 0 || view.viewportPx <= 0) return null;
  const words = lines.flatMap((l) => l.words);
  const start = view.scrollLeft / view.pxPerSec;
  const end = (view.scrollLeft + view.viewportPx) / view.pxPerSec;

  if (dir === 1) {
    let lastVisible: number | null = null;
    for (const w of words) {
      if (w.start >= start - 0.001 && w.start <= end + 0.001) lastVisible = w.start;
    }
    if (lastVisible != null && lastVisible > start + 0.001) return lastVisible;
    // The rightmost word is already at the left edge: step to the next word that
    // is not on screen, or stop when the track runs out.
    const next = words.find((w) => w.start > end + 0.001);
    return next ? next.start : null;
  }

  // Back always moves left. It used to return the last visible word's start,
  // which is to the right of the current left edge and scrolled forward instead.
  const left = (view.scrollLeft - view.viewportPx) / view.pxPerSec;
  if (left <= 0) return 0;
  let target = 0;
  for (const w of words) if (w.start <= left + 0.001) target = w.start;
  return target;
}

/** Label spacing at this zoom: dense when a syllable is wide, wide when not. */
function rulerStep(pxPerSec: number): number {
  if (pxPerSec >= RULER_FINE_PX) return RULER_STEP_FINE;
  if (pxPerSec >= RULER_DENSE_PX) return RULER_STEP_DENSE;
  if (pxPerSec >= RULER_WIDE_PX) return RULER_STEP_MEDIUM;
  return RULER_STEP_WIDE;
}

/**
 * Ruler labels for the current zoom: every 15 s while a phrase is a few pixels
 * wide, tightening to every second once a syllable is wide enough to read.
 */
export function rulerTicks(total: number, pxPerSec: number): number[] {
  const step = rulerStep(pxPerSec);
  const out: number[] = [];
  // Indexed rather than accumulated: the fine step is a fraction of a second,
  // and 0.25 + 0.25 + 0.25 ... drifts into 0.9999999999 labels.
  const count = Math.floor(total / step);
  for (let i = 0; i <= count; i += 1) out.push(Math.round(i * step * 1000) / 1000);
  return out;
}
