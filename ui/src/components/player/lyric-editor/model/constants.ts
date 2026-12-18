// model/constants.ts — the editor's numbers, named, with the arithmetic that
// only exists to keep them in range. A literal in a handler cannot be reviewed;
// `MAX_PX` in a zoom clamp can.
import { clamp } from '@/utils/format/clamp';
import { formatClockFine } from '@/utils/format/format';

export const ROW_H = 30;
export const RULER_H = 22;
/** Empty space under the last row, so the final line can be scrolled upwards. */
export const BOTTOM_PAD = 160;
/** Room past the end of the track, so the last seconds can be panned clear of
 *  the right edge instead of the view stopping flush against the final word. */
export const PAN_END_PAD_PX = 160;
/** Waveform height in the editor. Tall enough to place a syllable by eye. */
export const PEAKS_H = 84;
export const MIN_PX = 30;
/** The zoom ceiling. At 1000 px/s a 1200 px window holds 1.2 s, which is about
 *  as far as a selection is still drawable by hand; past that a syllable is
 *  wider than the pointer travel it has to be dragged across. */
export const MAX_PX = 1000;
/** Quiet period after the last change before autosave writes. */
export const AUTOSAVE_MS = 1200;
export const MAX_HISTORY = 60;
/** A pointer that travels less than this is a click, not a pan. */
export const PAN_THRESHOLD_PX = 3;
/**
 * The same threshold for a finger. A press on glass wobbles a few pixels before
 * it is meant to be a drag, so the mouse's 3 px reads as a pan on every tap.
 */
export const TOUCH_PAN_THRESHOLD_PX = 10;
/** How close to the edge a drag has to be before the view follows it. */
export const EDGE_SCROLL_PX = 48;
export const EDGE_SCROLL_STEP = 12;
/** The shortest word the editor will produce or store. */
export const MIN_WORD_SEC = 0.05;
/** How long a word the editor inserts is, when there is room for it. */
export const NEW_WORD_SEC = 0.25;

/** The nudge and length step, in milliseconds, and the box's allowed range. */
export const STEP_MIN = 1;
export const STEP_MAX = 1000;
export const STEP_DEFAULT = 20;

/** One zoom notch. The buttons and Ctrl+plus and Ctrl+minus share it. */
export const ZOOM_FACTOR = 1.25;
/** Pixels per second when the browser has no remembered zoom. */
export const DEFAULT_PX = 120;

/** Framing the selected word: this many times its length, and never shorter. */
export const FRAME_SPAN_FACTOR = 8;
export const FRAME_MIN_SPAN = 0.3;
/** The narrowest span a zoom will fill, so it cannot divide by zero. */
export const MIN_SPAN_SEC = 0.1;

/** Lead-ins for checking a word by ear, and how far past it a loop may run. */
export const PLAY_LEAD_SEC = 0.25;
export const LOOP_LEAD_SEC = 0.2;
export const LOOP_SLACK_SEC = 0.05;

/** How much of the window sits left of the anchor after a zoom or a jump. */
export const ANCHOR_RATIO = 0.35;
/** Follow moves the window only when the playhead is this near an edge. */
export const FOLLOW_LEAD_PX = 20;
export const FOLLOW_TAIL_PX = 80;
export const FOLLOW_REVEAL_RATIO = 0.3;
/** Space left before a paged-to word, so it is not flush against the edge. */
export const PAGE_PAD_PX = 4;

/** Ruler banding: px/s at which labels tighten, and the spacing each band uses. */
export const RULER_WIDE_PX = 90;
export const RULER_DENSE_PX = 240;
/** Past this zoom a second is wider than a label, so ticks tighten again. */
export const RULER_FINE_PX = 800;
export const RULER_STEP_WIDE = 15;
export const RULER_STEP_MEDIUM = 5;
export const RULER_STEP_DENSE = 1;
export const RULER_STEP_FINE = 0.25;

/**
 * The confidence below which a word is worth checking by ear.
 *
 * Not a correctness rule: it orders the review. A word the recogniser gave a
 * 0.2 is where a minute of listening buys the most, and the queue is what turns
 * "listen to the track" into a list of places to listen.
 */
export const DOUBT_CONFIDENCE = 0.6;

export const round3 = (n: number) => Math.round(n * 1000) / 1000;
export const clampPx = (v: number) => clamp(Math.round(v), MIN_PX, MAX_PX);

/** Milliseconds to seconds, for the step-driven edits. */
export const msToSec = (ms: number) => ms / 1000;

/** Clamp a typed step into the box's range, falling back to the default. */
export function clampStep(value: number): number {
  if (!Number.isFinite(value)) return STEP_DEFAULT;
  return clamp(Math.round(value), STEP_MIN, STEP_MAX);
}

/** `m:ss.d` — a tenth is the resolution that matters when placing a syllable. */
export function fmt(sec: number): string {
  return formatClockFine(sec);
}
