// deckState.ts — the slot timeline and the deck's next-slot controls: what a
// slot box is doing, the three class tables that draw it, the two clocks, and
// the four sliders that steer the next render.
//
// Split out of `StormPage`, which drew the same boxes both in the DJ deck and
// in the page's own timeline, so the state rule and its three tables had to be
// identical in two places. Pure tables and functions, so the boundaries are
// testable without a render.

export type BoxState = 'past' | 'playing' | 'rendered' | 'rendering' | 'queued';

/** A slot's state from the two counters the stream reports: the slot now
 *  playing and the newest slot received. */
export function boxState(slot: number, playing: number, received: number): BoxState {
  if (slot < playing) return 'past';
  if (slot === playing) return 'playing';
  if (slot <= received) return 'rendered';
  if (slot === received + 1) return 'rendering';
  return 'queued';
}

export const BOX_CLS: Record<BoxState, string> = {
  past: 'bg-zinc-100 dark:bg-zinc-950 border-zinc-200/50 dark:border-zinc-800/40 opacity-40 dark:opacity-25',
  playing: 'bg-pink-500/15 border-pink-500 ring-1 ring-pink-500/40',
  rendered: 'bg-pink-500/10 dark:bg-pink-950/40 border-pink-500/40',
  rendering: 'bg-amber-500/10 dark:bg-amber-950/40 border-amber-500/50',
  queued: 'bg-zinc-100 dark:bg-zinc-800/50 border-zinc-300 dark:border-zinc-600/60',
};

export const BOX_LBL: Record<BoxState, string> = {
  past: '',
  playing: 'PLAYING ▶',
  rendered: 'RENDERED ✓',
  rendering: 'RENDERING ⚡',
  queued: 'QUEUED',
};

export const BOX_CLR: Record<BoxState, string> = {
  past: 'text-zinc-400 dark:text-zinc-700',
  playing: 'text-pink-700 dark:text-pink-300 font-semibold',
  rendered: 'text-pink-600 dark:text-pink-400',
  rendering: 'text-amber-700 dark:text-amber-400',
  queued: 'text-zinc-500 dark:text-zinc-400',
};

/** A playback clock as m:ss. */
export function fmtT(s: number) {
  const m = Math.floor(s / 60);
  return `${m}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
}

/** A buffer length in the deck's shorthand: seconds under a minute, whole
 *  minutes under an hour, and ∞ at an hour or more. */
export function fmtBuf(s: number) {
  return s >= 3600 ? '∞' : s >= 60 ? `${Math.round(s / 60)}m` : `${s}s`;
}

/** What the deck can steer in the slot it is already rendering next. */
export const NEXT_PARAMS = [
  {
    label: 'Guidance',
    min: 0.5,
    max: 15,
    step: 0.1,
    key: 'guidance_scale',
    fmt: (v: number) => v.toFixed(1),
    color: 'text-blue-600 dark:text-blue-400',
    info: "Slider for the next slot's CFG scale — how closely it follows the style description. Higher sticks closer to the caption; lower gives more freedom, which can sound looser.",
  },
  {
    label: 'Steps',
    min: 4,
    max: 50,
    step: 1,
    key: 'inference_steps',
    fmt: (v: number) => String(Math.round(v)),
    color: 'text-yellow-600 dark:text-yellow-400',
    info: "Slider for the next slot's inference step count. More steps can sound cleaner but render slower; fewer steps render faster but can sound rougher.",
  },
  {
    label: 'Duration',
    min: 10,
    max: 300,
    step: 5,
    key: 'duration',
    fmt: (v: number) => `${Math.round(v)}s`,
    color: 'text-green-600 dark:text-green-400',
    info: "Slider for the next slot's length, in seconds.",
  },
  {
    label: 'BPM',
    min: 60,
    max: 200,
    step: 1,
    key: 'bpm',
    fmt: (v: number) => String(Math.round(v)),
    color: 'text-orange-600 dark:text-orange-400',
    info: 'Sends a fixed BPM target for the next rendered slot.',
  },
];

export type NKey = (typeof NEXT_PARAMS)[number]['key'];
