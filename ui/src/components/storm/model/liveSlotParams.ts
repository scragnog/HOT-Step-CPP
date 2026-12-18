// The four next-slot dials, and the queued-pill shape the panel renders.

export const NEXT_SLOT_PARAMS = [
  {
    label: 'Guidance',
    min: 0.5,
    max: 15,
    step: 0.1,
    key: 'guidance_scale',
    fmt: (v: number) => v.toFixed(1),
    emoji: '📐',
    color: 'text-blue-600 dark:text-blue-400',
  },
  {
    label: 'Steps',
    min: 4,
    max: 50,
    step: 1,
    key: 'inference_steps',
    fmt: (v: number) => String(Math.round(v)),
    emoji: '⚡',
    color: 'text-yellow-600 dark:text-yellow-400',
  },
  {
    label: 'Duration',
    min: 10,
    max: 300,
    step: 5,
    key: 'duration',
    fmt: (v: number) => `${Math.round(v)}s`,
    emoji: '⏱',
    color: 'text-green-600 dark:text-green-400',
  },
  {
    label: 'BPM',
    min: 60,
    max: 200,
    step: 1,
    key: 'bpm',
    fmt: (v: number) => String(Math.round(v)),
    emoji: '🥁',
    color: 'text-orange-600 dark:text-orange-400',
  },
] as const;

export type SlotKey = (typeof NEXT_SLOT_PARAMS)[number]['key'];

export interface PendingItem {
  id: string;
  label: string;
  value: string; // short pill text
  detail?: string; // full untruncated text for expanded view
  emoji: string;
  color: string;
  targetSlot: number;
}
