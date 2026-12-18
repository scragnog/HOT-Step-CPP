// chartColors.ts — the training chart's palette.
//
// Explicit hex rather than Tailwind utilities: a series, its trend, its axis
// tick column and its legend swatch are the same colour and must be one value in
// one place, and an SVG `stroke` takes no class anyway. A pair is picked to read
// on both themes; it lives here so the chart component carries no colour table
// between its markup.

export interface SeriesColors {
  /** The faint per-sample layer. */
  raw: string;
  /** The trailing mean drawn solid — also the axis and legend colour. */
  trend: string;
}

/** Teal: the loss and its AR counterpart. */
const TEAL: SeriesColors = { raw: '#5eead4', trend: '#14b8a6' };
/** Amber: the KL term, whose faint layer epoch loss also uses. */
const AMBER: SeriesColors = { raw: '#fcd34d', trend: '#d97706' };
/** Green: the decoder reconstruction, whose solid value the eval line reuses. */
const GREEN: SeriesColors = { raw: '#6ee7b7', trend: '#059669' };

export const CHART_COLORS = {
  loss: TEAL,
  arCe: TEAL,
  cursorCe: { raw: '#93c5fd', trend: '#2563eb' },
  narDrift: { raw: '#fda4af', trend: '#e11d48' },
  arKl: AMBER,
  narMse: { raw: '#c4b5fd', trend: '#7c3aed' },
  narRecon: GREEN,
  lr: { raw: '#86efac', trend: '#16a34a' },
  grad: { raw: '#f9a8d4', trend: '#db2777' },
  stepMs: { raw: '#a5b4fc', trend: '#6366f1' },
  stopMean: { raw: '#fb7185', trend: '#fb7185' },
  klStop: { raw: '#ea580c', trend: '#ea580c' },
  epochLoss: { raw: AMBER.raw, trend: '#a78bfa' },
  eval: { raw: '#34d399', trend: GREEN.trend },
} satisfies Record<string, SeriesColors>;

/** Lines and keys that are not a series of their own. */
export const CHART_MARKS = {
  /** The target loss line, its edge label and its legend key. */
  target: '#10b981',
  /** The KL stop target, drawn on the ar_kl axis. */
  klTarget: '#ea580c',
  /** Checkpoint milestones along the x edge. */
  milestone: '#0ea5e9',
  /** A config marker's vertical rule. */
  marker: '#d97706',
} as const;
