// facts.ts — the shapes, labels and wording every song-facts builder shares.
//
// Split out of `songFacts.ts`, which had grown to 634 lines: one backend's
// builder cannot be read without scrolling past four others, and the two
// biggest (MiniMax-Music3 and YuE2) now live in their own files beside this one.
// Everything that decides how a fact READS lives here, so two backends cannot
// describe the same idea in two different words.

import type { Song } from '@/types';
import { songParams } from '@/utils/songs/params';
import { formatClock } from '@/utils/format/format';
import { isPresent } from '@/utils/guards';
import { seedText } from '@/utils/seed';

export type Backend = 'ace' | 'minimax-m3' | 'yue2' | 'sa3' | 'heartmula' | 'flash';

export interface Fact {
  label: string;
  value: string;
  /** Render in a monospace face — seeds, paths, frame counts. */
  mono?: boolean;
  /** Full text on hover, when the value is abbreviated. */
  title?: string;
  /** Draws attention: a warning or a notable outcome. */
  tone?: 'warn' | 'good';
}

export interface FactGroup {
  title: string;
  facts: Fact[];
}

export const BACKEND_LABELS = {
  ace: 'ACE-Step 1.5',
  'minimax-m3': 'MiniMax-Music3',
  yue2: 'YuE2',
  sa3: 'Stable Audio 3',
  heartmula: 'HeartMuLa',
  flash: 'ACE Music Flash',
} satisfies Record<Backend, string>;

/** The keys the Flash backend stores in the params blob
 *  (server/src/services/backends/flash): the planner's plan and LM depth, plus
 *  the score the render reported. Read here rather than added to SongParams,
 *  which is the ACE-shaped contract. */
export interface FlashParams {
  flashPlan?: {
    bpm?: number;
    keyscale?: string;
    timesignature?: string;
    duration?: number;
  };
  flashDepth?: number;
  flashScore?: string;
  flashSampler?: string;
  flashSteps?: number;
  flashAbc?: boolean;
  flashStream?: boolean;
  flashRedo?: number;
  flashPlanTemperature?: number;
  flashPlanTopK?: number;
  flashPlanTopP?: number;
  flashPlanPenalty?: number;
  flashPlanWindow?: number;
  flashAbcTemperature?: number;
  flashAbcTopK?: number;
  flashAbcTopP?: number;
  flashAbcPenalty?: number;
  flashAbcWindow?: number;
  flashMusicTemperature?: number;
  flashMusicTopK?: number;
  flashMusicTopP?: number;
  flashMusicPenalty?: number;
  flashMusicWindow?: number;
  flashLm?: string;
  flashDit?: string;
  flashDecoder?: string;
}

const params = songParams;

export function songBackend(song: Song): Backend {
  const gp = params(song);
  const raw = String(gp?.backend || song.backend || 'ace');
  if (raw === 'minimax-m3' || raw === 'mm3' || raw === 'minimax') return 'minimax-m3';
  if (raw === 'yue2') return 'yue2';
  if (raw === 'sa3' || raw === 'stable-audio-3') return 'sa3';
  if (raw === 'heartmula') return 'heartmula';
  if (raw === 'flash') return 'flash';
  return 'ace';
}

/** The Flash score the render reported, when the song came from that backend. */
export function flashScore(song: Song): string {
  const score = (params(song) as FlashParams | undefined)?.flashScore;
  return songBackend(song) === 'flash' && typeof score === 'string' ? score : '';
}

// ── formatting ───────────────────────────────────────────────────────────────

/** Seconds to m:ss. Strings pass through — some rows store them pre-formatted. */
export function formatDuration(value: unknown): string {
  if (value === undefined || value === null || value === '') return '';
  if (typeof value === 'string' && value.includes(':')) return value;
  const secs = Number(value);
  if (!Number.isFinite(secs) || secs <= 0) return '';
  return formatClock(secs, { round: true });
}

/** snake_case and kebab-case engine names to something readable. */
export function pretty(value: string): string {
  return value
    .split(':')[0]
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

/** Last path segment of an adapter or model path. */
export function basename(p: string): string {
  return (p.split(/[\\/]/).filter(isPresent).pop() || p).replace(/^acestep-/, '');
}

/** The adapter's own name, not its timestamped run folder. */
export function adapterName(p: string): string {
  const parts = p.split(/[\\/]/).filter(isPresent);
  const last = parts[parts.length - 1] || p;
  // Runs are stored as <adapter>/<YYYY-MM-DD_run>, so the parent is the name.
  return /^\d{4}-\d{2}-\d{2}/.test(last) && parts.length > 1
    ? `${parts[parts.length - 2]} · ${last}`
    : last;
}

/** The engine's per-stage terminators, in words. "skipped" in particular does
 *  not mean something went wrong: the plan stage reports it when chain-of-
 *  thought is off, or when the app planned the ABC score itself and handed the
 *  engine a finished one (engine/src/yue2/yue2-pipeline.h). */
export const STAGE_REASON: Record<string, { text: string; tone?: Fact['tone'] }> = {
  eos: { text: 'Ended naturally', tone: 'good' },
  limit_hit: { text: 'Hit the length cap', tone: 'warn' },
  preview_limit: { text: 'Stopped at the preview limit', tone: 'warn' },
  skipped: { text: 'Not run' },
};

export function num(value: unknown): string {
  if (value === undefined || value === null || value === '') return '';
  // Seeds past 2^53: print the exact integer, not "...570000".
  return typeof value === 'number' ? seedText(value) : String(value);
}

/** Push a fact only when it has a value — keeps every builder below flat. */
export function add(facts: Fact[], label: string, value: string, extra: Partial<Fact> = {}): void {
  if (value === '' || value === undefined || value === null) return;
  facts.push({ label, value, ...extra });
}
