// alignRun.ts — the words an alignment run is described with: its stage names,
// how a range is named in a sentence, how a result is counted, and the shapes
// the hook and the panel share.
//
// Pure: no React, no fetches. The hook polls; this module only says what the
// polled state is called.
import type { LyricsAlignJob } from '@/services/api';
import { plural } from '@/utils/format/plural';

/** The pipeline's stage names, as a sentence fragment. */
const STAGE_LABEL: Record<string, string> = {
  starting: 'starting',
  queued: 'waiting for the lane',
  'queued-selection': 'waiting for the lane',
  'queued-aligner': 'waiting for the aligner',
  cut: 'cutting the selection',
  stem: 'separating the vocal stem',
  whisper: 'transcribing',
  align: 'aligning words',
  refine: 'refining unique lines',
  reconcile: 'matching words',
  polish: 'checking onsets',
  write: 'writing the sidecar',
  done: 'done',
};

export const POLL_MS = 900;

/**
 * A stage as a sentence fragment, including the aligner queue's place in line.
 * The server sends `queued-aligner-2` for "one run is ahead of you", because a
 * wait with no number is indistinguishable from a hang.
 */
export function stageLabel(stage: string): string {
  const known = STAGE_LABEL[stage];
  if (known) return known;
  const queued = /^queued-aligner(?:-(\d+))?$/.exec(stage);
  if (queued) {
    const place = Number(queued[1]);
    return place > 1 ? `waiting for the aligner (${place} in line)` : 'waiting for the aligner';
  }
  return stage;
}

export function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** The HTTP status on a failed request, without narrowing through `any`. */
export function errorStatus(err: unknown): number | undefined {
  if (typeof err !== 'object' || err === null || !('status' in err)) return undefined;
  const status = Number((err as { status?: unknown }).status);
  return Number.isFinite(status) ? status : undefined;
}

/**
 * Whether a run failed because `whisper-cli` is missing, not because of the
 * track. The server's reason is `whisper-cli not found: looked for …` (Linux,
 * macOS) or `whisper-cli unavailable …`; the editor answers it with the setup
 * panel instead of a red line.
 */
export function isWhisperMissing(message: string | null | undefined): boolean {
  return !!message && /whisper-cli (?:not found|unavailable)/i.test(message);
}

export interface AlignRunRange {
  fromLine: number;
  toLine: number;
  fromStart?: number;
  toStart?: number;
}

/** `polish` repairs the current timings; the other two produce them. */
export type AlignMode = 'full' | 'range' | 'polish';

/** A finished run nobody has accepted yet: the diff and the job that holds it. */
export interface AlignPreview {
  jobId: string;
  /** "the whole track", "line 6" or "lines 6-9", for the panel's title. */
  where: string;
  result: NonNullable<LyricsAlignJob['result']>;
  /** Kept on screen after Apply, so the rows can still jump to each moved
   *  word — that review is the reason the diff exists. */
  applied?: boolean;
}

/**
 * One line is "line 6", not "lines 6-6": the numbers are 1-based positions in
 * the editor, which is the only place the user sees them.
 */
export function whereLabel(range: AlignRunRange | null): string {
  if (!range) return 'the whole track';
  return range.fromLine === range.toLine
    ? `line ${range.fromLine + 1}`
    : `lines ${range.fromLine + 1}-${range.toLine + 1}`;
}

export function counted(lines: number, words: number): string {
  return `${lines} ${plural(lines, 'line')}, ${words} ${plural(words, 'word')}`;
}
