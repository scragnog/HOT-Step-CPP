// mm3.ts — MiniMax-Music3 training calls, ladder review and rung scores. Run
// records always come from this machine's own index (localRequest).
import type { TrainingPreview } from './shared';
import type { Yue2CleanupPlan, Yue2TrainedDirection } from './yue2';
import type {
  Mm3CodesRequest,
  Mm3ResumeRequest,
  Mm3RunSummary,
  Mm3Status,
  Mm3TrainLmRequest,
} from './mm3-types';
import {
  jsonBody,
  localRequest,
  request,
  LOCAL_BASE,
  type ReadOptions,
  type TrainingReadOptions,
  type TrainingTarget,
} from './client';

// ── MiniMax-Music3 training ──────────────────────────────────────────────

export async function getMm3Status(id: string, reqOpts?: TrainingReadOptions): Promise<Mm3Status> {
  return request<Mm3Status>(`/datasets/${encodeURIComponent(id)}/mm3`, undefined, reqOpts);
}

export async function startMm3Codes(
  id: string,
  opts: Mm3CodesRequest = {},
  reqOpts?: TrainingTarget,
): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/mm3-codes`,
    { method: 'POST', ...jsonBody(opts) },
    reqOpts,
  );
}

/** Checkpoints land in the MM3 adapter folder, so a finished run shows up in
 *  the generation panel's adapter picker with no install step. */
export async function startMm3TrainLm(
  id: string,
  opts: Mm3TrainLmRequest = {},
  reqOpts?: TrainingTarget,
): Promise<{ jobId: string; runName: string; outDir: string }> {
  return request<{ jobId: string; runName: string; outDir: string }>(
    `/datasets/${encodeURIComponent(id)}/mm3-train-lm`,
    { method: 'POST', ...jsonBody(opts) },
    reqOpts,
  );
}

/** Previous MM3 LM runs for a dataset, newest first. Read off disk each time —
 *  a run directory is the source of truth, not a database row. */
export async function listMm3Runs(
  id: string,
  reqOpts?: ReadOptions,
): Promise<{ runs: Mm3RunSummary[]; busy: boolean }> {
  return localRequest<{ runs: Mm3RunSummary[]; busy: boolean }>(
    `/datasets/${encodeURIComponent(id)}/mm3-runs`,
    undefined,
    reqOpts,
  );
}

/** One saved MM3 preview take (server mm3Ladder.ts). `pruned`: cleanup
 *  removed its audio, and `audioUrl` is empty. */
export type Mm3LadderPreview = TrainingPreview & { audioUrl: string; pruned?: boolean };
/** An ear score on one MM3 checkpoint (server mm3Review.ts). */
export interface Mm3RungScore {
  run: string;
  step: number;
  checkpointDir: string;
  loss: number | null;
  likeness: number | null;
  corruption: number | null;
  notes: string;
  blind: boolean;
  blindLabel: string;
  updatedAt: string;
}
export interface Mm3AlbumScore {
  run: string;
  score: number | null;
  instruments: Yue2TrainedDirection | null;
  vocals: Yue2TrainedDirection | null;
  notes: string;
  updatedAt: string;
}
/** An MM3 run's checkpoint ladder: GET /datasets/:id/mm3-previews?run=. */
export interface Mm3Ladder {
  dataset: { id: string; revision: string };
  datasetName: string;
  run: string;
  running: boolean;
  createdAt: number;
  /** The worker this run was mirrored from; null = trained here. */
  origin: string | null;
  /** Marked reviewed without scoring every rung. */
  reviewComplete: boolean;
  /** The adapter the dataset's album presets use now, or null. */
  inUse: string | null;
  checkpoints: Array<{ step: number; ref: string; loss?: number }>;
  previews: Mm3LadderPreview[];
  /** Blind letter per checkpoint step. */
  blindLabels: Record<string, string>;
  scores: Mm3RungScore[];
  album: Mm3AlbumScore | null;
}
/** Same items as YuE2's: "other runs" is the dataset's other MM3 runs. */
export type Mm3CleanupPlan = Yue2CleanupPlan;

export function getMm3Ladder(id: string, run: string, reqOpts?: ReadOptions): Promise<Mm3Ladder> {
  return localRequest<Mm3Ladder>(
    `/datasets/${encodeURIComponent(id)}/mm3-previews?run=${encodeURIComponent(run)}`,
    undefined,
    reqOpts,
  );
}

/** One more take of a saved step (0 = base), at the given length and MLP
 *  scale (absent = the run's own). Silent: the ladder shows the error. */
export function renderMm3LadderTake(
  id: string,
  run: string,
  step: number,
  opts: { seconds?: number; scaleMlp?: number } = {},
): Promise<{ previews: TrainingPreview[] }> {
  // timeout: 0 — a render still working past the old cap is not a failure.
  return localRequest(`/datasets/${encodeURIComponent(id)}/mm3-previews/render`, {
    method: 'POST',
    ...jsonBody({ run, step, ...opts }),
    timeout: 0,
    silent: true,
  });
}

/** Delete an MM3 run folder (and its mirror record). `purge` also unlinks any
 *  Lyric Studio album using it and drops its scores. Silent: the caller shows the error. */
export function deleteMm3Run(
  id: string,
  run: string,
  purge = false,
): Promise<{ run: string; unlinked?: string[] }> {
  return localRequest(
    `/datasets/${encodeURIComponent(id)}/mm3-runs/${encodeURIComponent(run)}${purge ? '?purge=1' : ''}`,
    { method: 'DELETE', silent: true },
  );
}

/** Mark an MM3 ladder reviewed without scoring every rung. */
export function setMm3ReviewComplete(
  id: string,
  run: string,
  complete: boolean,
): Promise<{ reviewComplete: boolean }> {
  return localRequest(`/datasets/${encodeURIComponent(id)}/mm3-review-complete`, {
    method: 'POST',
    ...jsonBody({ run, complete }),
    silent: true,
  });
}

/** Continue a previous run: same adapter directory, same recipe, more steps.
 *  Everything not named here comes from what that run was trained with. */
export async function resumeMm3TrainLm(
  id: string,
  opts: Mm3ResumeRequest,
  reqOpts?: TrainingTarget,
): Promise<{
  jobId: string;
  runName: string;
  outDir: string;
  from: number;
  steps: number;
  optionsSource: string;
}> {
  return request<{
    jobId: string;
    runName: string;
    outDir: string;
    from: number;
    steps: number;
    optionsSource: string;
  }>(
    `/datasets/${encodeURIComponent(id)}/mm3-resume-lm`,
    { method: 'POST', ...jsonBody(opts) },
    reqOpts,
  );
}

export const mm3RungScoresExportUrl = (format: 'csv' | 'json') =>
  `${LOCAL_BASE}/mm3-rung-scores/export?format=${format}`;
