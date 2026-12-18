// engines.ts — SA3 DoRA-row training and HeartMuLa cache/preview calls.
import type {
  HeartmulaCheckpointNowRequest,
  HeartmulaPrepareRequest,
  HeartmulaPreviewListResponse,
  HeartmulaPreviewRenderRequest,
  HeartmulaStatusResponse,
  HeartmulaTrainRequest,
} from '../../../../server/src/contracts/heartmulaTraining';
import type { TrainingJobSummary } from './shared';
import { jsonBody, request, type TrainingReadOptions, type TrainingTarget } from './client';

// ── Core enums ────────────────────────────────────────────────────────────
export type TagPosition = 'prepend' | 'append' | 'replace';

/** SA3 Medium DoRA-rows. Resume preserves the saved recipe and snapshot. */
export interface StartSa3TrainingRequest {
  adapterName?: string;
  steps?: number;
  rank?: number;
  alpha?: number;
  learningRate?: number;
  duration?: number;
  seed?: number;
  checkpointEvery?: number;
  exportEvery?: number;
  resumeRun?: string;
}

export type Sa3Recipe = Required<Omit<StartSa3TrainingRequest, 'adapterName' | 'resumeRun'>>;
export interface Sa3TrainingStatus {
  available: boolean;
  backend: string;
  missing: string[];
  defaults: Sa3Recipe;
  activeJob: TrainingJobSummary | null;
  runs: Array<{
    run: string;
    adapterName: string;
    recipe: Sa3Recipe;
    resumable: boolean;
    published: string | null;
    baseSha256?: string;
    inferenceSha256?: string;
  }>;
}

export function getSa3TrainingStatus(
  id: string,
  opts?: TrainingReadOptions,
): Promise<Sa3TrainingStatus> {
  return request(`/datasets/${encodeURIComponent(id)}/sa3-train`, undefined, opts);
}

export function startSa3Training(
  id: string,
  opts: StartSa3TrainingRequest,
  target?: TrainingTarget,
): Promise<{ jobId: string }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/sa3-train`,
    { method: 'POST', ...jsonBody(opts) },
    target,
  );
}

// ── HeartMuLa backbone LoRA (contracts/heartmulaTraining.ts) ──────────────

export function getHeartmulaStatus(
  id: string,
  opts?: TrainingReadOptions,
): Promise<HeartmulaStatusResponse> {
  return request(`/datasets/${encodeURIComponent(id)}/heartmula-status`, undefined, opts);
}

export function startHeartmulaPrepare(
  id: string,
  opts: HeartmulaPrepareRequest = {},
  target?: TrainingTarget,
): Promise<{ jobId: string }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/heartmula-prepare`,
    { method: 'POST', ...jsonBody(opts) },
    target,
  );
}

export function startHeartmulaTraining(
  id: string,
  opts: HeartmulaTrainRequest,
  target?: TrainingTarget,
): Promise<{ jobId: string; run: string }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/heartmula-train`,
    { method: 'POST', ...jsonBody(opts) },
    target,
  );
}

/** Checkpoint now and stop; the run stays resumable. */
export function requestHeartmulaCheckpoint(
  id: string,
  body: HeartmulaCheckpointNowRequest,
  target?: TrainingTarget,
): Promise<{ ok: boolean }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/heartmula-checkpoint`,
    { method: 'POST', ...jsonBody(body) },
    target,
  );
}

/** Takes of one run (the newest run when `run` is omitted). Audio is played from each take's server-validated `audioUrl`. */
export function getHeartmulaPreviews(
  id: string,
  run: string,
  opts?: TrainingReadOptions,
): Promise<HeartmulaPreviewListResponse> {
  return request(
    `/datasets/${encodeURIComponent(id)}/heartmula-previews?run=${encodeURIComponent(run)}`,
    undefined,
    opts,
  );
}

/** Render, or retry, one take at the base (step 0) or a saved checkpoint. Resolves with the refreshed list. */
export function renderHeartmulaPreview(
  id: string,
  body: HeartmulaPreviewRenderRequest,
  target?: TrainingTarget,
): Promise<HeartmulaPreviewListResponse> {
  return request(
    `/datasets/${encodeURIComponent(id)}/heartmula-previews/render`,
    { method: 'POST', ...jsonBody(body) },
    target,
  );
}
