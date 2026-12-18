// batches.ts — server-owned, resumable YuE2/MM3/HeartMuLa batch queues.
import type { HeartmulaTrainRequest } from '../../../../server/src/contracts/heartmulaTraining';
import type { Mm3TrainLmRequest } from './mm3-types';
import type { Yue2JointTrainRequest } from './yue2-run-types';
import {
  jsonBody,
  localRequest,
  request,
  type ReadOptions,
  type TrainingReadOptions,
  type TrainingTarget,
} from './client';

// ── YuE2 batch (server-owned, resumable) ───────────────────────────────
type Yue2BatchStage =
  | 'prepare'
  | 'captions'
  | 'cache'
  | 'codes'
  | 'sheet'
  | 'stems'
  | 'align'
  | 'train'
  | 'refine'
  | 'nar'
  | 'finish';
type Yue2BatchItemStatus = 'pending' | 'running' | 'done' | 'failed' | 'cancelled';
interface Yue2BatchStageResult {
  stage: Yue2BatchStage;
  jobId: string;
  status: Yue2BatchItemStatus;
  error: string | null;
  startedAt: number | null;
  finishedAt: number | null;
}
export interface Yue2BatchItem {
  datasetId: string;
  name: string;
  status: Yue2BatchItemStatus;
  currentStage: Yue2BatchStage | null;
  stages: Yue2BatchStageResult[];
  error: string | null;
  refineRun?: string;
  pickStep?: number;
}
export interface Yue2BatchSummary {
  family?: 'yue2' | 'heartmula' | 'mm3';
  id: string;
  status: 'running' | 'paused' | 'done' | 'failed' | 'cancelled';
  items: Yue2BatchItem[];
  currentDatasetId: string | null;
  lyricTiming: boolean;
  recipe: Partial<Yue2JointTrainRequest> & Record<string, unknown>;
  createdAt: number;
  finishedAt: number | null;
  pauseRequested?: boolean;
}
export async function startYue2Batch(
  input: {
    datasetIds: string[];
    lyricTiming: boolean;
    clearCache?: boolean;
    recipe: Partial<Yue2JointTrainRequest>;
  },
  reqOpts?: TrainingTarget,
): Promise<Yue2BatchSummary> {
  const data = await request<{ batch: Yue2BatchSummary }>(
    '/yue2-batch',
    { method: 'POST', ...jsonBody(input) },
    reqOpts,
  );
  return data.batch;
}
/** One MM3 recipe (the mm3-train-lm body, minus per-dataset fields) for every dataset, in turn. */
export async function startMm3Batch(
  datasetIds: string[],
  recipe: Mm3TrainLmRequest,
  reqOpts?: TrainingTarget,
  clearCache?: boolean,
): Promise<Yue2BatchSummary> {
  const data = await request<{ batch: Yue2BatchSummary }>(
    '/mm3-batch',
    { method: 'POST', ...jsonBody({ datasetIds, recipe, ...(clearCache ? { clearCache } : {}) }) },
    reqOpts,
  );
  return data.batch;
}
export async function startHeartmulaBatch(
  datasetIds: string[],
  recipe: HeartmulaTrainRequest,
  reqOpts?: TrainingTarget,
): Promise<Yue2BatchSummary> {
  const data = await request<{ batch: Yue2BatchSummary }>(
    '/heartmula-batch',
    { method: 'POST', ...jsonBody({ datasetIds, recipe }) },
    reqOpts,
  );
  return data.batch;
}
export async function listYue2Batches(reqOpts?: TrainingReadOptions): Promise<Yue2BatchSummary[]> {
  const data = await request<{ batches: Yue2BatchSummary[] }>('/yue2-batch', undefined, reqOpts);
  return data.batches;
}
export async function setYue2ReviewComplete(
  id: string,
  run: string,
  complete: boolean,
): Promise<{ reviewComplete: boolean }> {
  // silent: RefinePanel's reviewed-toggle error line is the sole notifier.
  return localRequest(`/datasets/${encodeURIComponent(id)}/yue2-review-complete`, {
    method: 'POST',
    ...jsonBody({ run, complete }),
    silent: true,
  });
}
/** NAR further training from each ladder's best-scored rung, then link + cleanup. */
export async function finishYue2Ladders(
  entries: Array<{ datasetId: string; refineRun: string }>,
  knee = true,
): Promise<Yue2BatchSummary> {
  const data = await localRequest<{ batch: Yue2BatchSummary }>('/yue2-batch/finish', {
    method: 'POST',
    ...jsonBody({ entries, knee }),
  });
  return data.batch;
}
/** The batch `finishYue2Ladders` just started/joined: always local (NAR
 *  further training + link + cleanup run on this machine, never a worker),
 *  so it must be read back from the local base too — the worker-aware
 *  `listYue2Batches` below never sees it. */
export async function listYue2BatchesLocal(reqOpts?: ReadOptions): Promise<Yue2BatchSummary[]> {
  const data = await localRequest<{ batches: Yue2BatchSummary[] }>(
    '/yue2-batch',
    undefined,
    reqOpts,
  );
  return data.batches;
}
export async function pauseYue2Batch(id: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ ok: boolean }>(
    `/yue2-batch/${encodeURIComponent(id)}/pause`,
    { method: 'POST' },
    reqOpts,
  );
}
export async function resumeYue2Batch(id: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ ok: boolean }>(
    `/yue2-batch/${encodeURIComponent(id)}/resume`,
    { method: 'POST' },
    reqOpts,
  );
}
export async function addToYue2Batch(
  id: string,
  datasetIds: string[],
  reqOpts?: TrainingTarget,
): Promise<void> {
  await request<{ batch: Yue2BatchSummary }>(
    `/yue2-batch/${encodeURIComponent(id)}/items`,
    { method: 'POST', ...jsonBody({ datasetIds }) },
    reqOpts,
  );
}
export async function cancelYue2Batch(id: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ ok: boolean }>(
    `/yue2-batch/${encodeURIComponent(id)}`,
    { method: 'DELETE' },
    reqOpts,
  );
}
