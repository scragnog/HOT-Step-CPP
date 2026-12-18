// workers.ts — training-worker status, dispatch, mirror and remote update jobs.
import type { Mm3TrainLmRequest } from './mm3-types';
import type { Yue2JointTrainRequest } from './yue2-run-types';
import { jsonBody, workersRequest, type ReadOptions } from './client';

// ── Training workers (/api/workers, always this PC's server) ───────────────

export interface TrainingWorkerStatus {
  name: string;
  url: string;
  online: boolean;
  version?: string;
  versionMatch?: boolean;
  engine?: string;
  error?: string;
  commit?: string;
  dirty?: boolean;
  relation?: 'current' | 'behind' | 'diverged';
  behind?: number;
  engineVersion?: string;
  engineBuiltAt?: string | null;
  gpu?: { memoryUsedMiB: number; utilization: number } | null;
  tensorCoreUnlock?: 'on' | 'off' | 'unknown';
  job?: { kind: string; dataset: string; done: number; total: number; status: string } | null;
  idle?: boolean;
}
interface WorkerDispatchItem {
  datasetId: string;
  name: string;
  status: 'pending' | 'captioning' | 'pushing' | 'queued' | 'failed';
  error: string | null;
  sent?: number;
  bytes?: number;
}
export interface WorkerDispatch {
  worker: string;
  family?: 'yue2' | 'mm3';
  batchId: string | null;
  items: WorkerDispatchItem[];
  running: boolean;
  startedAt: number;
}

export async function listTrainingWorkers(reqOpts?: ReadOptions): Promise<TrainingWorkerStatus[]> {
  return (await workersRequest<{ workers: TrainingWorkerStatus[] }>('', undefined, reqOpts))
    .workers;
}
/** Caption here, push, and queue each dataset on the worker's YuE2 batch. */
export async function dispatchYue2Batch(
  worker: string,
  input: {
    datasetIds: string[];
    lyricTiming: boolean;
    clearCache?: boolean;
    recipe: Partial<Yue2JointTrainRequest>;
  },
): Promise<WorkerDispatch> {
  // silent: Yue2AitkTrainCard's batch-dispatch error line is the sole notifier.
  return (
    await workersRequest<{ dispatch: WorkerDispatch }>(
      `/${encodeURIComponent(worker)}/yue2-dispatch`,
      { method: 'POST', ...jsonBody(input), silent: true },
    )
  ).dispatch;
}
/** Push each dataset (audio, .mm3.txt captions, manifest) and queue it on the worker's MM3 batch. */
export async function dispatchMm3Batch(
  worker: string,
  input: { datasetIds: string[]; clearCache?: boolean; recipe: Mm3TrainLmRequest },
): Promise<WorkerDispatch> {
  // silent: the store error line under Mm3TrainCard is the sole notifier.
  return (
    await workersRequest<{ dispatch: WorkerDispatch }>(
      `/${encodeURIComponent(worker)}/mm3-dispatch`,
      { method: 'POST', ...jsonBody(input), silent: true },
    )
  ).dispatch;
}
export async function getWorkerDispatch(
  worker: string,
  reqOpts?: ReadOptions,
): Promise<WorkerDispatch | null> {
  return (
    await workersRequest<{ dispatch: WorkerDispatch | null }>(
      `/${encodeURIComponent(worker)}/yue2-dispatch`,
      undefined,
      reqOpts,
    )
  ).dispatch;
}
/** Fetch the worker's linked adapters and link them to this PC's presets. */
export async function pullWorkerAdapters(
  worker: string,
): Promise<Array<{ slug: string; status: 'fetched' | 'current' | 'no-dataset'; bytes: number }>> {
  return (
    await workersRequest<{
      pulled: Array<{ slug: string; status: 'fetched' | 'current' | 'no-dataset'; bytes: number }>;
    }>(`/${encodeURIComponent(worker)}/pull`, { method: 'POST' })
  ).pulled;
}
/** One worker's background mirror: runs it trains are copied down here file by file. */
export interface MirrorStatus {
  worker: string;
  running: boolean;
  lastPassAt: number | null;
  lastError: string | null;
  online: boolean;
  pendingFiles: number;
  pendingBytes: number;
  runs: number;
}
export async function getWorkerMirror(
  worker: string,
  reqOpts?: ReadOptions,
): Promise<MirrorStatus | null> {
  return (
    await workersRequest<{ mirror: MirrorStatus | null }>(
      `/${encodeURIComponent(worker)}/mirror`,
      undefined,
      reqOpts,
    )
  ).mirror;
}
/** Run one mirror pass now; resolves when the pass ends. */
export async function syncWorkerMirror(worker: string): Promise<MirrorStatus> {
  // silent: ReviewPanel's sync error line is the sole notifier.
  return (
    await workersRequest<{ mirror: MirrorStatus }>(`/${encodeURIComponent(worker)}/mirror`, {
      method: 'POST',
      silent: true,
    })
  ).mirror;
}
// Worker update jobs always live on this PC, even while Training Studio is
// viewing a remote worker through the training proxy.
type WorkerUpdatePhase =
  | 'preparing'
  | 'uploading'
  | 'verifying'
  | 'resetting'
  | 'engine-submodule'
  | 'server-install'
  | 'ui-install'
  | 'ui-build'
  | 'engine-build'
  | 'restarting'
  | 'done'
  | 'failed'
  | 'cancelled';

export interface WorkerUpdateStatus {
  id: string;
  worker: string;
  status: WorkerUpdatePhase;
  cancellable: boolean;
  lines: string[];
  error?: string;
}
export async function getWorkerUpdate(
  worker: string,
  reqOpts?: ReadOptions,
): Promise<WorkerUpdateStatus | null> {
  return (
    await workersRequest<{ update: WorkerUpdateStatus | null }>(
      `/${encodeURIComponent(worker)}/update`,
      undefined,
      reqOpts,
    )
  ).update;
}
export async function startWorkerUpdate(worker: string): Promise<WorkerUpdateStatus> {
  // silent: WorkersPanel's update error line is the sole notifier.
  return (
    await workersRequest<{ update: WorkerUpdateStatus }>(`/${encodeURIComponent(worker)}/update`, {
      method: 'POST',
      silent: true,
    })
  ).update;
}
export async function cancelWorkerUpdate(worker: string): Promise<void> {
  // silent: WorkersPanel's update error line is the sole notifier.
  await workersRequest(`/${encodeURIComponent(worker)}/update`, { method: 'DELETE', silent: true });
}
