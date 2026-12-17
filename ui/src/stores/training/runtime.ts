// runtime.ts — job adoption, preparation polling and post-job refresh helpers.

import * as preparationApi from '@/services/trainingPreparationApi';
import type { Yue2PreparationPayload } from '@/services/trainingPreparationApi';
import type { TrainingTarget } from '@/services/trainingApi';
import { snapshotFor, type TrainingWorkerRef } from '@/services/trainingOperations';
import { queryClient } from '@/queries/client';
import { backendModelsPrefix, mm3AdaptersPrefix, sa3AdaptersPrefix } from '@/queries/global-models/options';
import { queryManager } from '@/queries/invalidation';
import { keysPlan, writeAndInvalidate } from '@/queries/writes';
import { trainingQueries as tq, workerReads } from '@/queries/training-data/queries';
import { runQueries } from '@/queries/training-runs/queries';
import { newId } from '@/utils/id';
import { blankTrainSeries } from './stream';
import { errMessage, isCurrent, jobOf } from './shared';
import type { GetState, SetState, TrainingState } from './types';

// Jobs whose terminal `status` event already triggered the authoritative
// refresh. The SSE buffer is replayed on reconnect, so this must be guarded.
const refreshedJobs = new Set<string>();

const workerRef = (worker: string | null): TrainingWorkerRef =>
  worker ? { kind: 'remote', name: worker } : { kind: 'local' };

/** Start a job on the open dataset of the captured worker and adopt it. The
 *  job runs regardless; it is only adopted while its dataset is still open.
 *  `reset` runs after the server accepted the job, never before. */
export async function startJob<R extends { jobId: string }>(
  set: SetState,
  get: GetState,
  call: (datasetId: string, target: TrainingTarget) => Promise<R>,
  reset?: () => Partial<TrainingState>,
): Promise<R | undefined> {
  const { trainingWorker: worker, selectedDatasetId: id } = get();
  if (!id) return undefined;
  try {
    // The write dirties the open dataset (it now has an active job) and the
    // list (its row may show one).
    const res = await writeAndInvalidate(
      queryClient,
      () => call(id, { worker }),
      keysPlan(tq.dataset(worker, id).queryKey, tq.datasets(worker).queryKey),
    );
    if (!isCurrent(get, worker, id)) return res;
    set({ jobLog: [], error: null, ...reset?.() });
    await adoptJob(set, get, worker, id, res.jobId);
    return res;
  } catch (err) {
    if (isCurrent(get, worker, id)) set({ error: errMessage(err) });
    return undefined;
  }
}

/** A pipeline or batch command on the captured worker: the write invalidates
 *  the list it changed, and the panel that observes that list refetches. */
export async function workerCommand(
  set: SetState,
  get: GetState,
  call: (target: TrainingTarget) => Promise<unknown>,
  list: 'pipelines' | 'yue2Batches',
): Promise<void> {
  const worker = get().trainingWorker;
  try {
    await writeAndInvalidate(
      queryClient,
      () => call({ worker }),
      keysPlan((list === 'pipelines' ? tq.pipelines(worker) : tq.yue2Batches(worker)).queryKey),
    );
  } catch (err) {
    if (get().trainingWorker === worker) set({ error: errMessage(err) });
  }
}

/** Re-read the dataset once a job reaches a terminal state. Guarded: the SSE
 *  buffer is replayed on reconnect and cancel calls this too. */
export function refreshAfterJob(get: GetState, jobId: string): void {
  const id = get().selectedDatasetId;
  if (!id || refreshedJobs.has(jobId)) return;
  refreshedJobs.add(jobId);
  const job = jobOf(get, jobId);
  const kind = job?.kind;
  // Everything a job can change on this worker is stale now: mounted readers
  // refetch, the rest refetch when next asked.
  void queryManager.filter(queryClient, workerReads(get().trainingWorker));
  void get().openDataset(id);
  // A finished train-lm job wrote (or failed to write) the adapter dir. The
  // status read the done-state card observes was refetched by the worker-scope
  // filter above; this one is for the pickers that list adapters/lm.
  if (kind === 'train-lm') void queryManager.invalidate(queryClient, tq.lmAdapters().queryKey);
  // The published HeartMuLa adapter, and every saved Flash rung, appear in the generation picker.
  if ((kind === 'heartmula-train' || kind === 'flash-train') && get().trainingWorker === null) {
    void queryManager.invalidate(queryClient, backendModelsPrefix());
  }
  if (kind === 'sa3-train' && get().trainingWorker === null) {
    void queryManager.invalidate(queryClient, sa3AdaptersPrefix());
  }
  // An MM3 LM run writes into the mm3-lm-adapters root that catalogue scans.
  if (kind === 'mm3-train-lm') void queryManager.invalidate(queryClient, mm3AdaptersPrefix());
  // A YuE2 run writes AR/NAR adapter files into the adapters folder: the
  // Training Studio's list and any folder scan a picker was pointed at.
  if (kind === 'yue2-joint-train' || kind === 'yue2-nar-train' || kind === 'yue2-ar-train') {
    void queryManager.invalidate(queryClient, tq.lmAdapters().queryKey);
    void queryManager.adapters.scans(queryClient);
  }
}

/**
 * Adopt a freshly started job. A quick label over a handful of files (or an
 * immediate failure) can finish before this GET resolves — the stream is then
 * never opened, so the terminal refresh has to happen here instead.
 */
async function adoptJob(
  set: SetState,
  get: GetState,
  worker: string | null,
  datasetId: string,
  jobId: string,
): Promise<void> {
  const job = await queryClient.query(tq.job(worker, jobId));
  if (!isCurrent(get, worker, datasetId)) return;
  set({ activeJobId: job.id });
  if (job.status !== 'queued' && job.status !== 'running') refreshAfterJob(get, job.id);
}

/** Start the server-owned YuE2 preparation chain for a dataset on the
 *  captured worker and follow it. One chain per studio at a time. */
export async function runPreparation(
  set: SetState,
  get: GetState,
  datasetId: string,
  payload: () => Yue2PreparationPayload,
  enabled = true,
): Promise<void> {
  if (get().yue2RunAllActive) return;
  const running = jobOf(get);
  if (running && (running.status === 'queued' || running.status === 'running')) {
    set({ error: 'A job is already running for this dataset — wait for it to finish first.' });
    return;
  }
  if (!enabled) return;
  const worker = get().trainingWorker;
  set({ yue2RunAllActive: true, yue2RunAllStage: null, error: null });
  try {
    const context = await preparationApi.getYue2PreparationContext(datasetId);
    // Starting a chain adds a row to this dataset's preparation list — the
    // stages panel polls that list, so invalidate it on success like every
    // other store write here.
    const pipeline = await writeAndInvalidate(
      queryClient,
      () =>
        preparationApi.startYue2Preparation(
          snapshotFor({
            kind: 'yue2-preparation',
            idempotencyKey: newId(),
            worker: workerRef(worker),
            dataset: context.dataset,
            sources: [context.source],
            payload: payload(),
          }),
        ),
      keysPlan(runQueries.preparations(datasetId).queryKey),
    );
    await followYue2Preparation(set, get, pipeline.id, worker, datasetId);
  } catch (err) {
    if (get().trainingWorker === worker) set({ error: errMessage(err) });
  } finally {
    set({ yue2RunAllActive: false, yue2RunAllStage: null });
  }
}

/** Read a captured server chain; this poll is a projection, not its executor.
 *  Its reads go through the shared preparation keys, so a Monitor panel
 *  showing the same chain joins them rather than asking again.
 *  The chain carries on on the server whatever the studio shows, so the
 *  follow stops once "Train on" moves elsewhere, and only projects the
 *  chain's job while its dataset is the open one. */
async function followYue2Preparation(
  set: SetState,
  get: GetState,
  id: string,
  worker: string | null,
  datasetId: string,
): Promise<boolean> {
  let lastJobId: string | null = null;
  for (;;) {
    const pipeline = await queryClient.query(tq.preparation(id));
    if (get().trainingWorker !== worker) return false;
    const running = pipeline.stages.findIndex((s) => s.status === 'running');
    set({ yue2RunAllStage: running < 0 ? null : running + 1 });
    const job = await queryClient.query(tq.preparationJob(id));
    if (get().trainingWorker !== worker) return false;
    if (job && isCurrent(get, worker, datasetId)) {
      if (job.id !== lastJobId) {
        lastJobId = job.id;
        const stage = pipeline.stages.find((s) => s.jobId === job.id)?.stage;
        set({
          jobLog: [],
          error: null,
          ...(stage === 'nar' || stage === 'ar' || stage === 'joint'
            ? {
                ...blankTrainSeries(),
                trainMaxEpochs: 0,
                trainTargetLoss: 0,
                ...(stage === 'nar' ? { yue2Live: null } : {}),
                ...(stage === 'ar' ? { yue2ArLive: null, yue2ArEvalSeries: [] } : {}),
              }
            : {}),
        });
      }
      set({ activeJobId: job.id });
      if (job.status !== 'queued' && job.status !== 'running') refreshAfterJob(get, job.id);
    }
    if (pipeline.status === 'done') return true;
    if (
      pipeline.status === 'failed' ||
      pipeline.status === 'cancelled' ||
      pipeline.status === 'interrupted'
    ) {
      set({ error: pipeline.error || `Preparation ${pipeline.status}` });
      return false;
    }
    await sleep(1500);
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

